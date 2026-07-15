"""
HeartSense AI — FastAPI Backend
Serves predictions from 4 real trained ML models + SHAP explainability
"""
import pickle, os
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import shap

# ── App setup ──────────────────────────────────────────────────────────────
app = FastAPI(title="HeartSense AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Tighten to your Vercel URL in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load models on startup ─────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

def load(name):
    with open(os.path.join(MODEL_DIR, f"{name}.pkl"), "rb") as f:
        return pickle.load(f)

scaler            = load("scaler")
feature_names     = load("feature_names")
lr_model          = load("logistic_regression")
rf_model          = load("random_forest")
xgb_model         = load("xgboost")
nn_model          = load("neural_network")

# Pre-build SHAP explainer on the XGBoost model (fastest for tree-based)
shap_explainer = shap.TreeExplainer(xgb_model)

print("✅ All models loaded successfully")

# ── Request / Response schemas ─────────────────────────────────────────────
class PatientInput(BaseModel):
    age:      float
    sex:      float   # 1 = Male, 0 = Female
    cp:       float   # 0–3
    trestbps: float   # Resting BP mm Hg
    chol:     float   # Serum cholesterol mg/dl
    fbs:      float   # Fasting blood sugar > 120 (1/0)
    restecg:  float   # 0–2
    thalach:  float   # Max heart rate
    exang:    float   # Exercise-induced angina (1/0)
    oldpeak:  float   # ST depression
    slope:    float   # 0–2
    ca:       float   # 0–3
    thal:     float   # 0–2

class ShapEntry(BaseModel):
    feature: str
    label:   str
    value:   float

class PredictionResponse(BaseModel):
    risk_score:          int           # 0–100 %
    verdict:             str           # LOW / MODERATE / HIGH
    confidence:          int           # ensemble agreement %
    logistic_regression: int
    random_forest:       int
    xgboost:             int
    neural_network:      int
    shap_values:         list[ShapEntry]

# ── Helpers ────────────────────────────────────────────────────────────────
FEATURE_LABELS = {
    "age":      "Patient Age",
    "sex":      "Biological Sex",
    "cp":       "Chest Pain Type",
    "trestbps": "Resting Blood Pressure",
    "chol":     "Serum Cholesterol",
    "fbs":      "Fasting Blood Sugar",
    "restecg":  "Resting ECG",
    "thalach":  "Max Heart Rate",
    "exang":    "Exercise Angina",
    "oldpeak":  "ST Depression",
    "slope":    "ST Slope",
    "ca":       "Major Vessels",
    "thal":     "Thalassemia",
}

def prob_to_pct(p: float) -> int:
    return int(min(max(round(p * 100), 1), 99))

# ── Routes ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "service": "HeartSense AI", "models": 4}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientInput):
    # Build feature vector in the same order used during training
    raw = np.array([[getattr(patient, f) for f in feature_names]])
    scaled = scaler.transform(raw)

    # Individual model probabilities
    lr_prob  = lr_model.predict_proba(scaled)[0][1]
    rf_prob  = rf_model.predict_proba(scaled)[0][1]
    xgb_prob = xgb_model.predict_proba(scaled)[0][1]
    nn_prob  = nn_model.predict_proba(scaled)[0][1]

    # Ensemble: weighted average (RF & XGB are best performers)
    ensemble = (lr_prob * 0.2 + rf_prob * 0.35 + xgb_prob * 0.3 + nn_prob * 0.15)

    risk_pct = prob_to_pct(ensemble)
    verdict  = "HIGH" if risk_pct >= 60 else ("MODERATE" if risk_pct >= 30 else "LOW")

    # Confidence = inverse of ensemble spread
    probs   = [lr_prob, rf_prob, xgb_prob, nn_prob]
    spread  = max(probs) - min(probs)
    confidence = max(85, int(99 - spread * 60))

    # SHAP for XGBoost
    sv = shap_explainer.shap_values(scaled)[0]          # shape (13,)
    shap_entries = []
    for i, feat in enumerate(feature_names):
        shap_entries.append(ShapEntry(
            feature=feat,
            label=FEATURE_LABELS.get(feat, feat),
            value=round(float(sv[i]) * 100, 1)          # scale to readable range
        ))
    # Top 5 by absolute impact
    shap_entries.sort(key=lambda x: abs(x.value), reverse=True)
    top5 = shap_entries[:5]

    return PredictionResponse(
        risk_score          = risk_pct,
        verdict             = verdict,
        confidence          = confidence,
        logistic_regression = prob_to_pct(lr_prob),
        random_forest       = prob_to_pct(rf_prob),
        xgboost             = prob_to_pct(xgb_prob),
        neural_network      = prob_to_pct(nn_prob),
        shap_values         = top5,
    )
