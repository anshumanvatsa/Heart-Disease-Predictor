"""
Heart Disease Prediction — Multi-Model Comparison with SHAP Explainability
============================================================================
Dataset: UCI Heart Disease (Cleveland subset), 303 patients, 13 features, 1 target
Goal: Compare 4 ML models on classification performance, then explain predictions
      using SHAP to identify which clinical features drive risk most.

This script is structured to match a journal paper's Methodology -> Results
-> Discussion flow, so each section below maps directly to a paper section.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # Use non-interactive backend (no GUI/Tk needed)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from xgboost import XGBClassifier
import shap

import os
os.makedirs("outputs", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. DATA LOADING & DESCRIPTION  (Paper Section: Dataset Description)
# ---------------------------------------------------------------------------
df = pd.read_csv("data/heart.csv")

print("=" * 70)
print("SECTION 1: DATASET OVERVIEW")
print("=" * 70)
print(f"Shape: {df.shape[0]} patients, {df.shape[1]-1} features + 1 target")
print(f"Missing values: {df.isnull().sum().sum()}")
print(f"Class balance:\n{df['target'].value_counts()}")
print(f"Class balance %:\n{df['target'].value_counts(normalize=True).round(3)}")

# Feature descriptions for your paper's "Dataset Description" table
FEATURE_DESCRIPTIONS = {
    "age": "Age in years",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (0-3)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)",
    "restecg": "Resting ECG results (0-2)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1 = yes, 0 = no)",
    "oldpeak": "ST depression induced by exercise relative to rest",
    "slope": "Slope of peak exercise ST segment",
    "ca": "Number of major vessels colored by fluoroscopy (0-3)",
    "thal": "Thalassemia (0-3)",
    "target": "Heart disease presence (1 = disease, 0 = no disease)",
}
desc_df = pd.DataFrame(list(FEATURE_DESCRIPTIONS.items()), columns=["Feature", "Description"])
desc_df.to_csv("outputs/feature_descriptions.csv", index=False)
print("\nSaved: outputs/feature_descriptions.csv  (use this as Table 1 in your paper)")

# ---------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS  (Paper Section: Exploratory Analysis)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("SECTION 2: EXPLORATORY DATA ANALYSIS")
print("=" * 70)

# Class distribution plot
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x="target", palette=["#4C72B0", "#DD8452"])
plt.title("Class Distribution: Heart Disease Presence")
plt.xlabel("Target (0 = No Disease, 1 = Disease)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/figures/01_class_distribution.png", dpi=150)
plt.close()

# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/figures/02_correlation_heatmap.png", dpi=150)
plt.close()

# Age distribution by target
plt.figure(figsize=(6, 4))
sns.kdeplot(data=df, x="age", hue="target", fill=True, common_norm=False, alpha=0.5)
plt.title("Age Distribution by Disease Status")
plt.tight_layout()
plt.savefig("outputs/figures/03_age_distribution.png", dpi=150)
plt.close()

print("Saved 3 EDA figures to outputs/figures/")

# ---------------------------------------------------------------------------
# 3. PREPROCESSING  (Paper Section: Methodology -> Preprocessing)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("SECTION 3: PREPROCESSING")
print("=" * 70)

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)

# ---------------------------------------------------------------------------
# 4. MODEL TRAINING — 4 MODELS  (Paper Section: Model Architecture)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("SECTION 4: MODEL TRAINING")
print("=" * 70)

models = {
    "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss"),
    "Neural Network (MLP)": MLPClassifier(
        hidden_layer_sizes=(32, 16), max_iter=2000, random_state=RANDOM_STATE
    ),
}

results = []
trained_models = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    trained_models[name] = model

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="accuracy")

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "AUC-ROC": round(auc, 4),
        "CV Mean Accuracy": round(cv_scores.mean(), 4),
        "CV Std": round(cv_scores.std(), 4),
    })

    print(f"\n{name}")
    print(f"  Test Accuracy : {acc:.4f}")
    print(f"  Precision     : {prec:.4f}")
    print(f"  Recall        : {rec:.4f}")
    print(f"  F1-Score      : {f1:.4f}")
    print(f"  AUC-ROC       : {auc:.4f}")
    print(f"  5-Fold CV Acc : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
results_df.to_csv("outputs/model_comparison_results.csv", index=False)
print("\n" + "-" * 70)
print("FULL COMPARISON TABLE (this is Table 2 in your paper):")
print(results_df.to_string(index=False))
print("\nSaved: outputs/model_comparison_results.csv")

best_model_name = results_df.iloc[0]["Model"]
print(f"\nBest performing model: {best_model_name}")

# ---------------------------------------------------------------------------
# 5. RESULT VISUALIZATIONS  (Paper Section: Results)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("SECTION 5: RESULT VISUALIZATIONS")
print("=" * 70)

# 5a. Model comparison bar chart
plt.figure(figsize=(9, 5))
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
plot_df = results_df.set_index("Model")[metrics_to_plot]
plot_df.plot(kind="bar", figsize=(10, 5))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=15)
plt.ylim(0, 1.05)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/figures/04_model_comparison.png", dpi=150)
plt.close()

# 5b. ROC curves — all models on one plot
plt.figure(figsize=(7, 6))
for name, model in trained_models.items():
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Model Comparison")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/figures/05_roc_curves.png", dpi=150)
plt.close()

# 5c. Confusion matrix for best model
best_model = trained_models[best_model_name]
y_pred_best = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"])
plt.title(f"Confusion Matrix — {best_model_name}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("outputs/figures/06_confusion_matrix_best_model.png", dpi=150)
plt.close()

print("Saved 3 result figures to outputs/figures/")

# ---------------------------------------------------------------------------
# 6. SHAP EXPLAINABILITY  (Paper Section: Explainability / Discussion)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("SECTION 6: SHAP EXPLAINABILITY")
print("=" * 70)
print(f"Generating SHAP analysis for best model: {best_model_name}")

# SHAP works most cleanly with tree models — use XGBoost regardless of which
# model "won" on accuracy, since it's the standard choice for SHAP explainability
# in published papers. Note this clearly in your methodology section.
shap_model = trained_models["XGBoost"]
explainer = shap.TreeExplainer(shap_model)
shap_values = explainer.shap_values(X_test_scaled)

# 6a. Summary plot — global feature importance
plt.figure()
shap.summary_plot(shap_values, X_test_scaled, show=False)
plt.tight_layout()
plt.savefig("outputs/figures/07_shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

# 6b. Bar plot — mean absolute SHAP value per feature
plt.figure()
shap.summary_plot(shap_values, X_test_scaled, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("outputs/figures/08_shap_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

# 6c. Save feature importance ranking as a table for the paper
mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Mean |SHAP value|": mean_abs_shap
}).sort_values("Mean |SHAP value|", ascending=False)
shap_importance_df.to_csv("outputs/shap_feature_importance.csv", index=False)

print("\nTop 5 most important features (by SHAP value):")
print(shap_importance_df.head(5).to_string(index=False))
print("\nSaved: outputs/figures/07_shap_summary.png")
print("Saved: outputs/figures/08_shap_feature_importance.png")
print("Saved: outputs/shap_feature_importance.csv")

# ---------------------------------------------------------------------------
# 7. FINAL SUMMARY
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("PROJECT COMPLETE")
print("=" * 70)
print(f"""
All outputs saved in: outputs/

Files generated:
  outputs/feature_descriptions.csv        -> Table 1 (Dataset Description)
  outputs/model_comparison_results.csv    -> Table 2 (Model Comparison)
  outputs/shap_feature_importance.csv     -> Table 3 (Feature Importance)
  outputs/figures/01_class_distribution.png
  outputs/figures/02_correlation_heatmap.png
  outputs/figures/03_age_distribution.png
  outputs/figures/04_model_comparison.png
  outputs/figures/05_roc_curves.png
  outputs/figures/06_confusion_matrix_best_model.png
  outputs/figures/07_shap_summary.png
  outputs/figures/08_shap_feature_importance.png

Best model: {best_model_name} ({results_df.iloc[0]['Accuracy']*100:.1f}% accuracy)
""")
