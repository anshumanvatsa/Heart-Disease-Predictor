"""
Train the 4 HeartSense AI models and save them to backend/models/.
Mirrors the training setup in heart_disease_prediction.py (same split,
scaler and hyperparameters). Runs at deploy time (Render build step) so
the .pkl files don't need to be committed.
"""
import os, pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "heart.csv")
OUT = os.path.join(HERE, "models")
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(DATA, encoding="utf-8-sig")
X = df.drop("target", axis=1)
y = df["target"]
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

scaler = StandardScaler().fit(X_train.values)
Xs = scaler.transform(X_train.values)

models = {
    "logistic_regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "xgboost": XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss"),
    "neural_network": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000, random_state=RANDOM_STATE),
}

def save(name, obj):
    with open(os.path.join(OUT, f"{name}.pkl"), "wb") as f:
        pickle.dump(obj, f)

save("scaler", scaler)
save("feature_names", list(X.columns))
for name, m in models.items():
    m.fit(Xs, y_train)
    save(name, m)
    print(f"trained {name}")
print("✅ models saved to", OUT)
