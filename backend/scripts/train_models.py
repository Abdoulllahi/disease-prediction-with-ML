# backend/scripts/train_models.py
# Run from the root of the project:
# python backend/scripts/train_models.py

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

# Paths
ROOT = Path(__file__).parent.parent.parent
DATA = ROOT / "data" / "symptoms" / "Training.csv"
MODELS_DIR = Path(__file__).parent.parent / "models"

print("Loading data...")
tr = pd.read_csv(DATA)
target = "prognosis"
features = [c for c in tr.columns if c != target and "Unnamed" not in c]

X = tr[features].values
le = LabelEncoder()
y = le.fit_transform(tr[target].values)

print(f"Features: {len(features)} | Classes: {len(le.classes_)}")

# Cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "randomforest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),
    "xgboost": XGBClassifier(
        n_estimators=100,
        random_state=42,
        eval_metric="mlogloss",
        verbosity=0
    ),
    "svm": CalibratedClassifierCV(
        SVC(kernel="rbf", C=1.0, random_state=42),
        cv=3
    ),
}

print("\nCross-validation scores:")
for name, clf in models.items():
    scores = cross_val_score(clf, X, y, cv=skf, scoring="f1_macro")
    print(f"  {name}: F1-macro = {scores.mean():.4f} ± {scores.std():.4f}")

# Train final models and save
print("\nTraining and saving models...")
for name, clf in models.items():
    clf.fit(X, y)
    out = MODELS_DIR / f"{name}.joblib"
    joblib.dump(clf, out)
    print(f"  Saved: {out}")

# Save label encoder and feature names
joblib.dump(le, MODELS_DIR / "label_encoder.joblib")
print(f"  Saved: {MODELS_DIR / 'label_encoder.joblib'}")

joblib.dump(features, MODELS_DIR / "feature_names.joblib")
print(f"  Saved: {MODELS_DIR / 'feature_names.joblib'}")

print("\nAll models saved successfully.")
print("Run the backend with: uvicorn app.main:app --reload (from backend/)")
