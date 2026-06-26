# backend/app/predictor.py

import joblib
import numpy as np
import shap
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent / "models"

_rf = None
_xgb = None
_svm = None
_le = None
_features = None
_rf_explainer = None

def _load():
    global _rf, _xgb, _svm, _le, _features, _rf_explainer
    if _rf is None:
        _rf       = joblib.load(MODELS_DIR / "randomforest.joblib")
        _xgb      = joblib.load(MODELS_DIR / "xgboost.joblib")
        _svm      = joblib.load(MODELS_DIR / "svm.joblib")
        _le       = joblib.load(MODELS_DIR / "label_encoder.joblib")
        _features = joblib.load(MODELS_DIR / "feature_names.joblib")
        _rf_explainer = shap.TreeExplainer(_rf)

def get_symptoms() -> list[str]:
    _load()
    return _features

def predict(symptoms: list[str]) -> dict:
    _load()

    # Build binary feature vector
    x = np.zeros((1, len(_features)))
    unknown = []
    for s in symptoms:
        if s in _features:
            x[0, _features.index(s)] = 1
        else:
            unknown.append(s)

    if not any(x[0]):
        raise ValueError("No valid symptoms provided.")

    # Majority vote across three models
    pred_rf  = _rf.predict(x)[0]
    pred_xgb = _xgb.predict(x)[0]
    pred_svm = _svm.predict(x)[0]

    votes = [pred_rf, pred_xgb, pred_svm]
    final = max(set(votes), key=votes.count)
    disease = _le.inverse_transform([final])[0]

    # Confidence: blend of vote ratio and RF probability
    vote_conf  = votes.count(final) / len(votes)
    rf_proba   = _rf.predict_proba(x)[0][final]
    confidence = round((vote_conf + rf_proba) / 2, 4)

    # SHAP top features (Random Forest, provided symptoms only)
    # shap 0.45+: returns ndarray of shape (samples, features, classes)
    # older shap: returns list of (samples, features) arrays, one per class
    sv = _rf_explainer.shap_values(x)
    if isinstance(sv, np.ndarray) and sv.ndim == 3:
        shap_vals = sv[0, :, final]
    else:
        shap_vals = sv[final][0]
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:5]
    top_features = [
        {"symptom": _features[i], "weight": round(float(shap_vals[i]), 4)}
        for i in top_idx if x[0][i] == 1
    ]

    return {
        "disease": disease,
        "confidence": confidence,
        "top_features": top_features,
        "unknown_symptoms": unknown,
        "model_votes": {
            "random_forest": _le.inverse_transform([pred_rf])[0],
            "xgboost":       _le.inverse_transform([pred_xgb])[0],
            "svm":           _le.inverse_transform([pred_svm])[0],
        }
    }
