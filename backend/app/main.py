# backend/app/main.py

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.schemas import PredictionRequest, PredictionResponse
from app.predictor import get_symptoms, predict

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(
    title="Disease Prediction API",
    description="Predicts disease from symptoms using ML ensemble (RF + XGBoost + SVM) with SHAP explanations.",
    version="2.0.0"
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # update with production URL later
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "Disease Prediction API v2.0"}

@app.get("/symptoms", response_model=list[str])
@limiter.limit("30/minute")
def symptoms(request: Request):
    """Return the full list of valid symptom names."""
    return get_symptoms()

@app.post("/predict", response_model=PredictionResponse)
@limiter.limit("10/minute")
def predict_disease(request: Request, body: PredictionRequest):
    """
    Predict disease from a list of symptoms.
    Returns the predicted disease, confidence score,
    top SHAP features, and individual model votes.
    """
    try:
        result = predict(body.symptoms)
        return result
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
