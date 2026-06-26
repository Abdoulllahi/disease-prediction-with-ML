# backend/app/schemas.py

from pydantic import BaseModel, field_validator
from typing import List

class PredictionRequest(BaseModel):
    symptoms: List[str]

    @field_validator("symptoms")
    @classmethod
    def symptoms_not_empty(cls, v):
        if not v:
            raise ValueError("At least one symptom must be provided.")
        return [s.strip().lower().replace(" ", "_") for s in v]

class FeatureWeight(BaseModel):
    symptom: str
    weight: float

class ModelVotes(BaseModel):
    random_forest: str
    xgboost: str
    svm: str

class PredictionResponse(BaseModel):
    disease: str
    confidence: float
    top_features: List[FeatureWeight]
    unknown_symptoms: List[str]
    model_votes: ModelVotes
