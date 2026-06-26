// frontend/lib/api.ts

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface FeatureWeight {
  symptom: string;
  weight: number;
}

export interface ModelVotes {
  random_forest: string;
  xgboost: string;
  svm: string;
}

export interface PredictionResponse {
  disease: string;
  confidence: number;
  top_features: FeatureWeight[];
  unknown_symptoms: string[];
  model_votes: ModelVotes;
}

export async function fetchSymptoms(): Promise<string[]> {
  const res = await fetch(`${API_URL}/symptoms`);
  if (!res.ok) throw new Error("Failed to fetch symptoms");
  return res.json();
}

export async function predictDisease(
  symptoms: string[]
): Promise<PredictionResponse> {
  const res = await fetch(`${API_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ symptoms }),
  });
  if (!res.ok) throw new Error("Prediction failed");
  return res.json();
}
