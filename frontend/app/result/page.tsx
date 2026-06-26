// frontend/app/result/page.tsx
"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { PredictionResponse } from "@/lib/api";

const MODEL_LABELS: Record<string, string> = {
  random_forest: "Random Forest",
  xgboost: "XGBoost",
  svm: "SVM",
};

export default function ResultPage() {
  const router = useRouter();
  const [result, setResult] = useState<PredictionResponse | null>(null);

  useEffect(() => {
    const raw = sessionStorage.getItem("predictionResult");
    if (!raw) {
      router.push("/");
      return;
    }
    setResult(JSON.parse(raw));
  }, [router]);

  if (!result) return null;

  const confidencePct = Math.round(result.confidence * 100);
  const maxWeight = Math.max(...result.top_features.map((f) => Math.abs(f.weight)));

  return (
    <main className="min-h-screen bg-gray-50 flex items-center justify-center p-6">
      <div className="bg-white rounded-2xl shadow-md w-full max-w-2xl p-8 space-y-6">

        {/* Disease */}
        <div className="text-center space-y-1">
          <p className="text-sm text-gray-500 uppercase tracking-wide">Predicted condition</p>
          <h1 className="text-3xl font-bold text-gray-900">{result.disease}</h1>
          <p className="text-blue-600 font-medium">{confidencePct}% confidence</p>
        </div>

        {/* Confidence bar */}
        <div className="w-full bg-gray-100 rounded-full h-2">
          <div
            className="bg-blue-600 h-2 rounded-full transition-all"
            style={{ width: `${confidencePct}%` }}
          />
        </div>

        {/* SHAP explanation */}
        {result.top_features.length > 0 && (
          <div className="space-y-3">
            <h2 className="text-sm font-semibold text-gray-700 uppercase tracking-wide">
              Key symptoms that influenced this prediction
            </h2>
            {result.top_features.map((f) => (
              <div key={f.symptom} className="space-y-1">
                <div className="flex justify-between text-sm">
                  <span className="text-gray-700">{f.symptom.replace(/_/g, " ")}</span>
                  <span className="text-gray-400">{f.weight.toFixed(4)}</span>
                </div>
                <div className="w-full bg-gray-100 rounded-full h-1.5">
                  <div
                    className="bg-blue-500 h-1.5 rounded-full"
                    style={{ width: `${(Math.abs(f.weight) / maxWeight) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Model votes */}
        <div className="bg-gray-50 rounded-xl p-4 space-y-2">
          <h2 className="text-sm font-semibold text-gray-700 uppercase tracking-wide">
            Model agreement
          </h2>
          {Object.entries(result.model_votes).map(([model, vote]) => (
            <div key={model} className="flex justify-between text-sm">
              <span className="text-gray-500">{MODEL_LABELS[model] ?? model}</span>
              <span className="font-medium text-gray-800">{vote}</span>
            </div>
          ))}
        </div>

        {/* Unknown symptoms */}
        {result.unknown_symptoms.length > 0 && (
          <p className="text-xs text-amber-600 bg-amber-50 px-4 py-2 rounded-lg">
            These symptoms were not recognized:{" "}
            {result.unknown_symptoms.join(", ")}
          </p>
        )}

        <button
          onClick={() => router.push("/")}
          className="w-full border border-gray-300 text-gray-700 font-medium py-3 rounded-xl hover:bg-gray-50 transition-colors"
        >
          ← New prediction
        </button>
      </div>
    </main>
  );
}
