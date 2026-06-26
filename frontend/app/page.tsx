// frontend/app/page.tsx
"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { fetchSymptoms, predictDisease } from "@/lib/api";
import SymptomSearch from "@/components/SymptomSearch";

export default function Home() {
  const router = useRouter();
  const [symptoms, setSymptoms] = useState<string[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    fetchSymptoms()
      .then(setSymptoms)
      .catch(() => setError("Could not load symptoms. Is the backend running?"));
  }, []);

  const toggle = (s: string) =>
    setSelected((prev) =>
      prev.includes(s) ? prev.filter((x) => x !== s) : [...prev, s]
    );

  const handleSubmit = async () => {
    if (selected.length === 0) {
      setError("Please select at least one symptom.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const result = await predictDisease(selected);
      sessionStorage.setItem("predictionResult", JSON.stringify(result));
      router.push("/result");
    } catch {
      setError("Prediction failed. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="min-h-screen bg-gray-50 flex items-center justify-center p-6">
      <div className="bg-white rounded-2xl shadow-md w-full max-w-2xl p-8 space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">
            Disease Prediction
          </h1>
          <p className="text-gray-500 text-sm mt-1">
            Select your symptoms and get an AI-powered prediction with explanation.
          </p>
        </div>

        {error && (
          <p className="text-red-500 text-sm bg-red-50 px-4 py-2 rounded-lg">
            {error}
          </p>
        )}

        <SymptomSearch
          symptoms={symptoms}
          selected={selected}
          onToggle={toggle}
        />

        {selected.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {selected.map((s) => (
              <span
                key={s}
                className="bg-blue-100 text-blue-700 text-xs px-3 py-1 rounded-full cursor-pointer hover:bg-blue-200"
                onClick={() => toggle(s)}
              >
                {s.replace(/_/g, " ")} ×
              </span>
            ))}
          </div>
        )}

        <button
          type="button"
          onClick={handleSubmit}
          disabled={loading || selected.length === 0}
          className="w-full bg-blue-600 hover:bg-blue-700 text-white font-medium py-3 rounded-xl transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
        >
          {loading ? "Analyzing..." : "Predict"}
        </button>
      </div>
    </main>
  );
}
