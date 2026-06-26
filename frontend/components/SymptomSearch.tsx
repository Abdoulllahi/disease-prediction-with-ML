// frontend/components/SymptomSearch.tsx
"use client";

import { useState } from "react";

interface Props {
  symptoms: string[];
  selected: string[];
  onToggle: (symptom: string) => void;
}

export default function SymptomSearch({ symptoms, selected, onToggle }: Props) {
  const [query, setQuery] = useState("");

  const filtered = symptoms.filter((s) =>
    s.toLowerCase().replace(/_/g, " ").includes(query.toLowerCase())
  );

  return (
    <div className="space-y-3">
      <input
        type="text"
        placeholder="Search symptoms..."
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
      />
      <div className="grid grid-cols-2 md:grid-cols-3 gap-2 max-h-72 overflow-y-auto pr-1">
        {filtered.map((s) => (
          <button
            key={s}
            onClick={() => onToggle(s)}
            className={`text-left px-3 py-2 rounded-lg text-sm border transition-colors ${
              selected.includes(s)
                ? "bg-blue-600 text-white border-blue-600"
                : "bg-white text-gray-700 border-gray-200 hover:border-blue-400"
            }`}
          >
            {s.replace(/_/g, " ")}
          </button>
        ))}
      </div>
      {selected.length > 0 && (
        <p className="text-sm text-gray-500">
          {selected.length} symptom{selected.length > 1 ? "s" : ""} selected
        </p>
      )}
    </div>
  );
}
