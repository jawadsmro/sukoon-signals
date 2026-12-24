"""Stateless FastAPI service. Submitted text is never stored or logged.

Run: uvicorn src.api:app --reload
"""
from __future__ import annotations

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ARTIFACTS_DIR, DATASETS
from src.explain import top_contributions
from src.safety import distress_check
from src.textnorm import normalize

app = FastAPI(
    title="Sukoon Signals",
    description=(
        "Privacy-first bilingual digital-wellbeing text analytics. "
        "Research prototype: not a diagnostic, screening, therapy, or "
        "crisis-detection tool."
    ),
    version="1.0.0",
)
_models: dict = {}


def get_model(task: str):
    if task not in DATASETS:
        raise HTTPException(status_code=422, detail=f"Unknown task: {task}")
    if task not in _models:
        path = ARTIFACTS_DIR / f"{task}.joblib"
        if not path.exists():
            raise HTTPException(
                status_code=503,
                detail="Model not trained. Run: python -m src.ingest && python -m src.train",
            )
        _models[task] = joblib.load(path)
    return _models[task]


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    task: str = "roman_urdu_sentiment"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "tasks": list(DATASETS)}


@app.post("/analyze")
def analyze(request: AnalyzeRequest) -> dict:
    # Safety first: explicit distress phrases bypass analysis entirely.
    safety = distress_check(request.text)
    if safety["distress_phrase_detected"]:
        return {"safety": safety, "analysis": None}

    model = get_model(request.task)
    normalized = normalize(request.text)
    probabilities = model.predict_proba([normalized])[0]
    classes = list(model.named_steps["clf"].classes_)
    ranked = sorted(zip(classes, probabilities), key=lambda x: -x[1])
    label, probability = ranked[0]
    return {
        "safety": safety,
        "analysis": {
            "task": request.task,
            "label": label,
            "probability": round(float(probability), 4),
            "all_probabilities": {
                c: round(float(p), 4) for c, p in ranked
            },
            "top_contributing_features": top_contributions(
                model, normalized, label
            ),
            "normalized_text": normalized,
            "disclaimer": (
                "Emotional-tone estimate from a research prototype. "
                "Not a mental-health assessment."
            ),
            "privacy": "Text was processed in memory only and not stored.",
        },
    }
