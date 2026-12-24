"""Train and evaluate both text classifiers.

    python -m src.train

For each task (Roman Urdu sentiment, English emotion) two linear models on
TF-IDF word+character n-grams are compared on the validation split by
macro-F1; the winner is evaluated once on the held-out test split.
Character n-grams matter for Roman Urdu spelling variation and for
code-switched text. Models are saved to artifacts/<task>.joblib and all
numbers to artifacts/metrics.json -- nothing in the README is hand-typed.
"""
from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline

from src.config import ARTIFACTS_DIR, DATASETS, METRICS_PATH, PROCESSED_DIR
from src.textnorm import ENGLISH_MARKERS, NEGATION_TOKENS


def build_pipeline(classifier) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, max_features=40_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                    max_features=40_000, sublinear_tf=True,
                ),
            ),
        ]
    )
    return Pipeline([("features", features), ("clf", classifier)])


CANDIDATES = {
    "logistic_regression": lambda: LogisticRegression(
        max_iter=800, alpha=0.25, class_weight="balanced"
    ),
    "complement_nb": lambda: ComplementNB(),
}


def load(task: str, split: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{task}_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python -m src.ingest")
    return pd.read_csv(path).fillna({"text": ""})


def slice_metrics(frame: pd.DataFrame, predicted) -> dict:
    """Where does the model fail? Negation, code-switching, short texts."""
    tokens = frame["text"].str.split()
    slices = {
        "contains_negation": tokens.map(
            lambda ts: bool(NEGATION_TOKENS & set(ts))
        ),
        "code_switched_english_markers": tokens.map(
            lambda ts: len(ENGLISH_MARKERS & set(ts)) >= 2
        ),
        "short_text_le_4_words": tokens.map(len) <= 4,
        "long_text_ge_25_words": tokens.map(len) >= 25,
    }
    out = {}
    for name, mask in slices.items():
        if mask.sum() >= 30 and frame.loc[mask, "label"].nunique() > 1:
            out[name] = {
                "n": int(mask.sum()),
                "macro_f1": round(
                    float(
                        f1_score(
                            frame.loc[mask, "label"],
                            pd.Series(predicted)[mask.values],
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    4,
                ),
            }
    return out


def train_task(task: str) -> dict:
    labels = DATASETS[task]["labels"]
    train, val, test = (load(task, s) for s in ("train", "validation", "test"))
    results = {}
    fitted = {}
    for name, make in CANDIDATES.items():
        pipe = build_pipeline(make())
        pipe.fit(train["text"], train["label"])
        val_pred = pipe.predict(val["text"])
        results[name] = {
            "validation_macro_f1": round(
                float(f1_score(val["label"], val_pred, average="macro")), 4
            ),
            "validation_accuracy": round(
                float(accuracy_score(val["label"], val_pred)), 4
            ),
        }
        fitted[name] = pipe
        print(f"{task} {name}: val macro-F1={results[name]['validation_macro_f1']}")

    selected = max(results, key=lambda n: results[n]["validation_macro_f1"])
    model = fitted[selected]
    test_pred = model.predict(test["text"])
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS_DIR / f"{task}.joblib")

    report = classification_report(
        test["label"], test_pred, labels=labels, output_dict=True,
        zero_division=0,
    )
    return {
        "task": task,
        "source": DATASETS[task]["repo"],
        "labels": labels,
        "rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "candidates": results,
        "selected_model": selected,
        "test": {
            "macro_f1": round(
                float(f1_score(test["label"], test_pred, average="macro")), 4
            ),
            "accuracy": round(float(accuracy_score(test["label"], test_pred)), 4),
            "per_class": {
                label: {
                    "precision": round(report[label]["precision"], 4),
                    "recall": round(report[label]["recall"], 4),
                    "f1": round(report[label]["f1-score"], 4),
                    "support": int(report[label]["support"]),
                }
                for label in labels
            },
            "confusion_matrix": confusion_matrix(
                test["label"], test_pred, labels=labels
            ).tolist(),
            "slices": slice_metrics(test, test_pred),
        },
    }


def main() -> None:
    metrics = {
        "tasks": [train_task(task) for task in DATASETS],
        "method": (
            "TF-IDF word(1-2)+char_wb(3-5) linear models; selection by "
            "validation macro-F1; test touched once; exact-duplicate "
            "leakage across splits removed at ingest."
        ),
        "limitations": [
            "Sentiment/emotion labels are not mental-health states; this is "
            "not a diagnostic, screening, or crisis-detection tool.",
            "Datasets are public social-media text with their own labelling "
            "noise and demographic skew; performance will differ on "
            "journaling or clinical text.",
            "Roman Urdu spelling normalisation covers common variants only.",
            "Probabilities from linear TF-IDF models are ranking scores, "
            "not calibrated clinical risks.",
        ],
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for task in metrics["tasks"]:
        print(
            f"{task['task']}: selected={task['selected_model']} "
            f"test macro-F1={task['test']['macro_f1']} "
            f"accuracy={task['test']['accuracy']}"
        )
    print(f"Saved {METRICS_PATH}")


if __name__ == "__main__":
    main()
