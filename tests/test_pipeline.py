import pandas as pd

from src.train import build_pipeline, slice_metrics
from sklearn.linear_model import LogisticRegression


def test_pipeline_learns_simple_signal():
    texts = [
        "bohat khush hoon aaj", "khushi mehsoos ho rahi hai",
        "dil khush hai doston ke saath", "aaj ka din achha guzra khushi hui",
        "bohat udaas hoon aaj", "udaasi mehsoos ho rahi hai",
        "dil udaas hai akela hoon", "aaj ka din bura guzra udaas hoon",
    ] * 4
    labels = ["Positive"] * 4 + ["Negative"] * 4
    labels = labels * 4
    pipe = build_pipeline(LogisticRegression(max_iter=500))
    pipe.fit(texts, labels)
    assert pipe.predict(["bohat khush hoon"])[0] == "Positive"
    assert pipe.predict(["bohat udaas akela hoon"])[0] == "Negative"


def test_slice_metrics_reports_negation_slice():
    frame = pd.DataFrame(
        {
            "text": ["neend nahi aayi"] * 20 + ["udaas nahi hoon khush hoon"] * 20,
            "label": ["Negative"] * 20 + ["Positive"] * 20,
        }
    )
    predicted = ["Negative"] * 20 + ["Positive"] * 20
    slices = slice_metrics(frame, predicted)
    assert slices["contains_negation"]["n"] == 40
    assert slices["contains_negation"]["macro_f1"] >= 0
