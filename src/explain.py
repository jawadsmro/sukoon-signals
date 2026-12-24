"""Per-prediction explanations for the linear TF-IDF models.

Contribution of a feature = tf-idf value x class coefficient. Only word
features are surfaced (character n-grams are shown as substrings when they
dominate, which is itself informative about spelling-driven decisions).
"""
from __future__ import annotations

import numpy as np


def top_contributions(model, text: str, label: str, k: int = 6) -> list[dict]:
    features = model.named_steps["features"]
    clf = model.named_steps["clf"]
    classes = list(clf.classes_)
    if label not in classes or not hasattr(clf, "coef_"):
        return []
    coef = clf.coef_[classes.index(label)]
    names: list[str] = []
    blocks = []
    for name, vectorizer in features.transformer_list:
        names.extend(f"{name}:{f}" for f in vectorizer.get_feature_names_out())
        blocks.append(vectorizer.transform([text]))
    from scipy.sparse import hstack

    vector = hstack(blocks).tocsr()
    contributions = vector.multiply(coef).toarray()[0]
    order = np.argsort(contributions)[::-1]
    out = []
    for idx in order:
        if contributions[idx] <= 0 or len(out) >= k:
            break
        out.append(
            {"feature": names[idx], "contribution": round(float(contributions[idx]), 4)}
        )
    return out
