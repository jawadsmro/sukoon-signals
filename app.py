"""Streamlit demo: streamlit run app.py (after ingest + train)."""
import joblib
import streamlit as st

from src.config import ARTIFACTS_DIR, DATASETS
from src.explain import top_contributions
from src.safety import distress_check
from src.textnorm import normalize

st.set_page_config(page_title="Sukoon Signals", page_icon="🌿")
st.title("🌿 Sukoon Signals")
st.caption(
    "Privacy-first bilingual (Roman Urdu + English) digital-wellbeing text "
    "analytics for e-therapy research. Not a diagnostic or crisis tool. "
    "Text you type is processed locally and never stored."
)

task = st.selectbox("Task", list(DATASETS))
text = st.text_area(
    "Write a sentence (Roman Urdu or English)",
    placeholder="aaj bohat udaas mehsoos kar raha hoon, neend bhi nahi aayi",
)

if st.button("Analyze") and text.strip():
    safety = distress_check(text)
    if safety["distress_phrase_detected"]:
        st.error(safety["message_en"])
        st.write(safety["message_ur"])
        for resource in safety["resources"]:
            st.write(f"- **{resource['name']}**: {resource['phone']} ({resource['note']})")
        st.caption(safety["note"])
    else:
        path = ARTIFACTS_DIR / f"{task}.joblib"
        if not path.exists():
            st.warning("Train first: python -m src.ingest && python -m src.train")
        else:
            model = joblib.load(path)
            normalized = normalize(text)
            probabilities = model.predict_proba([normalized])[0]
            classes = list(model.named_steps["clf"].classes_)
            ranked = sorted(zip(classes, probabilities), key=lambda x: -x[1])
            label, probability = ranked[0]
            st.metric("Predicted tone", label, f"{probability:.1%} confidence")
            st.bar_chart({c: float(p) for c, p in ranked})
            st.write("**Why? Top contributing features**")
            for item in top_contributions(model, normalized, label):
                st.write(f"- `{item['feature']}` (+{item['contribution']})")
            st.caption(f"Normalized text: {normalized}")
