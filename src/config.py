"""Configuration for Sukoon Signals."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# Public datasets (downloaded at ingest time, never redistributed in-repo).
DATASETS = {
    "roman_urdu_sentiment": {
        "repo": "ayeshasameer/roman-urdu-sentiment-analysis",
        "license": "MIT (as tagged on Hugging Face)",
        "url_template": (
            "https://huggingface.co/datasets/ayeshasameer/"
            "roman-urdu-sentiment-analysis/resolve/main/data/{split}-00000-of-00001.parquet"
        ),
        "prefix": "ru",
        "labels": ["Negative", "Neutral", "Positive"],
    },
    "english_emotion": {
        "repo": "dair-ai/emotion",
        "license": "See dataset card on Hugging Face",
        "url_template": (
            "https://huggingface.co/datasets/dair-ai/emotion/resolve/main/"
            "split/{split}-00000-of-00001.parquet"
        ),
        "prefix": "em",
        # dair-ai/emotion label ids: 0 sadness, 1 joy, 2 love,
        # 3 anger, 4 fear, 5 surprise.
        "labels": ["sadness", "joy", "love", "anger", "fear", "surprise"],
    },
}
SPLITS = ("train", "validation", "test")

# Support resources shown by the safety layer (Pakistan). Numbers checked
# December 2026 against public listings; hours can change, so the UI tells
# users to try the next line / 1122 if one does not connect.
SUPPORT_RESOURCES_PK = [
    {"name": "Umang Pakistan", "phone": "0311-7786264", "note": "Free mental-health helpline, listed 24/7"},
    {"name": "Taskeen Health Initiative", "phone": "0316-8275336", "note": "Free telephone support, Mon-Sat"},
    {"name": "Rozan Counselling Helpline", "phone": "0800-22444", "note": "Toll-free, Mon-Fri"},
    {"name": "Sehat Tahaffuz / Humraaz", "phone": "1166", "note": "Government health helpline"},
    {"name": "Rescue / emergency", "phone": "1122", "note": "Immediate danger"},
]
