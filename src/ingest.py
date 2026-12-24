"""Download and validate the two public datasets.

    python -m src.ingest

Writes data/processed/<task>_<split>.csv (normalized text + label name) and
data/processed/data_quality_report.json. Exact-duplicate texts that leak
across splits are counted and removed from validation/test so evaluation
cannot be inflated by memorised strings.
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd
import requests

from src.config import DATASETS, PROCESSED_DIR, RAW_DIR, SPLITS
from src.textnorm import normalize


def download(task: str, split: str) -> pd.DataFrame:
    cfg = DATASETS[task]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{cfg['prefix']}-{split}.parquet"
    if not path.exists():
        url = cfg["url_template"].format(split=split)
        print(f"Downloading {task} {split} from {cfg['repo']} ...")
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    return pd.read_parquet(path)


def prepare(task: str) -> dict:
    cfg = DATASETS[task]
    frames: dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        raw = download(task, split)
        frame = pd.DataFrame(
            {
                "text": raw["text"].astype(str).map(normalize),
                "label": [
                    cfg["labels"][int(v)] if str(v).isdigit() else str(v)
                    for v in raw["label"]
                ],
            }
        )
        frame = frame[frame["text"].str.len() > 0].reset_index(drop=True)
        frames[split] = frame

    train_hashes = {
        hashlib.sha1(t.encode()).hexdigest() for t in frames["train"]["text"]
    }
    report: dict = {"task": task, "source": cfg["repo"], "license": cfg["license"]}
    for split in SPLITS:
        frame = frames[split]
        before = len(frame)
        if split != "train":
            keep = [
                hashlib.sha1(t.encode()).hexdigest() not in train_hashes
                for t in frame["text"]
            ]
            frame = frame[keep].reset_index(drop=True)
            frames[split] = frame
        report[split] = {
            "rows_before_dedupe": before,
            "rows": len(frame),
            "leaked_duplicates_removed": before - len(frame),
            "label_counts": frame["label"].value_counts().to_dict(),
            "median_words": float(frame["text"].str.split().str.len().median()),
        }
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_csv(PROCESSED_DIR / f"{task}_{split}.csv", index=False)
    return report


def main() -> None:
    reports = [prepare(task) for task in DATASETS]
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "data_quality_report.json"
    out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
