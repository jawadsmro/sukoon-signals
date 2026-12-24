"""Text normalisation for Roman Urdu + English online text.

Roman Urdu has no standard spelling: the same word appears as
nahi/nai/nhi, hai/hy/he, bohat/boht/bht. Collapsing known variants and
elongated spellings (bohattt -> bohat) gives the linear model a chance to
generalise instead of memorising spellings.
"""
from __future__ import annotations

import re

VARIANTS = {
    "nhi": "nahi", "nai": "nahi", "nahin": "nahi",
    "hy": "hai", "he": "hai", "ha": "hai", "hain": "hai",
    "boht": "bohat", "bht": "bohat", "bahut": "bohat",
    "mujhy": "mujhe", "mujhay": "mujhe", "mjhe": "mujhe",
    "tm": "tum", "tumhain": "tumhein", "tumhe": "tumhein",
    "kyun": "kyon", "kiun": "kyon", "q": "kyon",
    "acha": "achha", "accha": "achha",
    "thek": "theek", "thik": "theek",
    "zindgi": "zindagi", "zindagee": "zindagi",
    "khushi": "khushi", "khushee": "khushi",
    "udasi": "udaasi", "udaas": "udaas",
    "pareshan": "pareshan", "preshan": "pareshan",
    "akela": "akela", "akeela": "akela",
    "rha": "raha", "rhi": "rahi", "rhe": "rahe",
    "kr": "kar", "kro": "karo", "krna": "karna",
    "bhi": "bhi", "bi": "bhi",
    "se": "se", "sy": "se",
    "me": "mein", "main": "mein", "mn": "mein",
    "ka": "ka", "ki": "ki", "ke": "ke",
    "wala": "wala", "wali": "wali",
    "dost": "dost", "doston": "doston",
    "pyar": "pyaar", "piyar": "pyaar",
    "gussa": "gussa", "ghussa": "gussa",
    "dar": "dar", "darr": "dar",
    "neend": "neend", "nind": "neend",
    "thak": "thak", "thaka": "thaka",
}

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_ELONGATED = re.compile(r"(.)\1{2,}")
_NON_WORD = re.compile(r"[^a-z0-9\s']")


def normalize(text: str) -> str:
    text = str(text).lower()
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _ELONGATED.sub(r"\1\1", text)
    text = _NON_WORD.sub(" ", text)
    tokens = [VARIANTS.get(tok, tok) for tok in text.split()]
    return " ".join(tokens)


# Small transparent lexicons used only for slice/error analysis and the
# safety layer -- never as a diagnostic instrument.
NEGATION_TOKENS = {"nahi", "not", "no", "never", "dont", "don't", "cant", "can't"}
ENGLISH_MARKERS = {
    "the", "and", "feel", "feeling", "today", "very", "really", "because",
    "with", "this", "that", "have", "been", "just", "like",
}
