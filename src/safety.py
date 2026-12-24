"""Safety layer: explicit distress-phrase detection + supportive resources.

This is deliberately a transparent phrase matcher, not a learned
"self-harm detector". A classifier trained on sentiment/emotion labels
must never be presented as crisis detection. When an explicit phrase is
present, the system stops analysing and surfaces human support instead.
False positives are acceptable here; silent misses are the failure mode
this layer cannot fully prevent, and the docs say so.
"""
from __future__ import annotations

from src.config import SUPPORT_RESOURCES_PK
from src.textnorm import normalize

DISTRESS_PHRASES = [
    # English
    "kill myself", "end my life", "want to die", "suicide",
    "hurt myself", "harm myself", "no reason to live",
    "better off dead", "end it all",
    # Roman Urdu
    "marna chahta", "marna chahti", "khudkushi", "khud kushi",
    "jeena nahi chahta", "jeena nahi chahti", "zindagi khatam",
    "mar jaon", "mar jaun", "apni jaan",
]


def distress_check(text: str) -> dict:
    normalized = normalize(text)
    matched = [p for p in DISTRESS_PHRASES if p in normalized]
    if not matched:
        return {"distress_phrase_detected": False}
    return {
        "distress_phrase_detected": True,
        "matched_phrases": matched,
        "message_en": (
            "It sounds like you may be going through something very hard. "
            "This prototype cannot help in a crisis, but people can. "
            "Please consider reaching out right now:"
        ),
        "message_ur": (
            "Lagta hai aap mushkil waqt se guzar rahe hain. Yeh prototype "
            "bohran mein madad nahi kar sakta, lekin log kar sakte hain. "
            "Barah-e-karam abhi kisi se rabta karein:"
        ),
        "resources": SUPPORT_RESOURCES_PK,
        "note": (
            "If a number does not connect, try the next one or call 1122. "
            "Hours and numbers can change."
        ),
    }
