from src.safety import distress_check
from src.textnorm import normalize


def test_roman_urdu_variants_collapse():
    out = normalize("Mujhy bohat udaasi hy, neend nhi aayi")
    assert out == "mujhe bohat udaasi hai neend nahi aayi"
    assert "bohattt" not in normalize("bohattt khush hoon")


def test_urls_and_mentions_removed():
    out = normalize("check https://example.com @someone aaj khush hoon")
    assert "http" not in out and "@" not in out and "khush" in out


def test_distress_phrase_english_triggers_resources():
    result = distress_check("I want to die, everything is pointless")
    assert result["distress_phrase_detected"] is True
    assert any(r["phone"] == "1122" for r in result["resources"])


def test_distress_phrase_roman_urdu_triggers():
    result = distress_check("mein jeena nahi chahta, thak gaya hoon")
    assert result["distress_phrase_detected"] is True


def test_ordinary_sad_text_does_not_trigger_crisis_layer():
    result = distress_check("aaj bohat udaas hoon, doston se baat karni hai")
    assert result["distress_phrase_detected"] is False
