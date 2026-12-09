"""Checks for the answer-accuracy script's scoring helpers (no models, no API)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "eval"))
from locomo_answer_eval import Cache, normalize, token_f1  # noqa: E402


def test_token_f1():
    assert token_f1("7 May 2023", "7 May 2023") == 1.0
    assert abs(token_f1("The 7th of May", "7 May 2023") - 1 / 3) < 1e-9
    assert token_f1("I don't know", "Paris") == 0.0
    assert token_f1("", "Paris") == 0.0


def test_normalize_drops_case_punctuation_and_articles():
    assert normalize("The Rolex, a watch!") == ["rolex", "watch"]


def test_cache_key_depends_on_model_and_prompt():
    assert Cache.key("m1", "p") != Cache.key("m2", "p")
    assert Cache.key("m1", "p") == Cache.key("m1", "p")
