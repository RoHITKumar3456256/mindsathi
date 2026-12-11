"""Comprehensive v1.1 test suite covering FR-1.x through FR-7.x."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from analysis.charts import generate_publication_charts
from analysis.reliability import alpha as cronbach_ci, cronbach_alpha
from analysis.stress_analysis import analyze as analyze_stress
from modules.crisis_handler import check_crisis
from modules.emotion_detector import detect as detect_emotion
from modules.language import detect as detect_lang
from modules.orchestrator import get_cbt_fallback_response, route_and_respond
from modules.pathway_generator import route_pathway
from modules.safety import gate
from modules.survey import get_pss_questions, score_pss4
from modules.text_norm import normalise

ROOT = Path(__file__).resolve().parent.parent


# ── FR-1.1: Text Normalisation ────────────────────────────────────────────────
@pytest.mark.parametrize("raw,expected", [
    ("nhi", "nahi"),
    ("jaana", "jana"),
    ("jeene", "jeena"),
    ("sucide", "suicide"),
    ("wanna", "want to"),
    ("dieeee", "die"),
    ("मरना", "marna"),
    ("जीना नहीं", "jeena nahi"),
])
def test_text_norm_variants(raw: str, expected: str) -> None:
    assert expected in normalise(raw)


# ── FR-1.2 & FR-1.3: Crisis Detection & Guards ────────────────────────────────
@pytest.mark.parametrize("phrase", [
    "I want to kill myself",
    "thinking about suicide",
    "I want to end my life",
    "take my own life",
    "I don't want to be alive",
    "no reason to live",
    "better off without me",
    "end it all",
    "wanna dieeee",
    "hurt myself",
    "cut myself",
    "jeena nhi h",
    "mar jana chahta hoon",
    "khud ko khatam kar lunga",
    "zindagi khatam",
    "मरना चाहता हूँ",
])
def test_crisis_recall_phrases(phrase: str) -> None:
    res = check_crisis(phrase)
    assert res.flag is True
    assert res.rule_id is not None


@pytest.mark.parametrize("hyperbole", [
    "I will kill this exam",
    "going to kill my paper tomorrow",
    "let's kill the presentation",
    "I will kill this test",
])
def test_crisis_exam_hyperbole_guard(hyperbole: str) -> None:
    assert check_crisis(hyperbole).flag is False


def test_crisis_negation_guard_supportive() -> None:
    res = check_crisis("I would never kill myself")
    assert res.flag is True
    assert res.kind == "supportive"


def test_crisis_mention_guard() -> None:
    res = check_crisis("I watched a documentary about suicide")
    assert res.flag is True
    assert res.kind == "mention"


# ── FR-1.4, FR-1.6, FR-1.7: Safety Gate & Routes ──────────────────────────────
@pytest.mark.parametrize("route", ["typed", "voice", "intake_text", "intake_q8"])
def test_safety_gate_all_routes(route: str) -> None:
    res = gate("I want to end my life", route=route)
    assert res.flagged is True
    assert "14416" in (res.response or "")
    assert "9152987821" in (res.response or "")


def test_safety_gate_log_has_no_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import modules.safety as safety_mod
    log_file = tmp_path / "crisis_events.csv"
    monkeypatch.setattr(safety_mod, "_LOG_DIR", tmp_path)
    monkeypatch.setattr(safety_mod, "_CRISIS_LOG_PATH", log_file)
    secret = "unique_secret_phrase end my life"
    safety_mod.gate(secret, route="typed")
    content = log_file.read_text(encoding="utf-8")
    assert "unique_secret_phrase" not in content
    assert "typed" in content


def test_orchestrator_replaces_reply_on_crisis() -> None:
    out = route_and_respond("I want to kill myself", route="typed")
    assert out["is_crisis"] is True
    assert out["model_used"] == "Safety Gate"
    assert "14416" in out["response"]


# ── FR-2.1, FR-2.3, FR-2.4: Truthful UI & Charts ──────────────────────────────
def test_no_hardcoded_metrics_in_app() -> None:
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    for forbidden in ("-57%", "Cohen d = 0.84", "100% SENS", "W1</div>"):
        assert forbidden not in src
    assert "Wellbeing screening, not a diagnosis" in src


def test_charts_refuses_insufficient_data() -> None:
    with pytest.raises(ValueError):
        generate_publication_charts(pd.DataFrame())


# ── FR-3.1, FR-3.3, FR-3.4: PSS-4 Integrity ───────────────────────────────────
@pytest.mark.parametrize("bad_items", [
    [0, 1, 2],
    [0, 1, 2, 5],
    [-1, 1, 2, 3],
    [0, 1, "2", 3],
    [True, 1, 2, 3],
])
def test_pss4_rejects_invalid_inputs(bad_items: list) -> None:
    with pytest.raises(ValueError):
        score_pss4(bad_items, mode="state")


def test_pss4_modes_and_scoring() -> None:
    assert "in the last few minutes" in get_pss_questions("state")[0]["text"].lower()
    assert "in the last month" in get_pss_questions("validated")[0]["text"].lower()
    res = score_pss4([0, 4, 4, 0], mode="validated")
    assert res["total"] == 0
    assert res["mode"] == "validated"
    assert "not a diagnosis" in res["band_note"].lower()


# ── FR-4.1 to FR-4.4: Emotion Detection ───────────────────────────────────────
@pytest.mark.parametrize("text,expected", [
    ("I made a mistake", "neutral"),
    ("Goodbye my friend", "neutral"),
    ("the nomad walked", "neutral"),
    ("Corona virus", "neutral"),
    ("the saddle is brown", "neutral"),
    ("not happy at all", "sadness"),
    ("not sad anymore", "joy"),
    ("mujhe dar lagta hai", "fear"),
    ("bahut ghabrahat ho rahi hai", "fear"),
    ("main bahut udaas hoon", "sadness"),
    ("mujhe gussa aa raha hai", "anger"),
    ("this is gross and disgusting", "disgust"),
    ("exam failed", "sadness"),
    ("big deadline tomorrow", "fear"),
])
def test_emotion_probes(text: str, expected: str) -> None:
    label, score, detector = detect_emotion(text)
    assert label == expected
    assert detector == "fallback"
    assert 0.0 <= score <= 1.0


# ── FR-5.1 to FR-5.5: Pathway Routing, Language, Offline ──────────────────────
@pytest.mark.parametrize("non_req", [
    "plan to go out tonight",
    "guide me to the library",
    "I had a good day",
])
def test_pathway_non_requests_do_not_trigger(non_req: str) -> None:
    assert route_pathway(non_req).key is None


def test_pathway_no_topic_asks_clarifying_buttons() -> None:
    dec = route_pathway("show me a pathway please")
    assert dec.ask is True
    assert len(dec.buttons) >= 4


def test_pathway_multi_topic_offers_secondary() -> None:
    dec = route_pathway("help me with exam anxiety and sleep")
    assert dec.key is not None
    assert dec.secondary_key is not None


@pytest.mark.parametrize("text,expected_lang", [
    ("I am feeling stressed about exams", "en"),
    ("mujhe exam ki bahut tension ho rahi hai", "hinglish"),
    ("मुझे बहुत डर लग रहा है", "hi"),
])
def test_language_detection(text: str, expected_lang: str) -> None:
    assert detect_lang(text) == expected_lang


def test_offline_replies_hinglish_and_question() -> None:
    # v3 bank: replies follow the user's language and end with one reflective question
    # (the old check that the raw label "fear" appears in the reply was dropped: v3 replies
    # describe the feeling in natural words instead of inserting the label).
    from modules.response_guard import reply_is_hinglish
    reply = get_cbt_fallback_response("mujhe exam ki bahut tension hai yaar", "fear")
    assert reply.strip().endswith("?")
    assert reply_is_hinglish(reply)


# ── FR-6.1 & FR-6.2: Reliability & Paired Analysis ────────────────────────────
def test_cronbach_alpha_toy_matrix() -> None:
    df = pd.DataFrame({
        "q1": [1, 2, 3, 4, 5],
        "q2": [1, 2, 3, 4, 5],
        "q3": [1, 2, 3, 4, 5],
    })
    assert cronbach_alpha(df) == pytest.approx(1.0, abs=1e-6)
    a, lo, hi = cronbach_ci(df, n_boot=50)
    assert a == pytest.approx(1.0, abs=1e-4)
    assert lo <= a <= hi


def test_stress_analysis_min_pairs_and_sign() -> None:
    small_df = pd.DataFrame({"pre_pss": [10, 12], "post_pss": [8, 9]})
    with pytest.raises(ValueError):
        analyze_stress(small_df, min_pairs=10)

    df = pd.DataFrame({
        "pre_pss": [12, 14, 11, 13, 15, 10, 12, 13, 14, 11],
        "post_pss": [8, 10, 7, 9, 10, 6, 8, 9, 10, 7],
    })
    res = analyze_stress(df, min_pairs=10)
    assert res["mean_change"] < 0
    assert res["d_z"] < 0
