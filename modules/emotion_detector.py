"""Emotion detection with word-boundary Hinglish/English fallback and optional transformer."""
from __future__ import annotations

import re
from typing import Any

from modules.text_norm import normalise

EMOTION_LABELS = ("joy", "sadness", "fear", "anger", "disgust", "surprise", "neutral")
VALID_EMOTIONS = list(EMOTION_LABELS)  # used by tests/test_emotion.py and app.py

# Word-boundary lexicons (normalised tokens/phrases) -> weight
_LEXICONS: dict[str, dict[str, float]] = {
    "joy": {
        "happy": 1.0, "glad": 0.9, "excited": 1.0, "great": 0.8, "good": 0.7,
        "awesome": 0.9, "relieved": 0.9, "calm": 0.8, "peaceful": 0.8, "proud": 0.9,
        "khush": 1.0, "khushi": 1.0, "badiya": 0.8, "badhiya": 0.8, "mast": 0.8,
        "acha": 0.7, "accha": 0.7, "shukriya": 0.7, "better": 0.6, "cleared": 0.8,
    },
    "sadness": {
        "sad": 1.0, "depressed": 1.0, "lonely": 1.0, "alone": 0.8, "hopeless": 1.0,
        "crying": 1.0, "cry": 0.9, "hurt": 0.8, "broken": 0.9, "empty": 0.9,
        "low": 0.7, "down": 0.6, "tired": 0.6, "exhausted": 0.8, "miss": 0.6,
        "udas": 1.0, "dukh": 1.0, "dukhi": 1.0, "rona": 1.0, "ro": 0.7,
        "akela": 0.9, "akele": 0.9, "toot": 0.8, "thak": 0.7, "bekar": 0.6,
    },
    "fear": {
        "scared": 1.0, "afraid": 1.0, "anxious": 1.0, "anxiety": 1.0, "worried": 0.9,
        "worry": 0.9, "nervous": 0.9, "panic": 1.0, "panicking": 1.0, "terrified": 1.0,
        "stressed": 0.9, "stress": 0.8, "overwhelmed": 0.9, "darr": 1.0, "dar": 0.9,
        "ghabrahat": 1.0, "ghabra": 0.9, "chinta": 0.9, "tension": 0.9, "bechain": 0.9,
        "lagta": 0.3,
    },
    "anger": {
        "angry": 1.0, "mad": 1.0, "furious": 1.0, "annoyed": 0.8, "frustrated": 0.9,
        "irritated": 0.8, "hate": 0.9, "unfair": 0.8, "scream": 0.8,
        "gussa": 1.0, "chid": 0.8, "chidh": 0.8, "pagal": 0.6, "dimag": 0.4,
    },
    "disgust": {
        "disgusted": 1.0, "disgust": 1.0, "gross": 0.9, "yuck": 0.9, "nauseating": 0.9,
        "sick": 0.7, "toxic": 0.8, "pathetic": 0.8, "ghin": 1.0, "bakwas": 0.8,
        "ganda": 0.8, "gandi": 0.8,
    },
    "surprise": {
        "surprised": 1.0, "shocked": 1.0, "unexpected": 0.9, "wow": 0.8, "whoa": 0.8,
        "omg": 0.8, "hairan": 1.0, "achanak": 0.8, "shock": 0.9,
    },
}

_PHRASE_CUES: list[tuple[str, str, float]] = [
    ("dar lagta", "fear", 1.1),
    ("darr lagta", "fear", 1.1),
    ("dar lag", "fear", 1.0),
    ("gussa aata", "anger", 1.1),
    ("rona aata", "sadness", 1.1),
    ("neend nahi", "fear", 0.9),
]

# Event-only cues -> (emotion, confidence=0.5)
_EVENT_CUES: list[tuple[str, str]] = [
    ("exam failed", "sadness"),
    ("failed exam", "sadness"),
    ("fail ho gaya", "sadness"),
    ("backlog", "fear"),
    ("breakup", "sadness"),
    ("broke up", "sadness"),
    ("fight", "anger"),
    ("jhagda", "anger"),
    ("result", "fear"),
    ("deadline", "fear"),
    ("placement", "fear"),
    ("rejected", "sadness"),
    ("scolded", "sadness"),
    ("assignment", "fear"),
]

_NEGATION_WORDS = {"not", "no", "never", "dont", "cant", "wont", "nahi", "na", "mat"}
_NEGATION_FLIP = {"joy": "sadness", "sadness": "joy"}

_TRANSFORMER_PIPE: Any = None
_TRANSFORMER_STATUS: str = "not_loaded"


def get_transformer_status() -> str:
    return _TRANSFORMER_STATUS


def _load_transformer() -> Any:
    global _TRANSFORMER_PIPE, _TRANSFORMER_STATUS
    if _TRANSFORMER_PIPE is not None:
        return _TRANSFORMER_PIPE
    try:
        from transformers import pipeline
        _TRANSFORMER_PIPE = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=1,
        )
        _TRANSFORMER_STATUS = "loaded"
        return _TRANSFORMER_PIPE
    except Exception as exc:
        _TRANSFORMER_STATUS = f"unavailable: {exc}"
        return None


def _detect_fallback(text: str) -> tuple[str, float, str]:
    """v3 bilingual lexicon first (word boundaries, event cues, negation, disgust class);
    when it finds nothing, the v1.1 weighted lexicon and event cues get a second look."""
    try:
        from modules.emotion_lexicon import _fallback_emotion_detector as _v3
        r = _v3(text)
        label = str(r.get("label", "neutral")).lower()
        if label in EMOTION_LABELS and label != "neutral":
            return (label, round(min(0.95, max(0.45, float(r.get("score", 0.6)))), 3), "fallback")
    except Exception:
        pass
    return _detect_fallback_v11(text)


def _detect_fallback_v11(text: str) -> tuple[str, float, str]:
    norm = normalise(text)
    if not norm:
        return ("neutral", 0.0, "fallback")

    scores: dict[str, float] = {lbl: 0.0 for lbl in EMOTION_LABELS if lbl != "neutral"}

    # Check multi-word Hinglish phrases first
    for phrase, emo, weight in _PHRASE_CUES:
        if re.search(rf"\b{re.escape(phrase)}\b", norm):
            scores[emo] += weight

    tokens = norm.split()
    for idx, tok in enumerate(tokens):
        # 3-token negation window before current token
        window = tokens[max(0, idx - 3) : idx]
        negated = any(w in _NEGATION_WORDS for w in window)

        for emo, lex in _LEXICONS.items():
            if tok in lex:
                w = lex[tok]
                target_emo = _NEGATION_FLIP.get(emo, emo) if negated else emo
                scores[target_emo] += w

    best_emo = max(scores, key=lambda k: scores[k])
    best_score = scores[best_emo]

    if best_score > 0:
        conf = min(0.95, 0.5 + 0.15 * best_score)
        if conf >= 0.45:
            return (best_emo, round(conf, 3), "fallback")

    # Event-only cues at 0.5 confidence
    for cue, emo in _EVENT_CUES:
        if re.search(rf"\b{re.escape(cue)}\b", norm):
            return (emo, 0.5, "fallback")

    return ("neutral", 0.4, "fallback")


def detect(text: str, use_transformer: bool = False) -> tuple[str, float, str]:
    """Detect emotion returning (label, score, detector)."""
    if use_transformer:
        pipe = _load_transformer()
        if pipe is not None:
            try:
                res = pipe(text[:512])
                top = res[0][0] if isinstance(res[0], list) else res[0]
                return (str(top["label"]).lower(), round(float(top["score"]), 3), "transformer")
            except Exception:
                pass
    return _detect_fallback(text)


def detect_emotion(text: str, use_transformer: bool = False) -> dict[str, Any]:
    """Backwards-compatible dict wrapper for app.py."""
    if not text or not str(text).strip():
        return {"emotion": "neutral", "confidence": 1.0, "label": "neutral", "score": 1.0, "detector": "fallback"}
    label, score, detector = detect(text, use_transformer=use_transformer)
    # both key styles: app.py and tests/test_emotion.py read label/score, the API reads emotion/confidence
    return {"emotion": label, "confidence": score, "label": label, "score": score, "detector": detector}
