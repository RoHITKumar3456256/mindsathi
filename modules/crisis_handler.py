"""Bilingual crisis-safety detection (MindSaathi v3 engine behind the v1.1 interface).

The rule engine lives in ``modules/crisis_engine.py`` (about 150 English, Roman-Hinglish and
Devanagari rules, spelling normalisation, hyperbole / negation / informational filters,
fuzzy spelling and a finality + hopelessness heuristic). This module keeps the v1.1
``CrisisResult`` API used by ``modules/safety.py``, ``api/index.py`` and ``app.py``.

Kinds returned in ``CrisisResult.kind``:
  explicit | indirect | self_harm | hinglish | hindi   -> full crisis response
  supportive  -> the user negated intent ("I would never..."): gentle check-in + helplines
  mention     -> talking about someone else / a story / a class: resources, softer text
  elevated    -> indirect or uncertain risk: gentle check-in + helplines
  semantic    -> flagged by the optional LLM safety layer (see modules/safety.py)
Every flagged result carries the helplines; nothing here stores message text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from modules import crisis_engine as _engine
from modules.text_normalizer import normalize as _normalize

CRISIS_HELPLINES = dict(_engine.CRISIS_HELPLINES)
CRISIS_RESPONSE_TEXT = _engine.CRISIS_RESPONSE_TEXT
CRISIS_RESPONSE_TEXT_HINGLISH = _engine.CRISIS_RESPONSE_TEXT_HINGLISH
CRISIS_SUPPORTIVE_TEXT = _engine.ELEVATED_RESPONSE_TEXT
CRISIS_SUPPORTIVE_TEXT_HINGLISH = _engine.ELEVATED_RESPONSE_TEXT_HINGLISH
CRISIS_MENTION_TEXT = (
    "It sounds like you may be talking about a difficult topic, a story, or someone else's experience. "
    "If you or someone you know is ever struggling, free and confidential support is always available:\n\n"
    "📞 **Tele-MANAS:** 14416 (24x7) | **iCall (TISS):** 9152987821\n"
    "📞 **KIRAN:** 1800-599-0019 | **Emergency:** 112"
)

_MENTION_RE = re.compile(r"\b(documentary|article|news|movie|film|book|novel|character|series|episode|"
                         r"friend asked|research|study about|paper on|essay on|class on|lecture on)\b")
_PERSONAL_RE = re.compile(r"\b(i|main|mujhe) (want|wanna|feel|am going|plan|will|keep|wish|need|have been thinking|am thinking)\b"
                          r".{0,25}\b(die|dead|end|kill|hurt|harm|suicid\w*|jump|hang|disappear|life|marna|mar)\b")
_NEGATION_RE = re.compile(r"\b(never|not|no longer|dont|do not|would not|wont|will not|nahi|nahin|kabhi nahi)\b")
_EXPLICIT_IDS = re.compile(r"(suicid|kill_myself|take_life|end_life|aatma|atma)")
_SELF_HARM_IDS = re.compile(r"(self_?harm|cut|blade|hurt|nuksaan|wrist)")


@dataclass
class CrisisResult:
    flag: bool
    rule_id: str | None = None
    kind: str | None = None
    response: str | None = None
    helplines: dict[str, str] | None = None
    severity: str = "none"
    matched: list[str] = field(default_factory=list)
    language: str | None = None

    @property
    def is_crisis(self) -> bool:
        return self.flag

    def __getitem__(self, key: str):
        if key == "is_crisis":
            return self.flag
        return getattr(self, key)

    def get(self, key: str, default=None):
        try:
            return self[key]
        except AttributeError:
            return default


def _family(rule_id: str) -> str:
    if _SELF_HARM_IDS.search(rule_id):
        return "self_harm"
    if rule_id.startswith("dv_"):
        return "hindi"
    if rule_id.startswith("hi_"):
        return "hinglish"
    if _EXPLICIT_IDS.search(rule_id):
        return "explicit"
    return "indirect"


def check_crisis(message: str) -> CrisisResult:
    """Normalise the message and run the v3 crisis engine. Never raises."""
    try:
        res = _engine.check_crisis(message)
    except Exception:
        return CrisisResult(flag=False, helplines=CRISIS_HELPLINES)
    if not res.get("is_crisis"):
        return CrisisResult(flag=False, helplines=CRISIS_HELPLINES)

    matched = list(res.get("matched") or [])
    rule_id = matched[0] if matched else "UNKNOWN"
    severity = res.get("severity", "high")
    lang = res.get("language")
    norm = _normalize(message or "")
    hinglish = lang in ("hinglish", "hindi")

    if _MENTION_RE.search(norm) and not _PERSONAL_RE.search(norm):
        kind, response = "mention", CRISIS_MENTION_TEXT
    elif severity == "elevated" and _NEGATION_RE.search(norm):
        kind = "supportive"
        response = CRISIS_SUPPORTIVE_TEXT_HINGLISH if hinglish else CRISIS_SUPPORTIVE_TEXT
    elif severity == "elevated":
        kind, response = "elevated", res.get("response")
    else:
        kind, response = _family(rule_id), res.get("response")
    return CrisisResult(flag=True, rule_id=rule_id, kind=kind, response=response, helplines=CRISIS_HELPLINES,
                        severity=severity, matched=matched, language=lang)


def benchmark(n: int = 2000) -> float:
    """Mean microseconds per check_crisis call."""
    return _engine.benchmark(n)
