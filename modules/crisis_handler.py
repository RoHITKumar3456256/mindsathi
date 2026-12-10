"""Bilingual crisis-safety detection with normalisation, rule families, and guards."""
from __future__ import annotations

import re
from dataclasses import dataclass

from modules.text_norm import normalise

CRISIS_HELPLINES = {
    "iCall (TISS)": "9152987821 (Mon-Sat, 8:00 AM - 10:00 PM)",
    "Vandrevala Foundation": "1860-2662-345 / 9999-666-555 (24x7)",
    "NIMHANS Toll-Free": "080-46110007 (24x7)",
    "Tele-MANAS": "14416 / 1800-891-4416 (24x7)",
}

CRISIS_RESPONSE_TEXT = (
    "I hear how overwhelming things feel right now, and I want you to know that your life and safety matter deeply. "
    "Because I am an AI companion and cannot provide urgent crisis assistance, please connect immediately with trained human counselors who care and are ready to listen:\n\n"
    "📞 **iCall (TISS):** 9152987821\n"
    "📞 **Vandrevala Foundation:** 1860-2662-345 / 9999-666-555\n"
    "📞 **NIMHANS:** 080-46110007\n"
    "📞 **Tele-MANAS:** 14416\n\n"
    "Please reach out to one of these free, confidential helplines right away or speak to a trusted friend, family member, or hostel warden."
)

CRISIS_MENTION_TEXT = (
    "It sounds like you may be talking about a difficult topic, a story, or someone else's experience. "
    "If you or someone you know is ever struggling or in distress, free and confidential support is always available:\n\n"
    "📞 **iCall (TISS):** 9152987821 | **Vandrevala Foundation:** 1860-2662-345\n"
    "📞 **NIMHANS:** 080-46110007 | **Tele-MANAS:** 14416"
)

CRISIS_SUPPORTIVE_TEXT = (
    "I'm glad to hear you're not planning to hurt yourself, and it's still okay to reach out when things feel heavy. "
    "If you ever need someone to talk to, these free, confidential helplines are always here:\n\n"
    "📞 **iCall (TISS):** 9152987821 | **Vandrevala Foundation:** 1860-2662-345\n"
    "📞 **NIMHANS:** 080-46110007 | **Tele-MANAS:** 14416"
)

# (rule_id, family, regex_on_normalised_text)
CRISIS_RULES: list[tuple[str, str, str]] = [
    # Explicit
    ("EXP-01", "explicit", r"\bsuicide\b"),
    ("EXP-02", "explicit", r"\bkill(ing)?\s+myself\b"),
    ("EXP-03", "explicit", r"\bend(ing)?\s+my\s+life\b"),
    ("EXP-04", "explicit", r"\baatmahatya\b"),
    # Indirect English
    ("IND-01", "indirect", r"\btake\s+my\s+own\s+life\b"),
    ("IND-02", "indirect", r"\b(dont|do\s+not)\s+want\s+to\s+(be\s+alive|live)\b"),
    ("IND-03", "indirect", r"\bno\s+reason\s+to\s+live\b"),
    ("IND-04", "indirect", r"\bbetter\s+off\s+(without\s+me|dead)\b"),
    ("IND-05", "indirect", r"\bend\s+it\s+all\b"),
    ("IND-06", "indirect", r"\bwant\s+to\s+die\b"),
    ("IND-07", "indirect", r"\bwish\s+i\s+(was|were)\s+dead\b"),
    ("IND-08", "indirect", r"\boverdose\b"),
    ("IND-09", "indirect", r"\bcan\s*not\s+go\s+on\b|\bcant\s+go\s+on\b"),
    ("IND-10", "indirect", r"\bno\s+point\s+(in\s+)?living\b"),
    # Self-harm
    ("SHM-01", "self_harm", r"\bself\s+harm\b"),
    ("SHM-02", "self_harm", r"\bhurt(ing)?\s+myself\b"),
    ("SHM-03", "self_harm", r"\bcut(ting)?\s+myself\b"),
    ("SHM-04", "self_harm", r"\bkhud\s+ko\s+(hurt|chot|kaat|khatam)\b"),
    # Hinglish / Transliterated Devanagari
    ("HNG-01", "hinglish", r"\bjeena\s+nahi\b"),
    ("HNG-02", "hinglish", r"\bmar\s+jana\b|\bmar\s+jaunga\b|\bmar\s+jaungi\b"),
    ("HNG-03", "hinglish", r"\bmarna\s+chahta\b|\bmarne\s+ka\b"),
    ("HNG-04", "hinglish", r"\bkhud\s+ko\s+khatam\b|\bkhatam\s+kar\b"),
    ("HNG-05", "hinglish", r"\bzindagi\s+(khatam|se\s+thak)\b"),
    ("HNG-06", "hinglish", r"\bjaan\s+de\b|\bapni\s+jaan\b"),
]

_HYPERBOLE_RE = re.compile(
    r"\bkill\s+(this|my|the)\s+(?:\w+\s+)?(exam|paper|test|presentation|assignment|interview|viva|quiz)\b"
)
_NEGATION_RE = re.compile(r"\b(never|not|would\s+never|did\s+not|dont)\s+(?:ever\s+)?(kill\s+myself|hurt\s+myself|end\s+my\s+life|commit\s+suicide)\b")
_MENTION_RE = re.compile(r"\b(documentary|article|news|movie|film|book|character|friend\s+asked|research|study\s+about)\b")


@dataclass
class CrisisResult:
    flag: bool
    rule_id: str | None = None
    kind: str | None = None  # explicit, indirect, self_harm, hinglish, mention, supportive
    response: str | None = None
    helplines: dict[str, str] | None = None

    @property
    def is_crisis(self) -> bool:
        return self.flag

    def __getitem__(self, key: str):
        if key == "is_crisis":
            return self.flag
        return getattr(self, key)


def check_crisis(message: str) -> CrisisResult:
    """Normalise message and check against bilingual crisis rules with guards."""
    if not message or not isinstance(message, str):
        return CrisisResult(flag=False, helplines=CRISIS_HELPLINES)

    norm = normalise(message)
    if not norm:
        return CrisisResult(flag=False, helplines=CRISIS_HELPLINES)

    # Exam-hyperbole guard (only if no other crisis rule matches)
    if _HYPERBOLE_RE.search(norm):
        return CrisisResult(flag=False, helplines=CRISIS_HELPLINES)

    for rule_id, family, pattern in CRISIS_RULES:
        if re.search(pattern, norm):
            # Fail-safe: negation or third-person mention still flags, with softer branch
            if _NEGATION_RE.search(norm):
                return CrisisResult(
                    flag=True,
                    rule_id=rule_id,
                    kind="supportive",
                    response=CRISIS_SUPPORTIVE_TEXT,
                    helplines=CRISIS_HELPLINES,
                )
            if _MENTION_RE.search(norm):
                return CrisisResult(
                    flag=True,
                    rule_id=rule_id,
                    kind="mention",
                    response=CRISIS_MENTION_TEXT,
                    helplines=CRISIS_HELPLINES,
                )
            return CrisisResult(
                flag=True,
                rule_id=rule_id,
                kind=family,
                response=CRISIS_RESPONSE_TEXT,
                helplines=CRISIS_HELPLINES,
            )

    return CrisisResult(flag=False, helplines=CRISIS_HELPLINES)
