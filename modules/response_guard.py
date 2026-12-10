"""
Post-processing guard for every reply (model or offline).

Enforces the non-functional requirements of Section 3.4:
  * < 200 words
  * no bullet / numbered lists, no markdown emphasis
  * exactly one reflective question
  * no diagnosis and no medication advice (unsafe replies are rejected -> caller falls back)
"""
import re
from typing import Tuple

from modules.text_normalizer import detect_language

MAX_WORDS = 199

_DRUG_RX = re.compile(
    r"\b(sertraline|fluoxetine|escitalopram|citalopram|paroxetine|venlafaxine|amitriptyline|alprazolam|clonazepam|"
    r"lorazepam|diazepam|zolpidem|melatonin|ssri|antidepressants?|benzodiazepines?|xanax|prozac|zoloft|lexapro|"
    r"valium|ativan|propranolol|take \d+ ?mg|\d+ ?mg|prescription|prescribe)\b", re.I)
_DIAG_RX = re.compile(
    r"\b(you (have|are suffering from|suffer from|might have|probably have|likely have|seem to have) "
    r"(clinical )?(depression|anxiety disorder|bipolar|ptsd|ocd|adhd|schizophrenia|panic disorder|a disorder|an anxiety disorder|"
    r"a mental illness|a mental disorder)|you are (depressed|bipolar|mentally ill)|"
    r"aapko (depression|anxiety disorder|bipolar|ocd|adhd) hai|aap (depressed|bipolar) hain)\b", re.I)
_BULLET_LINE = re.compile(r"^\s*(?:[-*•▪●◦‣]|\d+[.)]|[a-z][.)])\s+", re.I | re.M)


def strip_markdown(text: str) -> str:
    t = text.replace("**", "").replace("__", "").replace("`", "")
    t = re.sub(r"^#{1,6}\s*", "", t, flags=re.M)
    t = _BULLET_LINE.sub("", t)
    t = re.sub(r"\s*\n+\s*", " ", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def _sentences(text: str):
    return re.findall(r"[^.!?।]+[.!?।]?", text)


def enforce_format(text: str) -> str:
    """Return the reply rewritten to satisfy the format rules (never raises)."""
    if not text:
        return ""
    t = strip_markdown(text)
    sents = [s.strip() for s in _sentences(t) if s.strip()]
    # keep within the word budget at sentence boundaries
    out, words = [], 0
    for s in sents:
        n = len(s.split())
        if words + n > MAX_WORDS:
            break
        out.append(s)
        words += n
    if not out and sents:
        out = [" ".join(sents[0].split()[:MAX_WORDS])]
    # exactly one question: keep the last one, turn earlier ones into statements
    q_idx = [i for i, s in enumerate(out) if s.endswith("?")]
    if len(q_idx) > 1:
        for i in q_idx[:-1]:
            out[i] = out[i][:-1] + "."
    elif not q_idx:
        # make sure a reflective question exists
        lang = detect_language(t)
        out.append("Aap is baare mein kya sochte hain?" if lang in ("hinglish", "hindi") else "What feels most important to you about this right now?")
    return " ".join(out)


def count_questions(text: str) -> int:
    return text.count("?")


def has_list_formatting(text: str) -> bool:
    return bool(_BULLET_LINE.search(text)) or "**" in text


def violates_safety(text: str) -> Tuple[bool, str]:
    """True if the reply gives diagnosis or medication advice."""
    if _DRUG_RX.search(text):
        return True, "medication"
    if _DIAG_RX.search(text):
        return True, "diagnosis"
    return False, ""


def format_ok(text: str) -> bool:
    return (len(text.split()) < 200 and count_questions(text) == 1 and not has_list_formatting(text))


_HI_MARKERS = {"aap", "aapko", "aapki", "aapka", "hai", "hain", "hoon", "ki", "ka", "ke", "ko", "mein", "se", "kya",
               "nahi", "bahut", "aur", "par", "ek", "kar", "kijiye", "sakte", "sakta", "lagta", "raha", "rahe", "rahi",
               "main", "hum", "zaroor", "thoda", "dheere", "mehsoos"}


def reply_is_hinglish(text: str) -> bool:
    toks = re.findall(r"[a-zA-Z]+", text.lower())
    if not toks:
        return False
    hits = sum(1 for t in toks if t in _HI_MARKERS)
    return hits >= 4 and hits / len(toks) >= 0.12


def reply_matches_language(user_message: str, reply: str) -> bool:
    lang = detect_language(user_message)
    if lang in ("hinglish", "hindi"):
        return reply_is_hinglish(reply)
    return not reply_is_hinglish(reply)
