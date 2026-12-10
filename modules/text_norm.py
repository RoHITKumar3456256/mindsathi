"""Text normalisation and Devanagari-to-Latin transliteration for MindSaathi."""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_SPELLINGS_PATH = _DATA_DIR / "spellings.json"

def _load_spellings() -> dict[str, str]:
    if _SPELLINGS_PATH.exists():
        with _SPELLINGS_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}

_SPELLING_MAP: dict[str, str] = _load_spellings()

# Devanagari to Latin transliteration table (phonetic Hinglish keys)
_DEVANAGARI_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "d",
    "ढ़": "dh", "फ़": "f", "य़": "y",
}

_DEVANAGARI_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
}

_DEVANAGARI_MATRAS = {
    "ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ं": "n", "ँ": "n", "ः": "h", "्": "",
}

_DEVANAGARI_WORD_OVERRIDES = {
    "मरना": "marna",
    "जीना": "jeena",
    "नहीं": "nahi",
    "नही": "nahi",
    "खत्म": "khatam",
    "ज़िंदगी": "zindagi",
    "जिंदगी": "zindagi",
    "खुद": "khud",
    "आत्महत्या": "aatmahatya",
    "जान": "jaan",
    "चाहता": "chahta",
    "चाहती": "chahta",
    "जाना": "jana",
    "उदास": "udas",
    "गुस्सा": "gussa",
    "डर": "darr",
    "घबराहट": "ghabrahat",
    "परेशान": "pareshan",
}

def has_devanagari(text: str) -> bool:
    """Return True if text contains any Devanagari Unicode character."""
    return any("\u0900" <= ch <= "\u097F" for ch in text)

def transliterate_devanagari(text: str) -> str:
    """Transliterate Devanagari script in text to phonetic Latin keys."""
    if not has_devanagari(text):
        return text

    for dev_word, latin_word in _DEVANAGARI_WORD_OVERRIDES.items():
        text = text.replace(dev_word, f" {latin_word} ")

    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _DEVANAGARI_CONSONANTS:
            base = _DEVANAGARI_CONSONANTS[ch]
            if i + 1 < n and text[i + 1] in _DEVANAGARI_MATRAS:
                matra = _DEVANAGARI_MATRAS[text[i + 1]]
                out.append(base + matra)
                i += 2
                continue
            # Inherent 'a' if not at word end
            if i + 1 < n and text[i + 1] not in (" ", "\t", "\n", "।", ",", ".", "!", "?"):
                out.append(base + "a")
            else:
                out.append(base)
            i += 1
        elif ch in _DEVANAGARI_VOWELS:
            out.append(_DEVANAGARI_VOWELS[ch])
            i += 1
        elif ch in _DEVANAGARI_MATRAS:
            out.append(_DEVANAGARI_MATRAS[ch])
            i += 1
        elif ch == "।":
            out.append(" ")
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)

def normalise(text: str) -> str:
    """Normalise text for crisis, emotion, language, and routing pipelines.

    Steps: NFKC -> Devanagari transliteration -> lower-case -> collapse
    repeated letters -> strip punctuation -> apply spelling map.
    """
    if not text or not isinstance(text, str):
        return ""

    s = unicodedata.normalize("NFKC", text)
    s = transliterate_devanagari(s)
    s = s.lower()

    # Collapse 3+ repeated vowels to 1, 3+ repeated consonants to 2
    s = re.sub(r"([aeiou])\1{2,}", r"\1", s)
    s = re.sub(r"([bcdfghjklmnpqrstvwxyz])\1{2,}", r"\1\1", s)

    # Strip punctuation (keep apostrophes inside words briefly, then strip)
    s = re.sub(r"[^\w\s']", " ", s)
    s = s.replace("'", "")

    tokens = s.split()
    mapped: list[str] = []
    for tok in tokens:
        rep = _SPELLING_MAP.get(tok, tok)
        mapped.extend(rep.split())

    return " ".join(mapped)
