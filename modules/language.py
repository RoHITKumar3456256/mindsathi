"""Language detection for English, Hindi (Devanagari), and Hinglish."""
from __future__ import annotations

from modules.text_norm import has_devanagari, normalise

HINGLISH_MARKERS = {
    "main", "mein", "hum", "tum", "aap", "mujhe", "mujhko", "mera", "meri", "mere",
    "tera", "teri", "tere", "kya", "kyun", "kyunki", "kaise", "kaisa", "kaisi",
    "kab", "kahan", "kaun", "nahi", "na", "mat", "haan", "ha", "ji", "bhai",
    "yaar", "dost", "ghar", "mummy", "papa", "maa", "baap", "parivar", "family",
    "padhai", "pariksha", "zindagi", "jeena", "marna", "khatam", "udas", "darr",
    "ghabrahat", "pareshan", "thak", "gaya", "gayi", "gaye", "raha", "rahi",
    "rahe", "hoon", "hun", "hai", "hain", "tha", "thi", "the", "ho", "hota",
    "hoti", "kar", "karo", "karna", "karne", "kiya", "karta", "karti", "lagta",
    "lagti", "laga", "lagi", "bura", "accha", "acha", "bahut", "bohot", "zyada",
    "kam", "kuch", "sab", "koi", "abhi", "aaj", "kal", "raat", "neend", "dil",
    "mann", "dimag", "tension", "samajh", "batao", "bolo", "sunno", "suno",
    "chahiye", "chahta", "chahti", "sakta", "sakti", "pata", "toh", "bhi", "aur",
    "par", "lekin", "agar", "jab", "tab", "se", "ko", "ka", "ki", "ke", "pe",
}


def detect(text: str) -> str:
    """Detect language as 'hi', 'hinglish', or 'en'.

    Devanagari script -> 'hi' (or 'hinglish' if mixed, treated as Hinglish for replies).
    >= 2 Hinglish marker words -> 'hinglish'.
    Otherwise -> 'en'.
    """
    if not text or not isinstance(text, str):
        return "en"

    if has_devanagari(text):
        return "hi"

    norm = normalise(text)
    tokens = set(norm.split())
    hits = len(tokens & HINGLISH_MARKERS)
    if hits >= 2:
        return "hinglish"
    return "en"
