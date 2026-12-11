"""
Text normalisation shared by the crisis gate, emotion detector and pathway router.

Goals
-----
* Make matching robust to case, Unicode forms, repeated letters ("diiie"),
  leet-speak ("su1c1de"), punctuation/emoji noise and the many spellings of
  common Hinglish words (nhi / nahin / nai -> nahi).
* Keep Devanagari intact (the crisis gate has Devanagari patterns) but unify
  nukta / chandrabindu variants so one pattern matches all common spellings.
"""

import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})

# Token level canonical spellings for Roman-script Hinglish.  Keys are what
# students actually type; values are the single spelling used in patterns.
HINGLISH_CANON = {
    # negation
    "nhi": "nahi", "nahin": "nahi", "nai": "nahi", "nahii": "nahi", "nahe": "nahi", "nhin": "nahi", "nae": "nahi",
    "na": "na",
    # jeena / jeene / jina
    "jina": "jeena", "jeena": "jeena", "jeene": "jeena", "jine": "jeena", "jeenaa": "jeena", "jeeney": "jeena",
    "jinaa": "jeena", "jeeni": "jeena", "jee": "jee",
    # marna / mar jana
    "marna": "marna", "marne": "marna", "maarna": "marna", "marnaa": "marna", "maarne": "marna",
    "jana": "jaana", "jaana": "jaana", "jaanaa": "jaana", "jaane": "jaana", "jane": "jaana", "jaun": "jaun",
    "jaunga": "jaunga", "jaungi": "jaungi", "jaaunga": "jaunga", "jaaungi": "jaungi", "jaonga": "jaunga",
    "jaongi": "jaungi", "jaunga.": "jaunga",
    "maar": "mar",
    # chahta / chahti
    "chahta": "chahta", "chahata": "chahta", "chaahta": "chahta", "chahti": "chahti", "chahati": "chahti",
    "chaahti": "chahti", "chahiye": "chahiye", "chahta.": "chahta",
    # khatam
    "khatm": "khatam", "khatham": "khatam", "khtm": "khatam", "khatamm": "khatam", "khattam": "khatam",
    "khatan": "khatam", "kathm": "khatam",
    # zindagi
    "zindagi": "zindagi", "zindgi": "zindagi", "jindagi": "zindagi", "jindgi": "zindagi", "zindagee": "zindagi",
    "zindaggi": "zindagi", "zinadgi": "zindagi", "life": "life",
    # jaan
    "jaan": "jaan", "jaaan": "jaan", "jaa": "jaa",
    # misc
    "mann": "man", "dil": "dil",
    "wajah": "wajah", "vajah": "wajah", "vajeh": "wajah", "wajh": "wajah",
    "ichha": "ichha", "iccha": "ichha", "ichcha": "ichha", "ichaa": "ichha",
    "zeher": "zeher", "zahar": "zeher", "jahar": "zeher", "zehar": "zeher", "jehar": "zeher", "zahr": "zeher",
    "kha": "kha", "khaa": "kha", "khalunga": "khalunga",
    "phansi": "phansi", "fansi": "phansi", "fasi": "phansi", "phaansi": "phansi", "fanda": "phansi",
    "chhat": "chhat", "chat": "chat", "chhatt": "chhat",
    "kud": "kud", "kood": "kud", "kuud": "kud", "kudna": "kud", "kudne": "kud",
    "uthun": "uthun", "uthunga": "uthun", "uthungi": "uthun", "uthu": "uthun", "uthoon": "uthun",
    "uthungaa": "uthun", "uthoonga": "uthun", "uthoongi": "uthun",
    "farak": "farak", "fark": "farak", "pharak": "farak",
    "padega": "padega", "padegaa": "padega", "padhega": "padega", "padegi": "padegi",
    "bojh": "bojh", "bhoj": "bojh", "bhojh": "bojh", "bhooj": "bojh",
    "thak": "thak", "thakk": "thak", "thaka": "thak", "thaki": "thak", "thake": "thak", "thakgaya": "thak",
    "gaya": "gaya", "gayi": "gayi", "gai": "gayi", "gyi": "gayi", "gya": "gaya", "gyaa": "gaya",
    "hu": "hoon", "hun": "hoon", "hoon": "hoon", "hu.": "hoon", "hoo": "hoon", "hu,": "hoon", "huun": "hoon",
    "hai": "hai", "hain": "hain", "h": "h",
    "mujhe": "mujhe", "mujhey": "mujhe", "mjhe": "mujhe", "mujhko": "mujhe", "muje": "mujhe", "mujhy": "mujhe",
    "mera": "mera", "meri": "meri", "mere": "mere",
    "mai": "main", "main": "main", "mein": "mein", "mei": "mein",
    "khud": "khud", "khudko": "khud ko", "khudh": "khud", "khood": "khud",
    "sab": "sab", "sabhi": "sab", "sabkuch": "sab kuch",
    "kabhi": "kabhi", "kbhi": "kabhi", "kabi": "kabhi",
    "dukhi": "dukhi", "dukh": "dukh", "udaas": "udaas", "udas": "udaas", "udaasi": "udaasi",
    "darr": "darr", "dar": "darr", "dara": "darr",
    "ghabrahat": "ghabrahat", "ghabrahat.": "ghabrahat", "ghabra": "ghabra", "ghabraahat": "ghabrahat",
    "gussa": "gussa", "gusse": "gussa", "gussaa": "gussa", "gusa": "gussa",
    "khush": "khush", "khushi": "khushi", "kush": "khush", "khus": "khush", "khusi": "khushi",
    "akela": "akela", "akeli": "akeli", "akelapan": "akelapan", "akele": "akela", "akelaa": "akela",
    "tension": "tension", "tenshan": "tension", "tensn": "tension",
    # SMS-style Hinglish
    "jna": "jaana", "jnaa": "jaana", "mrna": "marna", "mrne": "marna", "mrjana": "marna", "mr": "mr",
    "mn": "man", "krta": "karta", "krti": "karti", "krte": "karte", "krna": "karna", "krne": "karne",
    "kr": "kar", "krunga": "karunga", "krungi": "karungi", "krlunga": "karlunga", "krlungi": "karlungi",
    "khtm": "khatam", "tng": "tang", "gya": "gaya", "gyi": "gayi", "rha": "raha", "rhi": "rahi", "rhe": "rahe",
    "ji": "ji", "jee": "jee", "mjhe": "mujhe", "mjhse": "mujhse", "sbke": "sabke", "sb": "sab", "bhut": "bahut",
    "bhot": "bahut", "bohot": "bahut", "bahot": "bahut",
    "marr": "mar", "skta": "sakta", "skti": "sakti", "paunga": "paunga", "kaaran": "karan", "zinda": "zinda",
}

# Phrase level rewrites applied on the joined, canonical text.
_PHRASE_REWRITES = [
    (r"\bk\s*m\s*s\b", "kill myself"),
    (r"\bunalive\b", "kill"),
    (r"\bsewer\s*slide\b", "suicide"),
    (r"\bsu+i+c+i+d+e*\b", "suicide"),
    (r"\bsu+c+i+d+e+\b", "suicide"),
    (r"\bsuic+id+a?l\b", "suicidal"),
    (r"\bwanna\b", "want to"),
    (r"\b(wnt|wnna|wnat|wan)\b", "want"),
    (r"\bgonna\b", "going to"),
    (r"\bgotta\b", "got to"),
    (r"\bdont\b", "do not"),
    (r"\bdoesnt\b", "does not"),
    (r"\bcant\b", "can not"),
    (r"\bcannot\b", "can not"),
    (r"\bwont\b", "will not"),
    (r"\bim\b", "i am"),
    (r"\bive\b", "i have"),
    (r"\bisnt\b", "is not"),
    (r"\bshouldnt\b", "should not"),
    (r"\bwouldnt\b", "would not"),
    (r"\bcouldnt\b", "could not"),
    (r"\bu\b", "you"),
    (r"\bur\b", "your"),
    (r"\bpls\b", "please"),
    (r"\bplz\b", "please"),
    (r"\bidk\b", "i do not know"),
    (r"\bwana\b", "want to"),
    (r"\bkil\b", "kill"),
    (r"\blyf\b", "life"),
    (r"\bded\b", "dead"),
    (r"\bmyslf\b", "myself"),
    (r"\b(want|wanna|need|going|gotta|have|got|wish) 2\b", r"\1 to"),
    (r"\bdie+\b", "die"),
    (r"\bdy+i+n+g\b", "dying"),
    (r"\bdea+d\b", "dead"),
    (r"\bd+i+e+d\b", "died"),
]
_PHRASE_REWRITES = [(re.compile(p), r) for p, r in _PHRASE_REWRITES]

# Devanagari clean-up: drop nukta, fold chandrabindu to anusvara, drop zero width.
_NUKTA = "़"
_CHANDRABINDU = "ँ"
_ANUSVARA = "ं"


def _fold_devanagari(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    text = text.replace(_NUKTA, "").replace(_CHANDRABINDU, _ANUSVARA)
    return unicodedata.normalize("NFC", text)


_REPEAT_3 = re.compile(r"(.)\1{2,}")
_NON_WORD = re.compile(r"[^\wऀ-ॿ\s]+", re.UNICODE)
_MULTI_SPACE = re.compile(r"\s+")
_HAS_DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def has_devanagari(text: str) -> bool:
    return bool(text and _HAS_DEVANAGARI.search(text))


def _deleet_token(tok: str) -> str:
    """Convert leet tokens (su1c1de, d1e, k1ll) only when letters AND digits are mixed."""
    if any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok):
        return tok.translate(_LEET)
    return tok


def normalize(text: str, canon_hinglish: bool = True) -> str:
    """Return a canonical, lower-case, punctuation-free form of `text`."""
    if not text or not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).lower()
    t = _fold_devanagari(t)
    # keep apostrophes out, but join contractions: don't -> dont
    t = t.replace("’", "'").replace("`", "'")
    t = t.replace("can't", "can not").replace("won't", "will not").replace("ain't", "is not")
    t = re.sub(r"n't\b", " not", t)
    for suf, rep in (("'m", " am"), ("'ve", " have"), ("'ll", " will"), ("'re", " are"), ("'d", " would")):
        t = t.replace(suf, rep)
    t = re.sub(r"(\w)'(\w)", r"\1\2", t)
    # leet inside tokens (before stripping punctuation so "!" in "su!cide" is handled)
    t = " ".join(_deleet_token(tok.strip("!?.,;:-_*\"")) for tok in t.split())
    t = _NON_WORD.sub(" ", t)
    # collapse 3+ repeated letters to a single letter ("diiiie" -> "die", "heyyyy" -> "hey")
    t = _REPEAT_3.sub(r"\1", t)
    t = _MULTI_SPACE.sub(" ", t).strip()
    if canon_hinglish and not has_devanagari(t):
        t = " ".join(HINGLISH_CANON.get(tok, tok) for tok in t.split())
    for rx, repl in _PHRASE_REWRITES:
        t = rx.sub(repl, t)
    return _MULTI_SPACE.sub(" ", t).strip()


def tokens(text: str, canon_hinglish: bool = True) -> list:
    return normalize(text, canon_hinglish=canon_hinglish).split()


# --------------------------------------------------------------------------
# Language detection (English / Hinglish / Hindi-Devanagari) – no dependencies
# --------------------------------------------------------------------------
HINGLISH_MARKERS = {
    "hai", "hain", "hoon", "ho", "nahi", "nahin", "kya", "kyun", "kyu", "main", "mujhe", "mera", "meri", "mere",
    "aap", "tum", "tumhe", "ko", "ka", "ki", "ke", "se", "par", "pe", "bhi", "toh", "to", "aur", "lekin", "magar",
    "bahut", "bohot", "bhot", "thoda", "thodi", "kuch", "sab", "koi", "kaise", "kaisa", "kaisi", "raha", "rahi",
    "rahe", "gaya", "gayi", "gaye", "karna", "karne", "kar", "karo", "karu", "karun", "kiya", "hua", "hui", "hue",
    "yaar", "yar", "bhai", "dost", "ghar", "padhai", "neend", "darr", "dar", "tension", "pareshan", "dukhi",
    "akela", "akeli", "gussa", "khush", "mann", "man", "lagta", "lag", "lagta", "lagti", "chahta", "chahti",
    "chahiye", "batao", "dikhao", "bata", "samajh", "pata", "abhi", "kal", "aaj", "raat", "din", "mat", "bas",
    "wala", "wali", "wale", "isliye", "kyunki", "jab", "tab", "phir", "fir", "agar", "ab", "sirf", "zyada",
    "kam", "bahot", "theek", "thik", "accha", "achha", "acha", "bura", "sahi", "galat", "mummy", "papa",
    "naukri", "placement", "exam", "marks", "result", "aaya", "aayi", "diya", "di", "liya", "li", "sakta", "sakti",
    "sakte", "paa", "pa", "rha", "rhi", "rhe", "krna", "krne", "hoga", "hogi", "honge", "tha", "thi", "the",
    "jaana", "jaata", "jaati", "aata", "aati", "ata", "ati", "dena", "lena", "kisi", "kuchh", "wo", "woh", "ye",
    "yeh", "is", "us", "isse", "usse", "uska", "uski", "unka", "mein", "me", "mai", "hum", "humein", "hamara",
    "apna", "apni", "apne", "khud", "dil", "zindagi", "jeena", "marna", "ghabrahat", "chinta", "ruk", "ruko",
}
# tokens that are also very common English words – never count on their own
_AMBIGUOUS_MARKERS = {"is", "to", "me", "do", "so", "the", "man", "kar", "pa", "di", "li", "ho", "us", "ab",
                      "din", "tab", "bas", "ye", "ke", "ki", "ka", "se", "ko", "par", "pe", "phir", "fir",
                      "kam", "bad", "tha", "the", "a", "hum", "dil", "life", "exam", "result", "marks",
                      "placement", "tension", "main", "mat", "kal", "aaj", "raat"}


def detect_language(text: str) -> str:
    """
    Returns 'hindi' (Devanagari script), 'hinglish' (Roman-script Hindi, alone or code-mixed)
    or 'english'.  Deterministic and dependency free.
    """
    if not text:
        return "english"
    if has_devanagari(text):
        return "hindi"
    toks = normalize(text, canon_hinglish=False).split()
    if not toks:
        return "english"
    strong = [t for t in toks if t in HINGLISH_MARKERS and t not in _AMBIGUOUS_MARKERS]
    weak = [t for t in toks if t in HINGLISH_MARKERS]
    if len(strong) >= 2 or (len(strong) >= 1 and len(weak) >= 3) or (len(strong) >= 1 and len(toks) <= 4):
        return "hinglish"
    return "english"
