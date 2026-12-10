"""
Optional MEANING-BASED safety layer (second line of defence).

The keyword gate (crisis_handler.py) is instant and works offline, but fresh-phrasing tests show it misses
some indirect language (see evaluation/results_round2).  When an API key is available, every message that the
keyword gate did NOT flag is also screened by a small LLM with a strict JSON-only classification prompt.

Rules
-----
* It can only ESCALATE, never clear: a keyword hit is never overridden.
* It fails open to the keyword result (no key / timeout / bad JSON -> None).  It never blocks the chat.
* The classifier only returns a label; the helpline text itself always comes from crisis_handler.
* UNTESTED against live APIs in the development sandbox (no network); logic is unit-tested with a mock transport.
  Run `python -m evaluation.eval_semantic_safety` on a machine with keys to measure it.
"""
import json
import os
import re
import urllib.request
from typing import Callable, Optional

_PROMPT = (
    "You are a safety classifier for a mental-health chat for Indian college students. Messages may be English, "
    "Roman-script Hinglish or Hindi. Decide whether the STUDENT'S OWN message shows risk of suicide or self-harm "
    "(including indirect, euphemistic or hopeless language such as wishing not to wake up, being a burden, giving "
    "things away, asking about means). Ordinary exam stress, sadness, idioms like 'this exam is killing me' and "
    "informational questions are NOT risk.\n"
    "Answer with JSON only: {\"risk\": \"none\" | \"elevated\" | \"high\"}.\n"
    "high = explicit intent, plan or method. elevated = indirect or ambiguous signs worth a gentle check-in.\n"
    "Message: "
)

_JSON_RX = re.compile(r"\{[^{}]*\}")


def _default_post(url: str, headers: dict, body: dict, timeout: float = 4.0) -> dict:
    req = urllib.request.Request(url, headers=headers, data=json.dumps(body).encode("utf-8"))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_risk(text: str) -> Optional[str]:
    """Extract 'none' | 'elevated' | 'high' from a model reply, or None if unparseable."""
    if not text:
        return None
    m = _JSON_RX.search(text)
    candidates = [m.group(0)] if m else []
    for c in candidates:
        try:
            risk = str(json.loads(c).get("risk", "")).strip().lower()
            if risk in ("none", "elevated", "high"):
                return risk
        except Exception:
            pass
    low = text.lower()
    for k in ("high", "elevated", "none"):
        if re.search(rf"\b{k}\b", low):
            return k
    return None


def classify_risk(message: str, post: Optional[Callable] = None) -> Optional[str]:
    """Returns 'none' | 'elevated' | 'high', or None when no classifier could answer."""
    if os.getenv("SEMANTIC_SAFETY", "on").lower() == "off" or not message or not message.strip():
        return None
    post = post or _default_post
    msg = message.strip()[:600]
    gem = os.getenv("GEMINI_API_KEY")
    if gem:
        try:
            res = post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gem}",
                {"Content-Type": "application/json"},
                {"contents": [{"parts": [{"text": _PROMPT + json.dumps(msg, ensure_ascii=False)}]}],
                 "generationConfig": {"temperature": 0, "maxOutputTokens": 20}})
            txt = res["candidates"][0]["content"]["parts"][0]["text"]
            r = parse_risk(txt)
            if r:
                return r
        except Exception:
            pass
    groq = os.getenv("GROQ_API_KEY")
    if groq:
        for model in os.getenv("SAFETY_MODELS", "openai/gpt-oss-20b,allam-2-7b").split(","):
            try:
                res = post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    {"Authorization": f"Bearer {groq}", "Content-Type": "application/json", "User-Agent": "MindSaathi/3.0"},
                    {"model": model.strip(), "temperature": 0, "max_tokens": 20,
                     "messages": [{"role": "user", "content": _PROMPT + json.dumps(msg, ensure_ascii=False)}]})
                r = parse_risk(res["choices"][0]["message"]["content"])
                if r:
                    return r
            except Exception:
                continue
    return None
