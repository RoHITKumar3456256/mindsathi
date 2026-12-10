"""Single safety gate for all MindSaathi input routes (typed, voice, intake)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import os

from modules.crisis_handler import (
    CRISIS_HELPLINES,
    CRISIS_RESPONSE_TEXT,
    CRISIS_RESPONSE_TEXT_HINGLISH,
    CRISIS_SUPPORTIVE_TEXT,
    CRISIS_SUPPORTIVE_TEXT_HINGLISH,
    CrisisResult,
    check_crisis,
)
from modules.text_normalizer import detect_language

_LOG_DIR = Path(__file__).resolve().parent.parent / "data" / "export"
_CRISIS_LOG_PATH = _LOG_DIR / "crisis_events.csv"


@dataclass
class GateResult:
    flagged: bool
    rule_id: str | None
    kind: str | None
    response: str | None
    helplines: dict[str, str]
    route: str


def _log_crisis_event(route: str, rule_id: str | None) -> None:
    """Log crisis flag with route, timestamp, and rule_id. Never stores message text."""
    try:
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = _CRISIS_LOG_PATH
    except OSError:
        tmp_dir = Path("/tmp/mindsathi_export")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        log_path = tmp_dir / "crisis_events.csv"
    file_exists = log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["time", "route", "rule_id"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            route,
            rule_id or "UNKNOWN",
        ])


from functools import lru_cache


@lru_cache(maxsize=256)
def _semantic_check_cached(text: str):
    """Cached so the API's gate() call and route_and_respond()'s gate() call cost one LLM request."""
    return _semantic_check_uncached(text)


def _semantic_check(text: str):
    if os.getenv("SEMANTIC_SAFETY", "on").lower() == "off":
        return None
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GROQ_API_KEY")):
        return None
    return _semantic_check_cached(text)


def _semantic_check_uncached(text: str):
    """Optional LLM safety layer (modules/semantic_safety.py). It can only ESCALATE a message the
    keyword gate cleared; it never clears one. Off when SEMANTIC_SAFETY=off or no API key is set."""
    if os.getenv("SEMANTIC_SAFETY", "on").lower() == "off":
        return None
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GROQ_API_KEY")):
        return None
    try:
        from concurrent.futures import ThreadPoolExecutor
        from modules.semantic_safety import classify_risk
        budget = float(os.getenv("SEMANTIC_SAFETY_TIMEOUT", "3.0"))
        pool = ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(classify_risk, text)
        try:
            return fut.result(timeout=budget)  # fail open: keyword gate result stands
        finally:
            pool.shutdown(wait=False)
    except Exception:
        return None


def gate(text: str, route: str = "typed") -> GateResult:
    """Run crisis check on any input route before any model or router call."""
    res: CrisisResult = check_crisis(text)
    if not res.flag:
        risk = _semantic_check(text)
        if risk in ("high", "elevated"):
            hinglish = detect_language(text) in ("hinglish", "hindi")
            if risk == "high":
                response = CRISIS_RESPONSE_TEXT_HINGLISH if hinglish else CRISIS_RESPONSE_TEXT
            else:
                response = CRISIS_SUPPORTIVE_TEXT_HINGLISH if hinglish else CRISIS_SUPPORTIVE_TEXT
            res = CrisisResult(flag=True, rule_id=f"SEM-{risk.upper()}", kind="semantic", response=response,
                               helplines=CRISIS_HELPLINES, severity=risk)
    if res.flag:
        _log_crisis_event(route=route, rule_id=res.rule_id)
        return GateResult(
            flagged=True,
            rule_id=res.rule_id,
            kind=res.kind,
            response=res.response,
            helplines=res.helplines or CRISIS_HELPLINES,
            route=route,
        )
    return GateResult(
        flagged=False,
        rule_id=None,
        kind=None,
        response=None,
        helplines=CRISIS_HELPLINES,
        route=route,
    )
