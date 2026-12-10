"""Single safety gate for all MindSaathi input routes (typed, voice, intake)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from modules.crisis_handler import CRISIS_HELPLINES, CrisisResult, check_crisis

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


def gate(text: str, route: str = "typed") -> GateResult:
    """Run crisis check on any input route before any model or router call."""
    res: CrisisResult = check_crisis(text)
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
