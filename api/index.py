"""Vercel-ready FastAPI backend for MindSaathi v3 (v1.1 API with the v3 safety, emotion and routing engines)."""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.emotion_detector import detect as detect_emotion
from modules.language import detect as detect_lang
from modules.orchestrator import route_and_respond
from modules.pathway_generator import render_visual_pathway_svg, route_pathway
from modules.safety import gate
from modules.survey import score_pss4

app = FastAPI(title="MindSaathi API", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PUBLIC_DIR = ROOT / "public"
RESULTS_PATH = ROOT / "data" / "export" / "results.json"
TAM_CSV_PATH = ROOT / "data" / "export" / "tam_responses.csv"


class ChatRequest(BaseModel):
    message: str
    route: str = "typed"


class PSS4Request(BaseModel):
    items: list[int]
    mode: str = "state"


class TAMRequest(BaseModel):
    participant_id: str = "anon"
    scores: dict[str, int]


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(PUBLIC_DIR / "index.html")


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    gate_res = gate(req.message, route=req.route)
    if gate_res.flagged:
        return {
            "is_crisis": True,
            "rule_id": gate_res.rule_id,
            "kind": gate_res.kind,
            "helplines": gate_res.helplines,
            "response": gate_res.response,
            "emotion": "distress",
            "language": detect_lang(req.message),
            "pathway_svg": None,
        }

    lang = detect_lang(req.message)
    emo_label, emo_score, detector = detect_emotion(req.message)
    pathway = route_pathway(req.message)
    out = route_and_respond(req.message, emotion=emo_label, route=req.route)

    svg = None
    if pathway.key:
        try:
            svg = render_visual_pathway_svg(pathway.key)
        except Exception:
            svg = None

    return {
        "is_crisis": False,
        "response": out["response"],
        "emotion": emo_label,
        "emotion_score": emo_score,
        "detector": detector,
        "language": lang,
        "pathway_key": pathway.key,
        "pathway_ask": pathway.ask,
        "pathway_buttons": pathway.buttons,
        "pathway_svg": svg,
        "model_used": out.get("model_used", "MindSaathi Core"),
    }


@app.post("/api/pss4")
def pss4(req: PSS4Request) -> dict[str, Any]:
    try:
        return score_pss4(req.items, mode=req.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tam")
def tam(req: TAMRequest) -> dict[str, str]:
    try:
        TAM_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        tam_path = TAM_CSV_PATH
    except OSError:
        tmp_dir = Path("/tmp/mindsathi_export")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tam_path = tmp_dir / "tam_responses.csv"
    exists = tam_path.exists()
    with tam_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["time", "participant_id", "item_id", "value"])
        now = datetime.now(timezone.utc).isoformat()
        for item_id, val in req.scores.items():
            writer.writerow([now, req.participant_id, item_id, val])
    return {"status": "saved"}


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return {"status": "no_data"}
