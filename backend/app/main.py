"""FastAPI backend exposing persistent Learning Rooms, WebSocket live sync,
multi-party lexical alignment metrics, participant/strategy management, and exports.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import socket
from collections import defaultdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.app.nlp.fraction_glossary import get_all_glossary_entries
from backend.app.nlp.semantic_engine import compute_semantic_similarity, get_ai_provider_status
from backend.app.services.session_manager import (
    LearningSession,
    SuggestionAlreadyPendingError,
)
from backend.app.services.storage import SessionStore

app = FastAPI(
    title="Multi-party Lexical Alignment in Collaborative Learning with a Teachable Robot",
    version="3.0.0",
)

_allowed_origins = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()
]
if _allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )


@app.middleware("http")
async def disable_static_cache(request, call_next):
    """Prevent stale browser-cached JS/CSS from mismatching index.html."""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response

_STORE = SessionStore()
_SESSIONS: dict[str, LearningSession] = {}
_FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"
_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,48}$")


class RoomConnectionManager:
    """Lightweight WebSocket room broadcaster for real-time multi-device collaboration."""

    def __init__(self) -> None:
        self._rooms: dict[str, list[WebSocket]] = defaultdict(list)

    async def connect(self, session_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self._rooms[session_id].append(ws)

    def disconnect(self, session_id: str, ws: WebSocket) -> None:
        conns = self._rooms.get(session_id, [])
        if ws in conns:
            conns.remove(ws)
        if not conns and session_id in self._rooms:
            del self._rooms[session_id]

    async def broadcast_state(self, session_id: str, state: dict) -> None:
        conns = list(self._rooms.get(session_id, []))
        dead: list[WebSocket] = []
        payload = json.dumps({"type": "state", "state": state})
        for ws in conns:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(session_id, ws)


_WS_MANAGER = RoomConnectionManager()


def _validate_session_id(session_id: str) -> str:
    cleaned = session_id.strip()
    if not _SESSION_ID_RE.fullmatch(cleaned):
        raise HTTPException(
            status_code=400,
            detail="session_id may only contain letters, numbers, '-' or '_' (max 48 chars).",
        )
    return cleaned


def _load_or_create_session(session_id: str, create_if_default: bool = True) -> LearningSession:
    if session_id in _SESSIONS:
        return _SESSIONS[session_id]
    loaded = _STORE.load(session_id)
    if loaded is not None:
        _SESSIONS[session_id] = loaded
        return loaded
    if session_id == "default" and create_if_default:
        session = LearningSession(
            session_id="default",
            human_participants=[
                ("student_a", "Student A"),
                ("student_b", "Student B"),
            ],
            auto_suggest=True,
        )
        _SESSIONS["default"] = session
        _STORE.save(session)
        return session
    raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")


def _persist_session(session: LearningSession) -> None:
    _SESSIONS[session.session_id] = session
    _STORE.save(session)


class ParticipantInput(BaseModel):
    participant_id: str = Field(..., min_length=1, max_length=40)
    name: str = Field(..., min_length=1, max_length=60)


class RenameParticipantRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)


class StrategyRequest(BaseModel):
    robot_strategy: Literal["conservative", "balanced", "mirroring"]


class CreateSessionRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=48)
    participants: list[ParticipantInput] = Field(
        default_factory=lambda: [
            ParticipantInput(participant_id="student_a", name="Student A"),
            ParticipantInput(participant_id="student_b", name="Student B"),
        ]
    )
    auto_suggest: bool = True
    robot_strategy: Literal["conservative", "balanced", "mirroring"] = "balanced"


class PostMessageRequest(BaseModel):
    speaker_id: str = Field(..., min_length=1, max_length=40)
    speaker_name: str | None = Field(default=None, max_length=60)
    role: Literal["human", "robot"] = "human"
    addressee_id: str = Field(default="all", max_length=40)
    text: str = Field(..., min_length=1, max_length=2000)


class CreateSuggestionRequest(BaseModel):
    concept_id: str = Field(..., min_length=1, max_length=80)
    standard_term: str | None = Field(default=None, max_length=100)
    proposed_expression: str | None = Field(default=None, max_length=120)
    message: str | None = Field(default=None, max_length=500)


class SemanticCompareRequest(BaseModel):
    label_a: str = Field(..., min_length=1, max_length=120)
    context_a: str = Field(default="", max_length=1000)
    label_b: str = Field(..., min_length=1, max_length=120)
    context_b: str = Field(default="", max_length=1000)


def _detect_lan_ip() -> str:
    """Detect this machine's primary LAN IPv4 address without making external HTTP calls."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        hostname_ip = socket.gethostbyname(socket.gethostname())
        if hostname_ip and not hostname_ip.startswith("127."):
            return hostname_ip
    except OSError:
        pass
    return "127.0.0.1"


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "ai_engine": get_ai_provider_status(),
        "persistence": "sqlite",
        "db_path": str(_STORE.db_path),
    }


@app.get("/api/network-info")
def network_info() -> dict:
    """Return shareable LAN host/IP info so the Share button builds a working link."""
    lan_ip = _detect_lan_ip()
    port = int(os.getenv("PORT", "8085"))
    return {
        "lan_ip": lan_ip,
        "port": port,
        "is_lan_available": lan_ip != "127.0.0.1",
        "lan_base_url": f"http://{lan_ip}:{port}",
        "local_base_url": f"http://127.0.0.1:{port}",
    }


@app.get("/api/glossary")
def get_glossary() -> dict:
    """Read-only optional fraction glossary reference sourced directly from fraction_glossary.py."""
    entries = get_all_glossary_entries()
    return {
        "source": "backend/app/nlp/fraction_glossary.py",
        "read_only": True,
        "count": len(entries),
        "entries": [
            {
                "concept_id": entry.concept_id,
                "standard_term": entry.standard_term,
                "alternative_expressions": list(entry.alternative_expressions),
                "definition": entry.definition,
                "example_sentence": entry.example_sentence,
            }
            for entry in entries
        ],
    }


@app.post("/api/semantic-compare")
def semantic_compare(payload: SemanticCompareRequest) -> dict:
    score, match_type, evidence = compute_semantic_similarity(
        payload.label_a,
        payload.context_a,
        payload.label_b,
        payload.context_b,
    )
    return {
        "label_a": payload.label_a,
        "label_b": payload.label_b,
        "similarity_score": round(score, 3),
        "match_type": match_type,
        "evidence": evidence,
        "provider": get_ai_provider_status()["provider"],
        "is_confirmed_agreement": False,
    }


@app.post("/api/sessions")
def create_session(payload: CreateSessionRequest) -> dict:
    sid = _validate_session_id(payload.session_id) if payload.session_id else None
    session = LearningSession(
        session_id=sid,
        human_participants=[(p.participant_id, p.name) for p in payload.participants],
        auto_suggest=payload.auto_suggest,
        robot_strategy=payload.robot_strategy,
    )
    _persist_session(session)
    return session.get_state_snapshot()


@app.get("/api/sessions")
def list_sessions() -> dict:
    _load_or_create_session("default")
    ids = list(dict.fromkeys([*_SESSIONS.keys(), *_STORE.list_ids()]))
    return {"sessions": ids}


@app.get("/api/sessions/{session_id}")
def get_session(
    session_id: str,
    exclude_stopwords: bool = Query(default=False),
) -> dict:
    sid = _validate_session_id(session_id)
    return _load_or_create_session(sid).get_state_snapshot(exclude_stopwords=exclude_stopwords)


@app.post("/api/sessions/{session_id}/messages")
async def post_message(
    session_id: str,
    payload: PostMessageRequest,
    exclude_stopwords: bool = Query(default=False),
) -> dict:
    sid = _validate_session_id(session_id)
    session = _load_or_create_session(sid)

    result = session.process_message(
        speaker_id=payload.speaker_id,
        speaker_name=payload.speaker_name,
        role=payload.role,
        addressee_id=payload.addressee_id,
        text=payload.text,
    )
    _persist_session(session)
    state = session.get_state_snapshot(exclude_stopwords=exclude_stopwords)
    await _WS_MANAGER.broadcast_state(sid, state)

    return {
        "extracted_matches": result.extracted_matches,
        "clarifications": result.clarifications,
        "semantic_candidates": result.semantic_candidates,
        "suggestion_created": (
            result.suggestion_created.to_dict() if result.suggestion_created else None
        ),
        "suggestion_resolution": result.suggestion_resolution,
        "state": state,
    }


@app.post("/api/sessions/{session_id}/participants")
async def add_participant(session_id: str, payload: ParticipantInput) -> dict:
    sid = _validate_session_id(session_id)
    session = _load_or_create_session(sid)
    pid = re.sub(r"[^a-zA-Z0-9_-]", "_", payload.participant_id.strip().lower())
    if not pid:
        raise HTTPException(status_code=400, detail="Invalid participant_id.")
    session.add_participant(pid, payload.name.strip(), role="human")
    _persist_session(session)
    state = session.get_state_snapshot()
    await _WS_MANAGER.broadcast_state(sid, state)
    return state


@app.patch("/api/sessions/{session_id}/participants/{participant_id}")
async def rename_participant(
    session_id: str,
    participant_id: str,
    payload: RenameParticipantRequest,
) -> dict:
    sid = _validate_session_id(session_id)
    session = _load_or_create_session(sid)
    try:
        session.rename_participant(participant_id, payload.name)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _persist_session(session)
    state = session.get_state_snapshot()
    await _WS_MANAGER.broadcast_state(sid, state)
    return state


@app.patch("/api/sessions/{session_id}/strategy")
async def update_strategy(session_id: str, payload: StrategyRequest) -> dict:
    sid = _validate_session_id(session_id)
    session = _load_or_create_session(sid)
    session.set_robot_strategy(payload.robot_strategy)
    _persist_session(session)
    state = session.get_state_snapshot()
    await _WS_MANAGER.broadcast_state(sid, state)
    return state


@app.post("/api/sessions/{session_id}/suggestions")
async def create_suggestion(session_id: str, payload: CreateSuggestionRequest) -> dict:
    sid = _validate_session_id(session_id)
    session = _load_or_create_session(sid)

    try:
        suggestion = session.create_suggestion(
            concept_id=payload.concept_id,
            standard_term=payload.standard_term,
            proposed_expression=payload.proposed_expression,
            message=payload.message,
        )
    except SuggestionAlreadyPendingError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _persist_session(session)
    state = session.get_state_snapshot()
    await _WS_MANAGER.broadcast_state(sid, state)
    return {"suggestion": suggestion.to_dict(), "state": state}


@app.get("/api/sessions/{session_id}/alignment")
def get_alignment(session_id: str) -> dict:
    sid = _validate_session_id(session_id)
    return _load_or_create_session(sid).get_alignment_report().to_dict()


@app.get("/api/sessions/{session_id}/multiparty-la")
def get_multiparty_la(
    session_id: str,
    exclude_stopwords: bool = Query(default=False),
) -> dict:
    sid = _validate_session_id(session_id)
    return _load_or_create_session(sid).get_multiparty_la_report(
        exclude_stopwords=exclude_stopwords
    )


@app.get("/api/sessions/{session_id}/export")
def export_session(
    session_id: str,
    format: Literal["json", "csv"] = Query(default="json"),
    exclude_stopwords: bool = Query(default=False),
):
    sid = _validate_session_id(session_id)
    session = _load_or_create_session(sid)
    if format == "csv":
        buf = io.StringIO()
        fieldnames = [
            "turn",
            "message_id",
            "timestamp",
            "speaker_id",
            "speaker_name",
            "role",
            "addressee_id",
            "text",
            "extracted_concepts",
            "events",
            "provider",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(session.export_transcript_rows())
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="session_{sid}.csv"'},
        )

    snapshot = session.get_state_snapshot(exclude_stopwords=exclude_stopwords)
    return Response(
        content=json.dumps(snapshot, indent=2, ensure_ascii=False),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="session_{sid}.json"'},
    )


@app.websocket("/ws/sessions/{session_id}")
async def session_websocket(websocket: WebSocket, session_id: str) -> None:
    if not _SESSION_ID_RE.fullmatch(session_id):
        await websocket.close(code=1008)
        return
    try:
        session = _load_or_create_session(session_id)
    except HTTPException:
        await websocket.close(code=1008)
        return

    await _WS_MANAGER.connect(session_id, websocket)
    try:
        await websocket.send_text(
            json.dumps({"type": "state", "state": session.get_state_snapshot()})
        )
        while True:
            # Keep-alive listener; clients post mutations via REST API which broadcasts to all peers.
            await websocket.receive_text()
    except WebSocketDisconnect:
        _WS_MANAGER.disconnect(session_id, websocket)
    except Exception:
        _WS_MANAGER.disconnect(session_id, websocket)


@app.get("/")
def serve_index():
    index_path = _FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index not found.")
    return FileResponse(index_path)


if _FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=_FRONTEND_DIR), name="static")
