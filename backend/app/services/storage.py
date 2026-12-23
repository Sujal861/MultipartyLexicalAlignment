"""SQLite persistence layer for Learning Room sessions.

Zero external dependencies (uses Python stdlib sqlite3). Stores the complete
serialized session state per session_id so rooms, transcripts, confirmations,
rejections, strategies, participants, and metrics survive server restarts.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path

from backend.app.models.domain import (
    ChatMessage,
    ConceptEvent,
    ConceptRecord,
    ConceptStatus,
    Participant,
    PendingSuggestion,
    SuggestionStatus,
    utc_now_iso,
)
from backend.app.services.session_manager import LearningSession

DEFAULT_DB_PATH = Path(
    os.getenv(
        "ALIGNMENT_DB_PATH",
        str(Path(__file__).resolve().parent.parent.parent / "data" / "sessions.db"),
    )
)


def _serialize_session(session: LearningSession) -> dict:
    return {
        "session_id": session.session_id,
        "auto_suggest": session.auto_suggest,
        "robot_replies": session.robot_replies,
        "robot_strategy": session.robot_strategy,
        "semantic_threshold": session.semantic_threshold,
        "participants": [
            {
                "participant_id": p.participant_id,
                "name": p.name,
                "role": p.role,
            }
            for p in session.participants.values()
        ],
        "messages": [
            {
                "message_id": m.message_id,
                "speaker_id": m.speaker_id,
                "speaker_name": m.speaker_name,
                "role": m.role,
                "addressee_id": m.addressee_id,
                "text": m.text,
                "timestamp": m.timestamp,
                "extracted_concepts": list(m.extracted_concepts),
                "events": list(m.events),
                "provider": m.provider,
            }
            for m in session.messages
        ],
        "concepts": {
            cid: {
                "concept_id": c.concept_id,
                "standard_term": c.standard_term,
                "status": c.status.value,
                "source": c.source,
                "human_introducer": c.human_introducer,
                "introducer_credited": c.introducer_credited,
                "adopters": list(c.adopters),
                "agreed_participants": list(c.agreed_participants),
                "robot_introduced_first": c.robot_introduced_first,
                "rejected_in_session": c.rejected_in_session,
                "matched_expressions": list(c.matched_expressions),
                "descriptions": list(c.descriptions),
                "semantic_candidates": list(c.semantic_candidates),
                "confirmed_links": list(c.confirmed_links),
                "events": [
                    {
                        "event_type": ev.event_type,
                        "participant_id": ev.participant_id,
                        "participant_role": ev.participant_role,
                        "matched_phrase": ev.matched_phrase,
                        "speech_act": ev.speech_act,
                        "message_text": ev.message_text,
                        "timestamp": ev.timestamp,
                        "detail": ev.detail,
                    }
                    for ev in c.events
                ],
            }
            for cid, c in session.concepts.items()
        },
        "pending_suggestion": (
            _serialize_suggestion(session.pending_suggestion)
            if session.pending_suggestion is not None
            else None
        ),
        "suggestion_history": [_serialize_suggestion(s) for s in session.suggestion_history],
        "semantic_matches_log": list(session.semantic_matches_log),
    }


def _serialize_suggestion(s: PendingSuggestion) -> dict:
    return {
        "suggestion_id": s.suggestion_id,
        "concept_id": s.concept_id,
        "standard_term": s.standard_term,
        "proposed_expression": s.proposed_expression,
        "message": s.message,
        "created_by": s.created_by,
        "status": s.status.value,
        "agreed_participants": list(s.agreed_participants),
        "rejected_by": s.rejected_by,
        "created_at": s.created_at,
        "resolved_at": s.resolved_at,
        "suggestion_kind": s.suggestion_kind,
        "related_concept_id": s.related_concept_id,
        "related_expression": s.related_expression,
        "similarity_score": s.similarity_score,
        "evidence": s.evidence,
    }


def _deserialize_suggestion(d: dict) -> PendingSuggestion:
    return PendingSuggestion(
        suggestion_id=d["suggestion_id"],
        concept_id=d["concept_id"],
        standard_term=d["standard_term"],
        proposed_expression=d["proposed_expression"],
        message=d["message"],
        created_by=d.get("created_by", "robot"),
        status=SuggestionStatus(d["status"]),
        agreed_participants=list(d.get("agreed_participants", [])),
        rejected_by=d.get("rejected_by"),
        created_at=d.get("created_at", utc_now_iso()),
        resolved_at=d.get("resolved_at"),
        suggestion_kind=d.get("suggestion_kind", "confirmation"),
        related_concept_id=d.get("related_concept_id"),
        related_expression=d.get("related_expression"),
        similarity_score=d.get("similarity_score"),
        evidence=d.get("evidence"),
    )


def _deserialize_session(data: dict) -> LearningSession:
    session = LearningSession(
        session_id=data["session_id"],
        human_participants=[],
        auto_suggest=bool(data.get("auto_suggest", True)),
        semantic_threshold=float(data.get("semantic_threshold", 0.42)),
        robot_replies=bool(data.get("robot_replies", True)),
        robot_strategy=str(data.get("robot_strategy", "balanced")),
    )
    session.participants = {
        p["participant_id"]: Participant(
            participant_id=p["participant_id"],
            name=p["name"],
            role=p["role"],
        )
        for p in data.get("participants", [])
    }
    session.messages = [
        ChatMessage(
            message_id=m["message_id"],
            speaker_id=m["speaker_id"],
            speaker_name=m["speaker_name"],
            role=m["role"],
            text=m["text"],
            timestamp=m.get("timestamp", utc_now_iso()),
            addressee_id=m.get("addressee_id", "all"),
            extracted_concepts=list(m.get("extracted_concepts", [])),
            events=list(m.get("events", [])),
            provider=m.get("provider"),
        )
        for m in data.get("messages", [])
    ]
    session.concepts = {}
    for cid, cd in data.get("concepts", {}).items():
        session.concepts[cid] = ConceptRecord(
            concept_id=cd["concept_id"],
            standard_term=cd["standard_term"],
            status=ConceptStatus(cd["status"]),
            source=cd.get("source", "glossary"),
            human_introducer=cd.get("human_introducer"),
            introducer_credited=bool(cd.get("introducer_credited", False)),
            adopters=list(cd.get("adopters", [])),
            agreed_participants=list(cd.get("agreed_participants", [])),
            robot_introduced_first=bool(cd.get("robot_introduced_first", False)),
            rejected_in_session=bool(cd.get("rejected_in_session", False)),
            matched_expressions=list(cd.get("matched_expressions", [])),
            descriptions=list(cd.get("descriptions", [])),
            semantic_candidates=list(cd.get("semantic_candidates", [])),
            confirmed_links=list(cd.get("confirmed_links", [])),
            events=[
                ConceptEvent(
                    event_type=ev["event_type"],
                    participant_id=ev["participant_id"],
                    participant_role=ev["participant_role"],
                    matched_phrase=ev["matched_phrase"],
                    speech_act=ev["speech_act"],
                    message_text=ev.get("message_text", ""),
                    timestamp=ev.get("timestamp", utc_now_iso()),
                    detail=ev.get("detail", ""),
                )
                for ev in cd.get("events", [])
            ],
        )

    history = [_deserialize_suggestion(s) for s in data.get("suggestion_history", [])]
    session.suggestion_history = history
    pend_raw = data.get("pending_suggestion")
    if pend_raw is not None:
        pend_id = pend_raw["suggestion_id"]
        # Re-link pending_suggestion object to the same instance in suggestion_history if present.
        matched = next((s for s in history if s.suggestion_id == pend_id), None)
        session.pending_suggestion = matched if matched is not None else _deserialize_suggestion(pend_raw)
    else:
        session.pending_suggestion = None
    session.semantic_matches_log = list(data.get("semantic_matches_log", []))
    return session


class SessionStore:
    """Thread-safe SQLite store for LearningSession objects."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10.0)

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save(self, session: LearningSession) -> None:
        payload = json.dumps(_serialize_session(session), ensure_ascii=False)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, state_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (session.session_id, payload, now),
            )
            conn.commit()

    def load(self, session_id: str) -> LearningSession | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if not row:
            return None
        return _deserialize_session(json.loads(row[0]))

    def list_ids(self) -> list[str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id FROM sessions ORDER BY updated_at DESC"
            ).fetchall()
        return [r[0] for r in rows]

    def delete(self, session_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,),
            )
            conn.commit()
            return cur.rowcount > 0
