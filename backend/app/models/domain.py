"""Domain models for the Learning Room, general concepts, suggestions, and alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Literal


ParticipantRole = Literal["human", "robot"]


class ConceptStatus(str, Enum):
    UNCONFIRMED = "unconfirmed"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"


class SuggestionStatus(str, Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Participant:
    participant_id: str
    name: str
    role: ParticipantRole


@dataclass
class ChatMessage:
    message_id: str
    speaker_id: str
    speaker_name: str
    role: ParticipantRole
    text: str
    timestamp: str = field(default_factory=utc_now_iso)
    addressee_id: str = "all"
    extracted_concepts: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    provider: str | None = None


@dataclass
class ConceptEvent:
    event_type: str  # robot_mention | introduced | adopted | agreed | rejected | question | negation | uncertainty | duplicate_ignored | semantic_candidate
    participant_id: str
    participant_role: ParticipantRole
    matched_phrase: str
    speech_act: str
    message_text: str
    timestamp: str = field(default_factory=utc_now_iso)
    detail: str = ""


@dataclass
class PendingSuggestion:
    suggestion_id: str
    concept_id: str
    standard_term: str
    proposed_expression: str
    message: str
    created_by: str = "robot"
    status: SuggestionStatus = SuggestionStatus.PENDING
    agreed_participants: list[str] = field(default_factory=list)
    rejected_by: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    resolved_at: str | None = None
    suggestion_kind: Literal["confirmation", "semantic_link"] = "confirmation"
    related_concept_id: str | None = None
    related_expression: str | None = None
    similarity_score: float | None = None
    evidence: str | None = None

    def to_dict(self) -> dict:
        return {
            "suggestion_id": self.suggestion_id,
            "concept_id": self.concept_id,
            "standard_term": self.standard_term,
            "proposed_expression": self.proposed_expression,
            "message": self.message,
            "created_by": self.created_by,
            "status": self.status.value,
            "agreed_participants": list(self.agreed_participants),
            "agreement_count": len(self.agreed_participants),
            "required_agreements": 2,
            "rejected_by": self.rejected_by,
            "created_at": self.created_at,
            "resolved_at": self.resolved_at,
            "suggestion_kind": self.suggestion_kind,
            "related_concept_id": self.related_concept_id,
            "related_expression": self.related_expression,
            "similarity_score": round(self.similarity_score, 3) if self.similarity_score is not None else None,
            "evidence": self.evidence,
        }


@dataclass
class ConceptRecord:
    concept_id: str
    standard_term: str
    status: ConceptStatus = ConceptStatus.UNCONFIRMED
    source: Literal["glossary", "dynamic"] = "glossary"
    human_introducer: str | None = None
    introducer_credited: bool = False
    adopters: list[str] = field(default_factory=list)
    agreed_participants: list[str] = field(default_factory=list)
    robot_introduced_first: bool = False
    rejected_in_session: bool = False
    matched_expressions: list[str] = field(default_factory=list)
    descriptions: list[str] = field(default_factory=list)
    semantic_candidates: list[dict] = field(default_factory=list)
    confirmed_links: list[str] = field(default_factory=list)
    events: list[ConceptEvent] = field(default_factory=list)

    def credited_participants(self) -> list[str]:
        """Return unique credited human participants per Rule 7.

        - The original human introducer counts ONLY after another human adopts.
        - Each distinct human participant who adopts the term counts once.
        """
        credited: list[str] = []
        if self.human_introducer and self.introducer_credited and len(self.adopters) > 0:
            credited.append(self.human_introducer)
        for adopter_id in self.adopters:
            if adopter_id not in credited:
                credited.append(adopter_id)
        return credited

    def is_alignment_eligible(self) -> bool:
        """Eligible iff confirmed, not rejected, and has an assigned human introducer."""
        return (
            self.status == ConceptStatus.CONFIRMED
            and not self.rejected_in_session
            and self.human_introducer is not None
        )

    def to_dict(self) -> dict:
        credited = self.credited_participants()
        return {
            "concept_id": self.concept_id,
            "standard_term": self.standard_term,
            "status": self.status.value,
            "source": self.source,
            "human_introducer": self.human_introducer,
            "introducer_credited": self.introducer_credited,
            "adopters": list(self.adopters),
            "agreed_participants": list(self.agreed_participants),
            "credited_participants": credited,
            "robot_introduced_first": self.robot_introduced_first,
            "rejected_in_session": self.rejected_in_session,
            "is_alignment_eligible": self.is_alignment_eligible(),
            "matched_expressions": list(self.matched_expressions),
            "descriptions": list(self.descriptions),
            "semantic_candidates": list(self.semantic_candidates),
            "confirmed_links": list(self.confirmed_links),
            "events": [
                {
                    "event_type": ev.event_type,
                    "participant_id": ev.participant_id,
                    "participant_role": ev.participant_role,
                    "matched_phrase": ev.matched_phrase,
                    "speech_act": ev.speech_act,
                    "detail": ev.detail,
                    "timestamp": ev.timestamp,
                }
                for ev in self.events
            ],
        }


@dataclass
class ProcessMessageResult:
    message: ChatMessage
    extracted_matches: list[dict]
    clarifications: list[str]
    semantic_candidates: list[dict] = field(default_factory=list)
    suggestion_created: PendingSuggestion | None = None
    suggestion_resolution: dict | None = None
    robot_messages: list[ChatMessage] = field(default_factory=list)
