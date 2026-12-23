"""Session state manager combining subject-independent general-purpose NLP,
semantic similarity detection, and all 10 mandatory vocabulary alignment rules.
"""

from __future__ import annotations

import uuid

from backend.app.models.domain import (
    ChatMessage,
    ConceptEvent,
    ConceptRecord,
    ConceptStatus,
    Participant,
    ParticipantRole,
    PendingSuggestion,
    ProcessMessageResult,
    SuggestionStatus,
    utc_now_iso,
)
from backend.app.nlp.fraction_glossary import get_glossary_entry
from backend.app.nlp.general_nlp import (
    extract_dynamic_concepts,
    occupied_tokens_from_glossary,
)
from backend.app.nlp.semantic_engine import (
    SemanticMatch,
    find_semantic_candidates,
    get_ai_provider_status,
)
from backend.app.nlp.speech_act import (
    analyze_term_in_context,
    parse_pending_suggestion_response,
)
from backend.app.nlp.teachable_robot import (
    generate_clarification,
    generate_conversational_reply,
    generate_semantic_suggestion_prompt,
    generate_teachable_followup,
)
from backend.app.nlp.vocabulary_extractor import ExtractedMatch, extract_vocabulary
from backend.app.services.alignment_service import AlignmentReport, calculate_alignment
from backend.app.services.multiparty_la import (
    UtteranceRecord,
    compute_multiparty_la,
)

CONFIRMATION_THRESHOLD = 2
ROBOT_ID = "robot"
ROBOT_NAME = "Learning Buddy"


class SuggestionAlreadyPendingError(RuntimeError):
    """Raised when attempting to create a suggestion while one is already pending."""


class LearningSession:
    """Authoritative backend state for a general-purpose Learning Room session."""

    def __init__(
        self,
        session_id: str | None = None,
        human_participants: list[tuple[str, str]] | None = None,
        auto_suggest: bool = False,
        semantic_threshold: float = 0.42,
        robot_replies: bool | None = None,
        robot_strategy: str = "balanced",
    ) -> None:
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.auto_suggest = auto_suggest
        # In the live app (auto_suggest=True), the teachable robot responds to EVERY human message.
        # Scripted unit tests (auto_suggest=False) stay deterministic unless robot_replies=True.
        self.robot_replies = auto_suggest if robot_replies is None else robot_replies
        self.robot_strategy = (
            robot_strategy if robot_strategy in ("conservative", "balanced", "mirroring") else "balanced"
        )
        self.semantic_threshold = semantic_threshold
        self.participants: dict[str, Participant] = {
            ROBOT_ID: Participant(participant_id=ROBOT_ID, name=ROBOT_NAME, role="robot")
        }
        if human_participants:
            for pid, name in human_participants:
                self.add_participant(pid, name, role="human")

        self.messages: list[ChatMessage] = []
        self.concepts: dict[str, ConceptRecord] = {}
        self.pending_suggestion: PendingSuggestion | None = None
        self.suggestion_history: list[PendingSuggestion] = []
        self.semantic_matches_log: list[dict] = []

    def add_participant(
        self,
        participant_id: str,
        name: str,
        role: ParticipantRole = "human",
    ) -> Participant:
        if participant_id in self.participants:
            existing = self.participants[participant_id]
            if name and existing.name != name:
                existing.name = name
            return existing
        participant = Participant(participant_id=participant_id, name=name, role=role)
        self.participants[participant_id] = participant
        return participant

    def rename_participant(self, participant_id: str, new_name: str) -> Participant:
        if participant_id not in self.participants:
            raise ValueError(f"Unknown participant_id: {participant_id!r}")
        cleaned = new_name.strip()
        if not cleaned:
            raise ValueError("Participant name cannot be empty.")
        self.participants[participant_id].name = cleaned
        return self.participants[participant_id]

    def set_robot_strategy(self, strategy: str) -> str:
        if strategy not in ("conservative", "balanced", "mirroring"):
            raise ValueError(
                f"Invalid robot_strategy {strategy!r}. Must be 'conservative', 'balanced', or 'mirroring'."
            )
        self.robot_strategy = strategy
        return self.robot_strategy

    def human_participant_ids(self) -> list[str]:
        return [pid for pid, p in self.participants.items() if p.role == "human"]

    def total_human_participants(self) -> int:
        return len(self.human_participant_ids())

    def _get_or_create_concept(
        self,
        concept_id: str,
        standard_term: str | None = None,
        source: str = "glossary",
    ) -> ConceptRecord:
        if concept_id not in self.concepts:
            entry = get_glossary_entry(concept_id)
            if entry is not None:
                self.concepts[concept_id] = ConceptRecord(
                    concept_id=entry.concept_id,
                    standard_term=entry.standard_term,
                    source="glossary",
                )
            elif standard_term is not None:
                self.concepts[concept_id] = ConceptRecord(
                    concept_id=concept_id,
                    standard_term=standard_term,
                    source="dynamic",
                )
            else:
                raise ValueError(f"Unknown concept_id: {concept_id!r}")
        return self.concepts[concept_id]

    def _known_dynamic_phrases(self) -> dict[str, tuple[str, str]]:
        """Return normalized phrase -> (concept_id, standard_term) for dynamic session concepts."""
        known: dict[str, tuple[str, str]] = {}
        for cid, concept in self.concepts.items():
            if concept.source == "dynamic":
                known[concept.standard_term.lower()] = (cid, concept.standard_term)
                for expr in concept.matched_expressions:
                    known[expr.lower()] = (cid, concept.standard_term)
        return known

    def _is_human(self, speaker_id: str, role: ParticipantRole) -> bool:
        return role == "human" and speaker_id != ROBOT_ID

    def _record_human_agreement(self, concept: ConceptRecord, human_id: str) -> bool:
        """Add a distinct human agreement to the concept. Returns True if newly added."""
        if human_id == ROBOT_ID:
            return False
        if human_id in concept.agreed_participants:
            return False
        concept.agreed_participants.append(human_id)
        return True

    def create_suggestion(
        self,
        concept_id: str,
        proposed_expression: str | None = None,
        message: str | None = None,
        created_by: str = ROBOT_ID,
        standard_term: str | None = None,
        suggestion_kind: str = "confirmation",
        semantic_match: SemanticMatch | None = None,
    ) -> PendingSuggestion:
        """Create a single pending vocabulary suggestion (confirmation or semantic link).

        Rule 1: Only ONE suggestion can be pending at any given time.
        Rule 2: Human introducer counts as 1 initial agreement. Robot never counts.
        """
        if self.pending_suggestion is not None:
            raise SuggestionAlreadyPendingError(
                f"Suggestion '{self.pending_suggestion.suggestion_id}' for "
                f"'{self.pending_suggestion.standard_term}' is already pending."
            )

        entry = get_glossary_entry(concept_id)
        if entry is not None:
            concept = self._get_or_create_concept(concept_id)
            term_label = entry.standard_term
        elif concept_id in self.concepts:
            concept = self.concepts[concept_id]
            term_label = standard_term or concept.standard_term
        elif standard_term:
            concept = self._get_or_create_concept(
                concept_id=concept_id,
                standard_term=standard_term,
                source="dynamic",
            )
            term_label = standard_term
        else:
            raise ValueError(
                f"Concept '{concept_id}' is not known yet. Provide standard_term to suggest a dynamic concept."
            )

        expr = proposed_expression or (
            concept.matched_expressions[0] if concept.matched_expressions else term_label
        )

        # Carry forward only distinct human participants who already agreed (never robot).
        initial_agreements = [
            pid for pid in concept.agreed_participants if pid != ROBOT_ID
        ]

        if semantic_match is not None:
            prompt_message = message or generate_semantic_suggestion_prompt(semantic_match)
            kind = "semantic_link"
            rel_cid = semantic_match.target_concept_id
            rel_expr = semantic_match.target_label
            sim_score = semantic_match.similarity_score
            evidence = semantic_match.evidence
        else:
            prompt_message = message or (
                f"Should our group confirm '{term_label}' "
                f"(from '{expr}') as shared vocabulary? Please reply 'Yes' or 'No'."
            )
            kind = suggestion_kind  # type: ignore[assignment]
            rel_cid = None
            rel_expr = None
            sim_score = None
            evidence = None

        suggestion = PendingSuggestion(
            suggestion_id=f"sug-{uuid.uuid4().hex[:8]}",
            concept_id=concept.concept_id,
            standard_term=term_label,
            proposed_expression=expr,
            message=prompt_message,
            created_by=created_by,
            status=SuggestionStatus.PENDING,
            agreed_participants=initial_agreements,
            suggestion_kind=kind,  # type: ignore[arg-type]
            related_concept_id=rel_cid,
            related_expression=rel_expr,
            similarity_score=sim_score,
            evidence=evidence,
        )
        self.pending_suggestion = suggestion
        self.suggestion_history.append(suggestion)

        tag = f"semantic_pending:{concept.concept_id}" if kind == "semantic_link" else f"suggestion_pending:{concept.concept_id}"
        self.messages.append(
            ChatMessage(
                message_id=f"msg-{uuid.uuid4().hex[:8]}",
                speaker_id=ROBOT_ID,
                speaker_name=ROBOT_NAME,
                role="robot",
                text=prompt_message,
                extracted_concepts=[],
                events=[tag],
                provider="local_fallback",
            )
        )
        return suggestion

    def _resolve_pending_response(
        self,
        speaker_id: str,
        role: ParticipantRole,
        response: str,
        raw_text: str,
    ) -> dict:
        """Apply a strict 'Yes' or 'No' response to the active pending suggestion."""
        suggestion = self.pending_suggestion
        assert suggestion is not None

        if not self._is_human(speaker_id, role):
            return {
                "resolved": False,
                "action": "ignored_robot",
                "suggestion": suggestion.to_dict(),
                "detail": "Robot responses cannot agree to, reject, or resolve a pending suggestion.",
            }

        concept = self._get_or_create_concept(
            suggestion.concept_id,
            standard_term=suggestion.standard_term,
            source="dynamic" if suggestion.concept_id not in self.concepts else self.concepts[suggestion.concept_id].source,
        )

        if response == "no":
            suggestion.status = SuggestionStatus.REJECTED
            suggestion.rejected_by = speaker_id
            suggestion.resolved_at = utc_now_iso()

            concept.status = ConceptStatus.REJECTED
            concept.rejected_in_session = True
            concept.events.append(
                ConceptEvent(
                    event_type="rejected",
                    participant_id=speaker_id,
                    participant_role=role,
                    matched_phrase=suggestion.proposed_expression,
                    speech_act="explicit_rejection",
                    message_text=raw_text,
                    detail=f"Rejected pending suggestion {suggestion.suggestion_id}.",
                )
            )
            self.pending_suggestion = None
            return {
                "resolved": True,
                "action": "rejected",
                "suggestion": suggestion.to_dict(),
                "concept": concept.to_dict(),
                "detail": f"Suggestion for '{suggestion.standard_term}' was rejected by {speaker_id}.",
            }

        # response == "yes"
        is_new_agreement = speaker_id not in suggestion.agreed_participants
        if is_new_agreement:
            suggestion.agreed_participants.append(speaker_id)
            self._record_human_agreement(concept, speaker_id)

            if concept.human_introducer is None:
                concept.human_introducer = speaker_id
                concept.events.append(
                    ConceptEvent(
                        event_type="introduced",
                        participant_id=speaker_id,
                        participant_role=role,
                        matched_phrase=suggestion.proposed_expression,
                        speech_act="explicit_agreement",
                        message_text=raw_text,
                        detail="First human to accept term became human introducer.",
                    )
                )
            elif speaker_id != concept.human_introducer:
                if speaker_id not in concept.adopters:
                    concept.adopters.append(speaker_id)
                    concept.introducer_credited = True
                    concept.events.append(
                        ConceptEvent(
                            event_type="adopted",
                            participant_id=speaker_id,
                            participant_role=role,
                            matched_phrase=suggestion.proposed_expression,
                            speech_act="explicit_agreement",
                            message_text=raw_text,
                            detail="Explicit 'Yes' confirmation counted as adoption.",
                        )
                    )

            concept.events.append(
                ConceptEvent(
                    event_type="agreed",
                    participant_id=speaker_id,
                    participant_role=role,
                    matched_phrase=suggestion.proposed_expression,
                    speech_act="explicit_agreement",
                    message_text=raw_text,
                    detail=f"Agreed ({len(suggestion.agreed_participants)}/{CONFIRMATION_THRESHOLD}).",
                )
            )
        else:
            concept.events.append(
                ConceptEvent(
                    event_type="duplicate_ignored",
                    participant_id=speaker_id,
                    participant_role=role,
                    matched_phrase=suggestion.proposed_expression,
                    speech_act="explicit_agreement",
                    message_text=raw_text,
                    detail="Repeated 'Yes' from same participant counted only once.",
                )
            )

        distinct_agreements = len(set(suggestion.agreed_participants) - {ROBOT_ID})
        if distinct_agreements >= CONFIRMATION_THRESHOLD and concept.human_introducer is not None:
            suggestion.status = SuggestionStatus.CONFIRMED
            suggestion.resolved_at = utc_now_iso()
            concept.status = ConceptStatus.CONFIRMED
            concept.rejected_in_session = False

            # If this was a semantic link proposal, record the human-confirmed relationship.
            if (
                suggestion.suggestion_kind == "semantic_link"
                and suggestion.related_concept_id
                and suggestion.related_concept_id in self.concepts
            ):
                target = self.concepts[suggestion.related_concept_id]
                if target.concept_id not in concept.confirmed_links:
                    concept.confirmed_links.append(target.concept_id)
                if concept.concept_id not in target.confirmed_links:
                    target.confirmed_links.append(concept.concept_id)

            self.pending_suggestion = None
            return {
                "resolved": True,
                "action": "confirmed",
                "suggestion": suggestion.to_dict(),
                "concept": concept.to_dict(),
                "detail": (
                    f"Suggestion for '{suggestion.standard_term}' confirmed by "
                    f"{distinct_agreements} distinct participants."
                ),
            }

        return {
            "resolved": False,
            "action": "agreement_recorded" if is_new_agreement else "duplicate_agreement_ignored",
            "suggestion": suggestion.to_dict(),
            "concept": concept.to_dict(),
            "detail": (
                f"Agreement count is {distinct_agreements}/{CONFIRMATION_THRESHOLD}; "
                "awaiting another distinct human participant."
            ),
        }

    def process_message(
        self,
        speaker_id: str,
        text: str,
        role: ParticipantRole = "human",
        speaker_name: str | None = None,
        addressee_id: str = "all",
    ) -> ProcessMessageResult:
        """Process a message across ANY subject using:
        1. Strict Yes/No pending suggestion handling
        2. Longest-phrase-first glossary extraction (when applicable)
        3. Subject-independent dynamic concept & definition extraction
        4. Speech-act filtering (questions, negations, uncertainty never adopt)
        5. Semantic similarity detection (strictly distinct from human agreement!)
        """
        if speaker_id not in self.participants:
            self.add_participant(
                speaker_id,
                speaker_name or (ROBOT_NAME if role == "robot" else speaker_id),
                role=role,
            )

        actual_role = self.participants[speaker_id].role
        actual_name = self.participants[speaker_id].name

        msg = ChatMessage(
            message_id=f"msg-{uuid.uuid4().hex[:8]}",
            speaker_id=speaker_id,
            speaker_name=actual_name,
            role=actual_role,
            text=text,
            addressee_id=addressee_id or "all",
        )
        self.messages.append(msg)

        # 1. Check strict "Yes" / "No" resolution of any active pending suggestion.
        suggestion_resolution: dict | None = None
        if self.pending_suggestion is not None:
            parsed = parse_pending_suggestion_response(text)
            if parsed is not None:
                suggestion_resolution = self._resolve_pending_response(
                    speaker_id=speaker_id,
                    role=actual_role,
                    response=parsed,
                    raw_text=text,
                )
                msg.events.append(f"suggestion:{suggestion_resolution['action']}")
                robot_msgs: list[ChatMessage] = []
                if suggestion_resolution["resolved"]:
                    feedback = (
                        f"Confirmed '{suggestion_resolution['suggestion']['standard_term']}'! "
                        "It is now part of our confirmed shared vocabulary."
                        if suggestion_resolution["action"] == "confirmed"
                        else f"Okay, we rejected the suggestion for "
                        f"'{suggestion_resolution['suggestion']['standard_term']}'."
                    )
                    rm = ChatMessage(
                        message_id=f"msg-{uuid.uuid4().hex[:8]}",
                        speaker_id=ROBOT_ID,
                        speaker_name=ROBOT_NAME,
                        role="robot",
                        text=feedback,
                        events=[f"feedback:{suggestion_resolution['action']}"],
                        provider="local_fallback",
                    )
                    self.messages.append(rm)
                    robot_msgs.append(rm)
                elif self.robot_replies and self._is_human(speaker_id, actual_role):
                    action = suggestion_resolution["action"]
                    term = suggestion_resolution["suggestion"]["standard_term"]
                    if action == "duplicate_agreement_ignored":
                        ack = f"I already counted your Yes for '{term}', {actual_name}. Waiting for another learner to reply Yes or No!"
                    else:
                        ack = f"Got your Yes for '{term}', {actual_name}! Waiting for a second distinct learner to confirm with Yes or reject with No."
                    rm = ChatMessage(
                        message_id=f"msg-{uuid.uuid4().hex[:8]}",
                        speaker_id=ROBOT_ID,
                        speaker_name=ROBOT_NAME,
                        role="robot",
                        text=ack,
                        addressee_id=speaker_id,
                        events=[f"feedback:{action}"],
                        provider="local_fallback",
                    )
                    self.messages.append(rm)
                    robot_msgs.append(rm)
                return ProcessMessageResult(
                    message=msg,
                    extracted_matches=[],
                    clarifications=[],
                    semantic_candidates=[],
                    suggestion_created=None,
                    suggestion_resolution=suggestion_resolution,
                    robot_messages=robot_msgs,
                )

        # 2. Longest-phrase-first glossary matches FIRST (preserves exact Rule 4 contract).
        glossary_matches = extract_vocabulary(text)
        occupied = occupied_tokens_from_glossary(glossary_matches)

        # 3. General-purpose dynamic concept extraction over uncovered spans (any subject!).
        dynamic_matches = extract_dynamic_concepts(
            text=text,
            occupied_tokens=occupied,
            known_session_phrases=self._known_dynamic_phrases(),
        )

        # Combine into unified ordered match tuples: (ExtractedMatch, source, definition_text)
        combined: list[tuple[ExtractedMatch, str, str | None]] = [
            (gm, "glossary", None) for gm in glossary_matches
        ]
        for dm in dynamic_matches:
            combined.append(
                (
                    ExtractedMatch(
                        concept_id=dm.concept_id,
                        standard_term=dm.standard_term,
                        matched_phrase=dm.matched_phrase,
                        start_token=dm.start_token,
                        end_token=dm.end_token,
                        start_char=dm.start_char,
                        end_char=dm.end_char,
                    ),
                    "dynamic",
                    dm.definition_text,
                )
            )
        combined.sort(key=lambda item: (item[0].start_token, item[0].end_token))

        extracted_payload: list[dict] = []
        clarifications: list[str] = []
        robot_messages: list[ChatMessage] = []
        semantic_candidates_found: list[dict] = []
        suggestion_created: PendingSuggestion | None = None
        seen_in_message: set[str] = set()
        first_definition_text: str | None = None
        matched_term_labels: list[str] = []

        for match, source, definition_text in combined:
            analysis = analyze_term_in_context(text, match)
            concept = self._get_or_create_concept(
                concept_id=match.concept_id,
                standard_term=match.standard_term,
                source=source,
            )

            if match.matched_phrase not in concept.matched_expressions:
                concept.matched_expressions.append(match.matched_phrase)

            if definition_text and definition_text not in concept.descriptions:
                concept.descriptions.append(definition_text)
                if first_definition_text is None:
                    first_definition_text = definition_text
            elif source == "dynamic" and analysis.is_introduction_eligible and text not in concept.descriptions:
                concept.descriptions.append(text)

            if concept.standard_term not in matched_term_labels:
                matched_term_labels.append(concept.standard_term)

            if match.concept_id not in msg.extracted_concepts:
                msg.extracted_concepts.append(match.concept_id)

            match_info = {
                "concept_id": match.concept_id,
                "standard_term": match.standard_term,
                "matched_phrase": match.matched_phrase,
                "source": concept.source,
                "start_token": match.start_token,
                "end_token": match.end_token,
                "speech_act": analysis.speech_act,
                "is_adoption_eligible": analysis.is_adoption_eligible,
                "reason": analysis.reason,
            }

            # Robot utterance handling (Rule 3: Robot NEVER receives credit).
            if not self._is_human(speaker_id, actual_role):
                if concept.human_introducer is None and not concept.robot_introduced_first:
                    concept.robot_introduced_first = True
                concept.events.append(
                    ConceptEvent(
                        event_type="robot_mention",
                        participant_id=speaker_id,
                        participant_role=actual_role,
                        matched_phrase=match.matched_phrase,
                        speech_act="robot_utterance",
                        message_text=text,
                        detail="Robot mention does not grant introducer or adoption credit.",
                    )
                )
                match_info["outcome"] = "robot_mention_no_credit"
                extracted_payload.append(match_info)
                msg.events.append(f"robot_mention:{match.concept_id}")
                continue

            # Rule 5: Questions, negative statements, and uncertainty NEVER adopt.
            if not analysis.is_adoption_eligible:
                concept.events.append(
                    ConceptEvent(
                        event_type=analysis.speech_act,
                        participant_id=speaker_id,
                        participant_role=actual_role,
                        matched_phrase=match.matched_phrase,
                        speech_act=analysis.speech_act,
                        message_text=text,
                        detail=analysis.reason,
                    )
                )
                match_info["outcome"] = f"no_adoption_{analysis.speech_act}"
                extracted_payload.append(match_info)
                msg.events.append(f"no_adoption:{match.concept_id}:{analysis.speech_act}")

                clarification_text, provider_used = generate_clarification(
                    concept_id=match.concept_id,
                    term=concept.standard_term,
                    speech_act=analysis.speech_act,
                    user_text=text,
                    learner_descriptions=concept.descriptions,
                )
                if clarification_text not in clarifications:
                    clarifications.append(clarification_text)
                    rm = ChatMessage(
                        message_id=f"msg-{uuid.uuid4().hex[:8]}",
                        speaker_id=ROBOT_ID,
                        speaker_name=ROBOT_NAME,
                        role="robot",
                        text=clarification_text,
                        extracted_concepts=[],
                        events=[f"clarification:{match.concept_id}"],
                        provider=provider_used,
                    )
                    self.messages.append(rm)
                    robot_messages.append(rm)
                continue

            if match.concept_id in seen_in_message:
                match_info["outcome"] = "duplicate_in_message_ignored"
                extracted_payload.append(match_info)
                continue
            seen_in_message.add(match.concept_id)

            if concept.rejected_in_session:
                match_info["outcome"] = "concept_rejected_in_session"
                extracted_payload.append(match_info)
                msg.events.append(f"rejected_concept_ignored:{match.concept_id}")
                continue

            # Rule 3: First human child to use/accept becomes the human introducer.
            is_new_human_intro = False
            if concept.human_introducer is None:
                concept.human_introducer = speaker_id
                self._record_human_agreement(concept, speaker_id)
                is_new_human_intro = True
                concept.events.append(
                    ConceptEvent(
                        event_type="introduced",
                        participant_id=speaker_id,
                        participant_role=actual_role,
                        matched_phrase=match.matched_phrase,
                        speech_act=analysis.speech_act,
                        message_text=text,
                        detail=(
                            "First child after robot mention became human introducer "
                            "(credit pending adoption by another child)."
                            if concept.robot_introduced_first
                            else "Human introducer recorded (credit pending adoption by another child)."
                        ),
                    )
                )
                match_info["outcome"] = "introduced"
                msg.events.append(f"introduced:{match.concept_id}")

            elif concept.human_introducer == speaker_id:
                concept.events.append(
                    ConceptEvent(
                        event_type="duplicate_ignored",
                        participant_id=speaker_id,
                        participant_role=actual_role,
                        matched_phrase=match.matched_phrase,
                        speech_act=analysis.speech_act,
                        message_text=text,
                        detail="Repeated use by human introducer does not earn adoption credit.",
                    )
                )
                match_info["outcome"] = "duplicate_introducer_use_ignored"
                msg.events.append(f"duplicate_ignored:{match.concept_id}")

            elif speaker_id in concept.adopters:
                concept.events.append(
                    ConceptEvent(
                        event_type="duplicate_ignored",
                        participant_id=speaker_id,
                        participant_role=actual_role,
                        matched_phrase=match.matched_phrase,
                        speech_act=analysis.speech_act,
                        message_text=text,
                        detail="Repeated term use by same adopter does not earn duplicate credit.",
                    )
                )
                match_info["outcome"] = "duplicate_adoption_ignored"
                msg.events.append(f"duplicate_ignored:{match.concept_id}")

            else:
                concept.adopters.append(speaker_id)
                concept.introducer_credited = True
                concept.events.append(
                    ConceptEvent(
                        event_type="adopted",
                        participant_id=speaker_id,
                        participant_role=actual_role,
                        matched_phrase=match.matched_phrase,
                        speech_act=analysis.speech_act,
                        message_text=text,
                        detail=(
                            f"Adopted by {speaker_id}; introducer {concept.human_introducer} "
                            "now receives introducer credit."
                        ),
                    )
                )
                match_info["outcome"] = "adopted"
                msg.events.append(f"adopted:{match.concept_id}")

            # 4. Semantic similarity discovery across DIFFERENT wordings!
            #    Strictly NEVER auto-confirms — only flags candidates & optionally proposes a pending suggestion.
            top_sem_match: SemanticMatch | None = None
            if is_new_human_intro:
                existing_snapshots = [
                    {
                        "concept_id": other.concept_id,
                        "standard_term": other.standard_term,
                        "descriptions": other.descriptions,
                    }
                    for other in self.concepts.values()
                    if other.concept_id != concept.concept_id and not other.rejected_in_session
                ]
                sem_matches = find_semantic_candidates(
                    new_concept_id=concept.concept_id,
                    new_label=concept.standard_term,
                    new_context=" ".join(concept.descriptions) or text,
                    existing_concepts=existing_snapshots,
                    threshold=self.semantic_threshold,
                )
                for sm in sem_matches:
                    sm_dict = sm.to_dict()
                    semantic_candidates_found.append(sm_dict)
                    self.semantic_matches_log.append(sm_dict)
                    if not any(
                        c.get("target_concept_id") == sm.target_concept_id
                        for c in concept.semantic_candidates
                    ):
                        concept.semantic_candidates.append(sm_dict)
                    concept.events.append(
                        ConceptEvent(
                            event_type="semantic_candidate",
                            participant_id=ROBOT_ID,
                            participant_role="robot",
                            matched_phrase=sm.target_label,
                            speech_act="semantic_similarity",
                            message_text=text,
                            detail=f"{sm.evidence} (NOT confirmed agreement.)",
                        )
                    )
                    msg.events.append(f"semantic_candidate:{sm.target_concept_id}")
                if sem_matches:
                    top_sem_match = sem_matches[0]

            # 5. Teachable-robot follow-up when a brand-new unfamiliar term is defined.
            if (
                is_new_human_intro
                and concept.source == "dynamic"
                and definition_text
                and not self.auto_suggest
            ):
                followup, provider_used = generate_teachable_followup(
                    term=concept.standard_term,
                    definition_text=definition_text,
                    is_new_unfamiliar=True,
                )
                rm = ChatMessage(
                    message_id=f"msg-{uuid.uuid4().hex[:8]}",
                    speaker_id=ROBOT_ID,
                    speaker_name=ROBOT_NAME,
                    role="robot",
                    text=followup,
                    events=[f"teachable_followup:{concept.concept_id}"],
                    provider=provider_used,
                )
                self.messages.append(rm)
                robot_messages.append(rm)

            # 6. Auto-suggest (Rule 1: strictly ONLY if no suggestion is already pending!).
            if self.auto_suggest and self.pending_suggestion is None and concept.status == ConceptStatus.UNCONFIRMED:
                if top_sem_match is not None:
                    suggestion_created = self.create_suggestion(
                        concept_id=concept.concept_id,
                        proposed_expression=match.matched_phrase,
                        semantic_match=top_sem_match,
                    )
                elif is_new_human_intro or match_info["outcome"] == "adopted":
                    suggestion_created = self.create_suggestion(
                        concept_id=concept.concept_id,
                        proposed_expression=match.matched_phrase,
                    )

            extracted_payload.append(match_info)

        # 7. Guarantee the teachable robot ALWAYS responds conversationally to human turns
        #    in interactive mode (when no clarification or suggestion message was already posted).
        if (
            self.robot_replies
            and self._is_human(speaker_id, actual_role)
            and not robot_messages
            and suggestion_created is None
        ):
            human_names = [
                p.name for p in self.participants.values() if p.role == "human"
            ]
            recent_lines = [
                f"{m.speaker_name}: {m.text}"
                for m in self.messages[-6:]
                if not any(
                    ev.startswith(("suggestion_pending:", "semantic_pending:", "feedback:"))
                    for ev in m.events
                )
            ]
            reply_text, provider_used = generate_conversational_reply(
                speaker_name=actual_name,
                user_text=text,
                human_names=human_names,
                recent_history=recent_lines,
                extracted_terms=matched_term_labels,
                definition_text=first_definition_text,
                pending_term=(
                    self.pending_suggestion.standard_term
                    if self.pending_suggestion is not None
                    else None
                ),
                has_suggestion_just_created=suggestion_created is not None,
                robot_strategy=self.robot_strategy,
            )
            rm = ChatMessage(
                message_id=f"msg-{uuid.uuid4().hex[:8]}",
                speaker_id=ROBOT_ID,
                speaker_name=ROBOT_NAME,
                role="robot",
                text=reply_text,
                addressee_id=speaker_id,
                events=["robot_reply"],
                provider=provider_used,
            )
            self.messages.append(rm)
            robot_messages.append(rm)

        return ProcessMessageResult(
            message=msg,
            extracted_matches=extracted_payload,
            clarifications=clarifications,
            semantic_candidates=semantic_candidates_found,
            suggestion_created=suggestion_created,
            suggestion_resolution=suggestion_resolution,
            robot_messages=robot_messages,
        )

    def get_alignment_report(self) -> AlignmentReport:
        return calculate_alignment(
            concepts=self.concepts,
            total_human_participants=self.total_human_participants(),
        )

    def get_multiparty_la_report(self, exclude_stopwords: bool = False) -> dict:
        """Compute live multi-party LA metrics over dialogue turns."""
        utterances = [
            UtteranceRecord(
                turn_index=idx + 1,
                speaker_id=m.speaker_id,
                speaker_role=m.role,
                text=m.text,
                addressee_id=m.addressee_id,
            )
            for idx, m in enumerate(self.messages)
            # Exclude auto-generated system suggestion prompts & feedback from speaker dialogue LA.
            if not any(
                ev.startswith(("suggestion_pending:", "semantic_pending:", "feedback:"))
                for ev in m.events
            )
        ]
        return compute_multiparty_la(
            utterances=utterances,
            participant_ids=list(self.participants.keys()),
            robot_id=ROBOT_ID,
            exclude_stopwords=exclude_stopwords,
        )

    def get_state_snapshot(self, exclude_stopwords: bool = False) -> dict:
        alignment = self.get_alignment_report()
        multiparty = self.get_multiparty_la_report(exclude_stopwords=exclude_stopwords)
        dynamic_count = sum(1 for c in self.concepts.values() if c.source == "dynamic")
        glossary_count = sum(1 for c in self.concepts.values() if c.source == "glossary")
        return {
            "session_id": self.session_id,
            "auto_suggest": self.auto_suggest,
            "robot_strategy": self.robot_strategy,
            "ai_engine": get_ai_provider_status(),
            "concept_sources": {
                "dynamic": dynamic_count,
                "glossary": glossary_count,
            },
            "semantic_candidates_count": len(self.semantic_matches_log),
            "participants": [
                {
                    "participant_id": p.participant_id,
                    "name": p.name,
                    "role": p.role,
                }
                for p in self.participants.values()
            ],
            "total_human_participants": self.total_human_participants(),
            "pending_suggestion": (
                self.pending_suggestion.to_dict()
                if self.pending_suggestion is not None
                else None
            ),
            "suggestion_history": [s.to_dict() for s in self.suggestion_history],
            "alignment": alignment.to_dict(),
            "multiparty_la": multiparty,
            "concepts": {cid: c.to_dict() for cid, c in self.concepts.items()},
            "messages": [
                {
                    "message_id": m.message_id,
                    "speaker_id": m.speaker_id,
                    "speaker_name": m.speaker_name,
                    "role": m.role,
                    "addressee_id": m.addressee_id,
                    "text": m.text,
                    "timestamp": m.timestamp,
                    "extracted_concepts": m.extracted_concepts,
                    "events": m.events,
                    "provider": m.provider,
                }
                for m in self.messages
            ],
        }

    def export_transcript_rows(self) -> list[dict]:
        """Return flat, CSV-ready rows for research export."""
        return [
            {
                "turn": idx + 1,
                "message_id": m.message_id,
                "timestamp": m.timestamp,
                "speaker_id": m.speaker_id,
                "speaker_name": m.speaker_name,
                "role": m.role,
                "addressee_id": m.addressee_id,
                "text": m.text,
                "extracted_concepts": ";".join(m.extracted_concepts),
                "events": ";".join(m.events),
                "provider": m.provider or "",
            }
            for idx, m in enumerate(self.messages)
        ]
