"""Automated tests for subject-independent general-purpose NLP, semantic engine,
teachable robot fallbacks, and strict separation of similarity vs human agreement.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.models.domain import ConceptStatus, SuggestionStatus
from backend.app.nlp.semantic_engine import (
    compute_semantic_similarity,
    get_ai_provider_status,
)
from backend.app.services.session_manager import ROBOT_ID, LearningSession

client = TestClient(app)


def test_dynamic_concepts_work_across_multiple_non_math_subjects() -> None:
    session = LearningSession(
        session_id="multi-domain",
        human_participants=[("student_a", "Student A"), ("student_b", "Student B")],
        auto_suggest=False,
    )
    session.process_message("student_a", "Photosynthesis is how plants turn sunlight into food.")
    session.process_message("student_a", "Supply and demand control prices in a market.")
    session.process_message("student_a", "A metaphor compares two different things directly.")
    session.process_message("student_a", "A neural network learns patterns from data.")

    for cid in ("photosynthesis", "supply_and_demand", "metaphor", "neural_network"):
        assert cid in session.concepts
        assert session.concepts[cid].source == "dynamic"
        assert session.concepts[cid].human_introducer == "student_a"
        assert session.concepts[cid].status == ConceptStatus.UNCONFIRMED


def test_unfamiliar_invented_term_supported_without_glossary_entry() -> None:
    session = LearningSession(
        session_id="unfamiliar-term",
        human_participants=[("student_a", "Student A"), ("student_b", "Student B")],
        auto_suggest=False,
    )
    res = session.process_message("student_a", "A zorb is a glowing crystal that stores music.")
    assert "zorb" in session.concepts
    assert session.concepts["zorb"].source == "dynamic"
    assert session.concepts["zorb"].human_introducer == "student_a"
    assert "glowing crystal that stores music" in session.concepts["zorb"].descriptions[0].lower()
    # Teachable robot asks a curious follow-up question.
    assert any("zorb" in m.text.lower() for m in res.robot_messages)

    # Confirm with two distinct humans -> alignment becomes 100%!
    session.create_suggestion("zorb")
    session.process_message("student_b", "Yes")
    assert session.concepts["zorb"].status == ConceptStatus.CONFIRMED
    assert session.get_alignment_report().overall_alignment_display == "100%"


def test_semantic_similarity_detects_different_wordings_without_auto_confirming() -> None:
    score, match_type, evidence = compute_semantic_similarity(
        "photosynthesis",
        "how plants turn sunlight into food",
        "solar cooking",
        "green leaves converting light into sugar energy",
    )
    assert score >= 0.42
    assert match_type == "semantic_similarity"
    assert evidence

    # Inside a session, semantic candidate MUST NOT confirm or affect alignment score!
    session = LearningSession(
        session_id="semantic-vs-agree",
        human_participants=[("student_a", "Student A"), ("student_b", "Student B")],
        auto_suggest=False,
    )
    session.process_message("student_a", "Photosynthesis is how plants turn sunlight into food.")

    res2 = session.process_message(
        "student_b",
        "Solar cooking is green leaves converting light into sugar energy.",
    )
    assert len(res2.semantic_candidates) >= 1
    assert any(c["target_concept_id"] == "photosynthesis" for c in res2.semantic_candidates)
    assert all(c["is_confirmed_agreement"] is False for c in res2.semantic_candidates)

    # Alignment MUST STILL be 0% until 2 distinct humans explicitly agree!
    assert session.get_alignment_report().overall_alignment_display == "0%"

    # Robot proposes a single pending semantic-link suggestion; only explicit human Yes confirms it!
    top_match = res2.semantic_candidates[0]
    from backend.app.nlp.semantic_engine import SemanticMatch

    sem_obj = SemanticMatch(
        source_concept_id=top_match["source_concept_id"],
        source_label=top_match["source_label"],
        target_concept_id=top_match["target_concept_id"],
        target_label=top_match["target_label"],
        similarity_score=top_match["similarity_score"],
        match_type=top_match["match_type"],
        evidence=top_match["evidence"],
        provider=top_match["provider"],
    )
    session.create_suggestion(
        concept_id=top_match["source_concept_id"],
        standard_term=top_match["source_label"],
        semantic_match=sem_obj,
    )
    assert session.pending_suggestion is not None
    assert session.pending_suggestion.suggestion_kind == "semantic_link"
    assert session.pending_suggestion.status == SuggestionStatus.PENDING

    # Once student_a explicitly confirms with "Yes" (student_b already introduced solar_cooking), confirmed!
    session.process_message("student_a", "Yes")
    assert session.concepts[top_match["source_concept_id"]].status == ConceptStatus.CONFIRMED
    assert "photosynthesis" in session.concepts[top_match["source_concept_id"]].confirmed_links
    assert session.get_alignment_report().overall_alignment_display == "100%"


def test_questions_and_negations_on_general_topics_do_not_adopt() -> None:
    session = LearningSession(
        session_id="general-qa",
        human_participants=[("student_a", "Student A"), ("student_b", "Student B")],
        auto_suggest=False,
    )
    session.process_message("student_a", "Photosynthesis is how plants turn sunlight into food.")
    q_res = session.process_message("student_b", "What is photosynthesis?")
    assert "student_b" not in session.concepts["photosynthesis"].adopters
    assert len(q_res.clarifications) >= 1
    assert "plants" in q_res.clarifications[0].lower()

    n_res = session.process_message("student_b", "I don't understand photosynthesis.")
    assert "student_b" not in session.concepts["photosynthesis"].adopters
    assert len(n_res.clarifications) >= 1

    # Explicit adoption on a general-domain term works!
    session.process_message("student_b", "I understand photosynthesis.")
    assert session.concepts["photosynthesis"].adopters == ["student_b"]
    assert session.concepts["photosynthesis"].introducer_credited is True


def test_robot_first_rule_applies_to_general_domain_concepts() -> None:
    session = LearningSession(
        session_id="robot-first-general",
        human_participants=[("student_a", "Student A"), ("student_b", "Student B")],
        auto_suggest=False,
    )
    session.process_message(
        ROBOT_ID,
        "A metaphor compares two different things directly.",
        role="robot",
    )
    concept = session.concepts["metaphor"]
    assert concept.robot_introduced_first is True
    assert concept.human_introducer is None

    session.process_message("student_a", "Oh, metaphor is cool!")
    assert concept.human_introducer == "student_a"
    assert concept.introducer_credited is False

    session.process_message("student_b", "I will use metaphor in my poem.")
    assert concept.adopters == ["student_b"]
    assert concept.introducer_credited is True


def test_local_fallback_works_offline_and_api_exposes_provider_status(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    status = get_ai_provider_status()
    assert status["provider"] == "local_fallback"
    assert status["external_ai_available"] is False

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["ai_engine"]["provider"] == "local_fallback"

    cmp_resp = client.post(
        "/api/semantic-compare",
        json={
            "label_a": "photosynthesis",
            "context_a": "plants make food using sunlight",
            "label_b": "light feeding",
            "context_b": "green leaves turn solar energy into sugar",
        },
    )
    assert cmp_resp.status_code == 200
    body = cmp_resp.json()
    assert body["similarity_score"] >= 0.42
    assert body["is_confirmed_agreement"] is False
    assert body["provider"] == "local_fallback"


def test_robot_always_responds_in_interactive_mode_without_breaking_rules() -> None:
    session = LearningSession(
        session_id="responsive-robot",
        human_participants=[("student_a", "Student A"), ("student_b", "Student B")],
        auto_suggest=True,
    )

    for text in [
        "Hi!",
        "How are you?",
        "Who are you?",
        "Let's talk about gravity.",
        "I think gravity is really interesting.",
        "Thanks!",
    ]:
        res = session.process_message("student_a", text)
        assert len(res.robot_messages) >= 1 or res.suggestion_created is not None

    # Even while a suggestion is pending, robot still responds to unrelated chat
    # without accidentally resolving the pending suggestion or creating a second one!
    assert session.pending_suggestion is not None
    pending_id = session.pending_suggestion.suggestion_id
    r_mid = session.process_message("student_b", "Okay cool, tell me more.")
    assert len(r_mid.robot_messages) >= 1
    assert session.pending_suggestion is not None
    assert session.pending_suggestion.suggestion_id == pending_id
    assert session.get_alignment_report().overall_alignment_display == "0%"
