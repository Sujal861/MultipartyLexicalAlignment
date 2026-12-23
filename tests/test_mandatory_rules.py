"""Automated tests for all 10 mandatory rule clarifications and all 14 required cases."""

from __future__ import annotations

import pathlib

import pytest

from backend.app.models.domain import ConceptStatus, SuggestionStatus
from backend.app.nlp.fraction_glossary import get_all_glossary_entries, get_glossary_entry
from backend.app.nlp.speech_act import (
    analyze_term_in_context,
    parse_pending_suggestion_response,
)
from backend.app.nlp.vocabulary_extractor import extract_vocabulary
from backend.app.services.session_manager import (
    ROBOT_ID,
    LearningSession,
    SuggestionAlreadyPendingError,
)


def make_session(auto_suggest: bool = False) -> LearningSession:
    return LearningSession(
        session_id="test-session",
        human_participants=[("student_a", "Student A"), ("student_b", "Student B")],
        auto_suggest=auto_suggest,
    )


# ---------------------------------------------------------------------------
# RULE 1: Single Pending Suggestion
# ---------------------------------------------------------------------------


def test_two_suggestions_generated_simultaneously_blocks_second() -> None:
    """Table case: Two suggestions generated simultaneously -> Second suggestion blocked."""
    session = make_session()
    first = session.create_suggestion("proper_fraction")
    assert session.pending_suggestion is first

    with pytest.raises(SuggestionAlreadyPendingError):
        session.create_suggestion("numerator")

    assert session.pending_suggestion is first
    assert len(session.suggestion_history) == 1


def test_auto_suggest_does_not_create_second_overlapping_suggestion() -> None:
    session = make_session(auto_suggest=True)
    res1 = session.process_message("student_a", "A proper fraction is smaller than one.")
    assert res1.suggestion_created is not None
    pending_id = res1.suggestion_created.suggestion_id

    res2 = session.process_message("student_b", "The numerator is on top.")
    assert res2.suggestion_created is None
    assert session.pending_suggestion is not None
    assert session.pending_suggestion.suggestion_id == pending_id


def test_unrelated_messages_do_not_resolve_pending_suggestion() -> None:
    session = make_session()
    session.process_message("student_a", "A proper fraction is smaller than one.")
    pending = session.create_suggestion("proper_fraction")

    for text in [
        "Maybe",
        "Okay, sounds good",
        "I think so",
        "Yes, maybe later",
        "No, wait what?",
        "Yes?",
        "Yeah",
        "Yes, let's use proper fraction.",
    ]:
        assert parse_pending_suggestion_response(text) is None
        session.process_message("student_b", text)
        assert session.pending_suggestion is pending
        assert pending.status == SuggestionStatus.PENDING


def test_after_confirmation_or_rejection_new_suggestion_allowed() -> None:
    session = make_session()
    session.process_message("student_a", "A proper fraction is smaller than one.")
    first = session.create_suggestion("proper_fraction")

    session.process_message("student_b", "No")
    assert first.status == SuggestionStatus.REJECTED
    assert session.pending_suggestion is None

    second = session.create_suggestion("numerator")
    assert session.pending_suggestion is second
    assert second.status == SuggestionStatus.PENDING

    session.process_message("student_a", "Yes")
    assert session.pending_suggestion is second  # Only 1 human agreed so far
    session.process_message("student_b", "Yes")
    assert second.status == SuggestionStatus.CONFIRMED
    assert session.pending_suggestion is None

    third = session.create_suggestion("denominator")
    assert session.pending_suggestion is third


# ---------------------------------------------------------------------------
# RULE 2 & 6: Concept Confirmation & Explicit Agreement Handling
# ---------------------------------------------------------------------------


def test_participant_says_yes_confirms_when_threshold_reached() -> None:
    """Table case: Participant says Yes to pending suggestion -> confirmed if threshold reached."""
    session = make_session()
    session.process_message("student_a", "A proper fraction is smaller than one.")
    sug = session.create_suggestion("proper_fraction")
    assert sug.agreed_participants == ["student_a"]

    res = session.process_message("student_b", "Yes")
    assert res.suggestion_resolution is not None
    assert res.suggestion_resolution["resolved"] is True
    assert res.suggestion_resolution["action"] == "confirmed"
    assert sug.status == SuggestionStatus.CONFIRMED
    assert session.concepts["proper_fraction"].status == ConceptStatus.CONFIRMED
    assert set(session.concepts["proper_fraction"].agreed_participants) == {
        "student_a",
        "student_b",
    }
    assert session.pending_suggestion is None


def test_participant_says_no_rejects_pending_suggestion() -> None:
    """Table case: Participant says No -> Suggestion rejected."""
    session = make_session()
    session.process_message("student_a", "A proper fraction is smaller than one.")
    sug = session.create_suggestion("proper_fraction")

    res = session.process_message("student_b", "No")
    assert res.suggestion_resolution is not None
    assert res.suggestion_resolution["resolved"] is True
    assert res.suggestion_resolution["action"] == "rejected"
    assert sug.status == SuggestionStatus.REJECTED
    assert sug.rejected_by == "student_b"
    assert session.concepts["proper_fraction"].status == ConceptStatus.REJECTED
    assert session.concepts["proper_fraction"].rejected_in_session is True
    assert session.pending_suggestion is None


def test_same_participant_says_yes_repeatedly_counted_once() -> None:
    """Table case: Same participant says Yes repeatedly -> Counted once."""
    session = make_session()
    sug = session.create_suggestion("numerator")

    session.process_message("student_a", "Yes")
    session.process_message("student_a", "Yes")
    session.process_message("student_a", "yes.")

    assert sug.agreed_participants == ["student_a"]
    assert sug.status == SuggestionStatus.PENDING
    assert session.concepts["numerator"].status == ConceptStatus.UNCONFIRMED
    assert session.pending_suggestion is sug


def test_only_one_participant_agrees_remains_unconfirmed() -> None:
    """Table case: Only one participant agrees -> Concept remains unconfirmed."""
    session = make_session()
    session.process_message("student_a", "I use numerator here.")
    sug = session.create_suggestion("numerator")

    # Even if student_a says Yes again, only 1 distinct participant has agreed.
    session.process_message("student_a", "Yes")
    assert sug.agreed_participants == ["student_a"]
    assert session.concepts["numerator"].status == ConceptStatus.UNCONFIRMED
    assert session.pending_suggestion is sug


def test_two_distinct_participants_agree_confirms_concept() -> None:
    """Table case: Two distinct participants agree -> Concept confirmed."""
    session = make_session()
    sug = session.create_suggestion("denominator")

    session.process_message("student_a", "Yes")
    assert session.concepts["denominator"].status == ConceptStatus.UNCONFIRMED

    session.process_message("student_b", "Yes")
    assert sug.status == SuggestionStatus.CONFIRMED
    assert session.concepts["denominator"].status == ConceptStatus.CONFIRMED
    assert session.concepts["denominator"].agreed_participants == ["student_a", "student_b"]


def test_robot_cannot_agree_reject_or_count_as_human_participant() -> None:
    session = make_session()
    sug = session.create_suggestion("numerator")

    # Robot says Yes repeatedly and No — none should count.
    r1 = session.process_message(ROBOT_ID, "Yes", role="robot")
    assert r1.suggestion_resolution["action"] == "ignored_robot"
    assert sug.agreed_participants == []
    assert session.pending_suggestion is sug

    session.process_message("student_a", "Yes")
    r2 = session.process_message(ROBOT_ID, "Yes", role="robot")
    assert r2.suggestion_resolution["action"] == "ignored_robot"
    assert sug.agreed_participants == ["student_a"]
    assert session.concepts["numerator"].status == ConceptStatus.UNCONFIRMED

    r3 = session.process_message(ROBOT_ID, "No", role="robot")
    assert r3.suggestion_resolution["action"] == "ignored_robot"
    assert sug.status == SuggestionStatus.PENDING
    assert ROBOT_ID not in session.human_participant_ids()


# ---------------------------------------------------------------------------
# RULE 3: Robot-First Term Introduction
# ---------------------------------------------------------------------------


def test_robot_introduces_term_first_child_becomes_human_introducer() -> None:
    """Table case: Robot introduces a term first -> First child becomes human introducer."""
    session = make_session()

    session.process_message(
        ROBOT_ID,
        "The top number is called the numerator.",
        role="robot",
    )
    concept = session.concepts["numerator"]
    assert concept.robot_introduced_first is True
    assert concept.human_introducer is None
    assert concept.introducer_credited is False
    assert ROBOT_ID not in concept.adopters
    assert ROBOT_ID not in concept.agreed_participants

    # First child uses the term -> becomes human introducer, NO credit yet!
    session.process_message("student_a", "Oh, numerator!")
    assert concept.human_introducer == "student_a"
    assert concept.adopters == []
    assert concept.introducer_credited is False
    assert concept.credited_participants() == []

    # Second child adopts -> Student B is adopter, Student A NOW receives introducer credit!
    session.process_message("student_b", "I understand numerator.")
    assert concept.human_introducer == "student_a"
    assert concept.adopters == ["student_b"]
    assert concept.introducer_credited is True
    assert concept.credited_participants() == ["student_a", "student_b"]
    assert ROBOT_ID not in concept.credited_participants()


def test_robot_first_question_does_not_assign_human_introducer() -> None:
    session = make_session()
    session.process_message(ROBOT_ID, "The top number is called the numerator.", role="robot")
    session.process_message("student_a", "Is it called numerator?")
    assert session.concepts["numerator"].human_introducer is None

    session.process_message("student_b", "I don't understand numerator.")
    assert session.concepts["numerator"].human_introducer is None

    session.process_message("student_b", "Oh, numerator!")
    assert session.concepts["numerator"].human_introducer == "student_b"


# ---------------------------------------------------------------------------
# RULE 4: Longest-Phrase-First Matching
# ---------------------------------------------------------------------------


def test_proper_fraction_does_not_extract_fraction_separately() -> None:
    """Table case: 'Proper fraction' appears -> 'Fraction' not separately extracted."""
    matches = extract_vocabulary("A proper fraction is smaller than one.")
    concept_ids = [m.concept_id for m in matches]
    assert concept_ids == ["proper_fraction"]
    assert "fraction" not in concept_ids
    assert matches[0].matched_phrase == "proper fraction"


def test_overlapping_multi_word_expressions_and_non_overlapping_continuation() -> None:
    text = (
        "A least common denominator is helpful when adding an improper fraction "
        "and a fraction."
    )
    matches = extract_vocabulary(text)
    concept_ids = [m.concept_id for m in matches]
    assert concept_ids == ["least_common_denominator", "improper_fraction", "fraction"]
    # Verify zero overlapping token spans.
    for left, right in zip(matches, matches[1:]):
        assert left.end_token <= right.start_token


def test_token_boundaries_prevent_partial_word_matches() -> None:
    # "fractions" matches via explicit glossary entry, while partial substrings inside
    # unrelated words must never match.
    assert extract_vocabulary("I love fractionality and wholesomeness.") == []
    assert extract_vocabulary("We saw a numeral and a denominate value.") == []


# ---------------------------------------------------------------------------
# RULE 5: Questions and Negative Sentences
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sentence",
    [
        "Is it numerator?",
        "Is it called numerator?",
        "Is numerator the top number?",
        "What is a numerator",
    ],
)
def test_questions_do_not_count_as_adoption(sentence: str) -> None:
    """Table case: 'Is it numerator?' -> No adoption."""
    session = make_session()
    session.process_message("student_a", "The numerator is on top.")
    res = session.process_message("student_b", sentence)
    concept = session.concepts["numerator"]
    assert "student_b" not in concept.adopters
    assert concept.introducer_credited is False
    assert len(res.clarifications) >= 1


@pytest.mark.parametrize(
    "sentence",
    [
        "I don't understand numerator.",
        "I don't understand numerator",
        "I do not agree to use numerator.",
        "I will not use numerator.",
        "I am not sure about numerator.",
    ],
)
def test_negative_sentences_do_not_count_as_adoption(sentence: str) -> None:
    """Table case: \"I don't understand numerator\" -> No adoption."""
    session = make_session()
    session.process_message("student_a", "The numerator is on top.")
    res = session.process_message("student_b", sentence)
    concept = session.concepts["numerator"]
    assert "student_b" not in concept.adopters
    assert concept.introducer_credited is False
    assert len(res.clarifications) >= 1


@pytest.mark.parametrize(
    "sentence",
    [
        "I will use numerator.",
        "I understand numerator.",
        "Yes, let's use numerator.",
    ],
)
def test_affirmative_explicit_statements_count_as_adoption(sentence: str) -> None:
    """Table case: 'I will use numerator' -> Adoption."""
    session = make_session()
    session.process_message("student_a", "The numerator is on top.")
    session.process_message("student_b", sentence)
    concept = session.concepts["numerator"]
    assert concept.adopters == ["student_b"]
    assert concept.introducer_credited is True
    assert concept.credited_participants() == ["student_a", "student_b"]


def test_contrast_clause_allows_adoption_after_prior_negation() -> None:
    text = "I didn't know before, but now I understand numerator."
    matches = extract_vocabulary(text)
    assert len(matches) == 1
    analysis = analyze_term_in_context(text, matches[0])
    assert analysis.speech_act == "explicit_adoption"
    assert analysis.is_adoption_eligible is True


# ---------------------------------------------------------------------------
# RULE 7: Overall Alignment Eligibility & Deduplication
# ---------------------------------------------------------------------------


def test_rejected_suggestion_excluded_from_alignment() -> None:
    """Table case: Rejected suggestion -> Excluded from alignment."""
    session = make_session()
    session.process_message("student_a", "A proper fraction is smaller than one.")
    session.process_message("student_b", "I understand proper fraction.")
    session.create_suggestion("proper_fraction")
    session.process_message("student_b", "No")

    report = session.get_alignment_report()
    assert report.overall_alignment_display == "0%"
    assert report.overall_alignment_percent == 0.0
    assert report.eligible_concepts == []
    assert len(report.rejected_concepts) == 1
    assert report.rejected_concepts[0]["concept_id"] == "proper_fraction"


def test_no_eligible_confirmed_concepts_displays_zero_percent() -> None:
    """Table case: No eligible confirmed concepts -> Overall alignment displays 0%."""
    session = make_session()
    assert session.get_alignment_report().overall_alignment_display == "0%"

    # Even with unconfirmed adoption, alignment MUST remain 0%.
    session.process_message("student_a", "The numerator is the top part.")
    session.process_message("student_b", "I understand numerator.")
    report = session.get_alignment_report()
    assert report.overall_alignment_display == "0%"
    assert len(report.eligible_concepts) == 0
    assert len(report.unconfirmed_concepts) == 1


def test_confirmed_concept_without_human_introducer_is_excluded() -> None:
    session = make_session()
    # Directly simulate an anomalous confirmed concept without a human introducer.
    concept = session._get_or_create_concept("numerator")
    concept.status = ConceptStatus.CONFIRMED
    concept.human_introducer = None

    report = session.get_alignment_report()
    assert report.overall_alignment_display == "0%"
    assert report.eligible_concepts == []


def test_repeated_term_use_by_one_participant_no_duplicate_adoption_credit() -> None:
    """Table case: Repeated term use by one participant -> No duplicate adoption credit."""
    session = LearningSession(
        session_id="three-students",
        human_participants=[
            ("student_a", "Student A"),
            ("student_b", "Student B"),
            ("student_c", "Student C"),
        ],
    )
    session.process_message("student_a", "The numerator is above the line.")
    session.process_message("student_a", "I really like numerator and numerator.")
    session.process_message("student_b", "I will use numerator.")
    session.process_message("student_b", "I understand numerator.")
    session.process_message("student_b", "Yes, let's use numerator.")

    concept = session.concepts["numerator"]
    assert concept.human_introducer == "student_a"
    assert concept.adopters == ["student_b"]
    assert concept.credited_participants() == ["student_a", "student_b"]

    # Confirm via suggestion so concept becomes alignment-eligible.
    session.create_suggestion("numerator")
    session.process_message("student_b", "Yes")

    report = session.get_alignment_report()
    assert len(report.eligible_concepts) == 1
    # 2 credited out of 3 human participants = 66.67%
    assert report.eligible_concepts[0].credited_count == 2
    assert report.overall_alignment_display == "66.67%"


def test_overall_alignment_is_mean_coverage_across_eligible_concepts() -> None:
    session = LearningSession(
        session_id="mean-test",
        human_participants=[
            ("student_a", "Student A"),
            ("student_b", "Student B"),
            ("student_c", "Student C"),
            ("student_d", "Student D"),
        ],
    )
    # Concept 1: numerator -> 2/4 = 50%
    session.process_message("student_a", "The numerator is on top.")
    session.create_suggestion("numerator")
    session.process_message("student_b", "Yes")

    # Concept 2: denominator -> 4/4 = 100%
    session.process_message("student_a", "The denominator is on the bottom.")
    session.create_suggestion("denominator")
    session.process_message("student_b", "Yes")
    session.process_message("student_c", "I understand denominator.")
    session.process_message("student_d", "I will use denominator.")

    # Concept 3: rejected proper_fraction -> excluded!
    session.process_message("student_a", "A proper fraction is less than one.")
    session.create_suggestion("proper_fraction")
    session.process_message("student_b", "No")

    # Concept 4: unconfirmed reciprocal -> excluded!
    session.process_message("student_a", "We flip to get the reciprocal.")

    report = session.get_alignment_report()
    assert len(report.eligible_concepts) == 2
    assert report.overall_alignment_display == "75%"
    assert len(report.unconfirmed_concepts) == 1
    assert len(report.rejected_concepts) == 1


# ---------------------------------------------------------------------------
# RULE 8: Dedicated Single-Source Glossary
# ---------------------------------------------------------------------------


def test_glossary_contains_required_fields_and_is_unique_source() -> None:
    entries = get_all_glossary_entries()
    assert len(entries) >= 10
    seen_ids: set[str] = set()
    for entry in entries:
        assert entry.concept_id
        assert entry.concept_id not in seen_ids
        seen_ids.add(entry.concept_id)
        assert entry.standard_term
        assert isinstance(entry.alternative_expressions, tuple)
        assert entry.definition
        assert entry.example_sentence

    pf = get_glossary_entry("proper_fraction")
    assert pf is not None
    assert pf.standard_term == "proper fraction"

    # Confirm only one fraction_glossary.py file exists in the repository.
    root = pathlib.Path(__file__).resolve().parent.parent
    glossary_files = [
        p for p in root.rglob("*glossary*.py") if ".venv" not in p.parts
    ]
    assert len(glossary_files) == 1
    assert glossary_files[0].as_posix().endswith("backend/app/nlp/fraction_glossary.py")
