"""Linguistic and contextual speech-act checks for vocabulary adoption.

Prevents questions, negative statements, refusals, and confusion expressions
from counting as lexical adoption while supporting explicit adoption and
affirmative classroom usage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from backend.app.nlp.fraction_glossary import get_glossary_entry
from backend.app.nlp.vocabulary_extractor import ExtractedMatch, normalize_text

SpeechActType = Literal[
    "question",
    "negation",
    "uncertainty",
    "explicit_adoption",
    "affirmative_use",
]

_SENTENCE_SPLIT_RE = re.compile(r"[^.!?;]+[.!?;]*")
_CONTRAST_SPLIT_RE = re.compile(r"\b(?:but|however|although|though|whereas)\b", re.IGNORECASE)
_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:well|so|wait|um|uh|hey|hi|hello|okay|ok|oh|hmm|excuse me|please|yes|no|sorry|robot|teacher)[,\s]+)+",
    re.IGNORECASE,
)

# Interrogative inversion or wh-word question starts (after stripping fillers).
_QUESTION_START_RE = re.compile(
    r"^(?:"
    r"(?:what|what's|why|how|how's|when|where|which|who|who's|whose|whom)\b"
    r"|"
    r"(?:is|are|was|were|isn't|aren't|wasn't|weren't|do|does|did|don't|doesn't|didn't|"
    r"can|could|can't|couldn't|will|would|won't|wouldn't|shall|should|shouldn't|"
    r"have|has|had|haven't|hasn't|hadn't|may|might)"
    r"\s+(?:it|this|that|these|those|there|we|you|i|he|she|they|a|an|the|my|our|your|one|calling|using|[a-z]+)\b"
    r")",
    re.IGNORECASE,
)

_EMBEDDED_QUESTION_RE = re.compile(
    r"\b(?:i wonder (?:if|what|why|how|whether)|do you know|can you tell me|"
    r"could you explain|tell me what|asking (?:if|whether)|"
    r"what does .+ mean|does .+ mean|is .+ called)\b",
    re.IGNORECASE,
)

_UNCERTAINTY_RE = re.compile(
    r"\b(?:not sure|unsure|i'm confused|i am confused|confused about|confusing|"
    r"no idea|i forgot|forgot what|forget what|mix up|mixed up|"
    r"hard to understand|difficult to understand|i'm lost|i am lost|"
    r"maybe it is|maybe it's|i guess|possibly|not certain)\b",
    re.IGNORECASE,
)

_NEGATION_PHRASE_RE = re.compile(
    r"\b(?:do not understand|don't understand|didn't understand|did not understand|"
    r"can't understand|cannot understand|don't know|do not know|didn't know|did not know|"
    r"don't agree|do not agree|not agree|disagree|refuse|reject|"
    r"don't get|do not get|didn't get|did not get|"
    r"doesn't make sense|does not make sense|makes no sense|"
    r"won't use|will not use|don't use|do not use|not going to use|never use|"
    r"stop using|don't want to use|do not want to use|cannot remember|can't remember|"
    r"don't remember|do not remember|never heard)\b",
    re.IGNORECASE,
)

_NEGATION_TOKEN_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|hardly|barely|"
    r"don't|doesn't|didn't|isn't|aren't|wasn't|weren't|"
    r"can't|cannot|couldn't|won't|wouldn't|shouldn't|shan't|"
    r"haven't|hasn't|hadn't)\b",
    re.IGNORECASE,
)

_EXPLICIT_ADOPTION_RE = re.compile(
    r"\b(?:"
    r"i will use|i'll use|i am going to use|i'm going to use|"
    r"let's use|lets use|we can use|we should use|we will use|we'll use|"
    r"i agree to use|i want to use|i'd like to use|i would like to use|"
    r"i understand|now i understand|i get|now i get|got it|makes sense|"
    r"i agree|yes,?\s*let's use|i'll call it|i will call it|we should call it"
    r")\b",
    re.IGNORECASE,
)

_PENDING_RESPONSE_YES_RE = re.compile(r"^\s*yes\s*[.!]?\s*$", re.IGNORECASE)
_PENDING_RESPONSE_NO_RE = re.compile(r"^\s*no\s*[.!]?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class ClauseSpan:
    text: str
    start_char: int
    end_char: int
    ends_with_question: bool


@dataclass(frozen=True)
class TermContextAnalysis:
    concept_id: str
    matched_phrase: str
    clause_text: str
    speech_act: SpeechActType
    is_adoption_eligible: bool
    is_introduction_eligible: bool
    reason: str
    clarification_response: str | None = None


def parse_pending_suggestion_response(text: str) -> Literal["yes", "no"] | None:
    """Strictly parse a message resolving a pending suggestion.

    Only "Yes" and "No" (case-insensitive, optional whitespace and optional
    single trailing '.' or '!') resolve a pending suggestion. Questions like
    "Yes?" and longer/unrelated messages return None.
    """
    if _PENDING_RESPONSE_YES_RE.fullmatch(text):
        return "yes"
    if _PENDING_RESPONSE_NO_RE.fullmatch(text):
        return "no"
    return None


def _split_into_clauses(normalized_text: str) -> list[ClauseSpan]:
    """Split normalised text into sentence and contrast clauses preserving spans."""
    clauses: list[ClauseSpan] = []

    for sent_match in _SENTENCE_SPLIT_RE.finditer(normalized_text):
        raw_sent = sent_match.group(0)
        sent_start = sent_match.start()
        ends_with_q = raw_sent.rstrip().endswith("?")

        # Strip trailing sentence punctuation when splitting contrast sub-clauses,
        # but preserve the sentence-level question flag on the sub-clauses when relevant.
        body = raw_sent.rstrip(".!?; ")
        if not body.strip():
            continue

        body_start = sent_start + (len(raw_sent) - len(raw_sent.lstrip()))
        trimmed_body = raw_sent.lstrip().rstrip(".!?; ")

        last_end = 0
        sub_matches = list(_CONTRAST_SPLIT_RE.finditer(trimmed_body))
        if not sub_matches:
            clauses.append(
                ClauseSpan(
                    text=trimmed_body.strip(),
                    start_char=body_start,
                    end_char=body_start + len(trimmed_body),
                    ends_with_question=ends_with_q,
                )
            )
            continue

        for cm in sub_matches:
            left = trimmed_body[last_end : cm.start()].strip(" ,")
            if left:
                offset = trimmed_body.find(left, last_end)
                clauses.append(
                    ClauseSpan(
                        text=left,
                        start_char=body_start + offset,
                        end_char=body_start + offset + len(left),
                        ends_with_question=False,
                    )
                )
            last_end = cm.end()

        right = trimmed_body[last_end:].strip(" ,")
        if right:
            offset = trimmed_body.find(right, last_end)
            clauses.append(
                ClauseSpan(
                    text=right,
                    start_char=body_start + offset,
                    end_char=body_start + offset + len(right),
                    ends_with_question=ends_with_q,
                )
            )

    return clauses


def _find_clause_for_match(clauses: list[ClauseSpan], match: ExtractedMatch) -> ClauseSpan:
    for clause in clauses:
        if clause.start_char <= match.start_char < clause.end_char:
            return clause
    # Fallback: closest clause.
    return ClauseSpan(
        text=match.matched_phrase,
        start_char=match.start_char,
        end_char=match.end_char,
        ends_with_question=False,
    )


def _build_clarification(concept_id: str, speech_act: SpeechActType) -> str:
    entry = get_glossary_entry(concept_id)
    if entry is None:
        return "Would you like me to explain that math term?"

    if speech_act == "question":
        return (
            f"Great question! A {entry.standard_term} is: {entry.definition} "
            f"Example: {entry.example_sentence}"
        )
    if speech_act == "negation":
        return (
            f"No problem — let's review {entry.standard_term}: {entry.definition} "
            f"Example: {entry.example_sentence}"
        )
    return (
        f"Let's clarify {entry.standard_term}: {entry.definition} "
        f"Example: {entry.example_sentence}"
    )


def analyze_term_in_context(original_text: str, match: ExtractedMatch) -> TermContextAnalysis:
    """Classify the speech act for a single extracted vocabulary term in context."""
    # Preserve sentence punctuation (?, ., !, ;) while applying the same case/dash/apostrophe normalisation.
    punct_preserved = re.sub(r"[\u2018\u2019\u201A\u201B\u2032`]", "'", original_text.lower())
    punct_preserved = re.sub(r"[\-\u2010\u2011\u2012\u2013\u2014]", " ", punct_preserved)
    punct_preserved = re.sub(r"\s+", " ", punct_preserved).strip()

    # Recompute normalized text (same as vocabulary_extractor.normalize_text) to locate clause cleanly.
    normalized = normalize_text(original_text)
    clauses = _split_into_clauses(punct_preserved)
    # Because punctuation doesn't change letter/digit offsets within the matched phrase,
    # find the clause containing the matched phrase closest to match.start_char.
    target_clause: ClauseSpan | None = None
    best_dist = float("inf")
    phrase_pattern = re.compile(r"\b" + re.escape(match.matched_phrase) + r"\b")
    for clause in clauses:
        for pm in phrase_pattern.finditer(clause.text):
            abs_pos = clause.start_char + pm.start()
            dist = abs(abs_pos - match.start_char)
            if dist < best_dist:
                best_dist = dist
                target_clause = clause

    if target_clause is None:
        target_clause = ClauseSpan(
            text=normalized,
            start_char=0,
            end_char=len(normalized),
            ends_with_question=punct_preserved.endswith("?"),
        )

    clause_text = target_clause.text.strip()
    stripped_clause = _LEADING_FILLER_RE.sub("", clause_text).strip()

    # 1. Question detection (punctuation + interrogative syntax + embedded question cues).
    is_question = (
        target_clause.ends_with_question
        or bool(_QUESTION_START_RE.search(stripped_clause))
        or bool(_EMBEDDED_QUESTION_RE.search(clause_text))
    )
    if is_question:
        return TermContextAnalysis(
            concept_id=match.concept_id,
            matched_phrase=match.matched_phrase,
            clause_text=clause_text,
            speech_act="question",
            is_adoption_eligible=False,
            is_introduction_eligible=False,
            reason="Question containing vocabulary term does not count as adoption.",
            clarification_response=_build_clarification(match.concept_id, "question"),
        )

    # 2. Explicit refusal / negative comprehension / negation token detection.
    if _NEGATION_PHRASE_RE.search(clause_text):
        return TermContextAnalysis(
            concept_id=match.concept_id,
            matched_phrase=match.matched_phrase,
            clause_text=clause_text,
            speech_act="negation",
            is_adoption_eligible=False,
            is_introduction_eligible=False,
            reason="Negative comprehension or refusal statement does not count as adoption.",
            clarification_response=_build_clarification(match.concept_id, "negation"),
        )

    # Check negation tokens in the clause (conservative: negative statements do not adopt).
    # Allow explicit "no problem, let's use ..." only if no other negation exists after "no problem".
    clause_for_neg = re.sub(r"\bno problem\b[,\s]*", "", clause_text, flags=re.IGNORECASE)
    if _NEGATION_TOKEN_RE.search(clause_for_neg):
        return TermContextAnalysis(
            concept_id=match.concept_id,
            matched_phrase=match.matched_phrase,
            clause_text=clause_text,
            speech_act="negation",
            is_adoption_eligible=False,
            is_introduction_eligible=False,
            reason="Negative statement containing vocabulary term does not count as adoption.",
            clarification_response=_build_clarification(match.concept_id, "negation"),
        )

    # 3. Uncertainty / confusion markers.
    if _UNCERTAINTY_RE.search(clause_text):
        return TermContextAnalysis(
            concept_id=match.concept_id,
            matched_phrase=match.matched_phrase,
            clause_text=clause_text,
            speech_act="uncertainty",
            is_adoption_eligible=False,
            is_introduction_eligible=False,
            reason="Uncertainty/confusion statement does not count as adoption.",
            clarification_response=_build_clarification(match.concept_id, "uncertainty"),
        )

    # 4. Explicit adoption phrases ("I understand numerator", "I will use numerator", "Yes, let's use numerator").
    if _EXPLICIT_ADOPTION_RE.search(clause_text):
        return TermContextAnalysis(
            concept_id=match.concept_id,
            matched_phrase=match.matched_phrase,
            clause_text=clause_text,
            speech_act="explicit_adoption",
            is_adoption_eligible=True,
            is_introduction_eligible=True,
            reason="Explicit adoption cue detected in non-negated declarative clause.",
            clarification_response=None,
        )

    # 5. Affirmative usage (declarative, non-question, non-negated).
    return TermContextAnalysis(
        concept_id=match.concept_id,
        matched_phrase=match.matched_phrase,
        clause_text=clause_text,
        speech_act="affirmative_use",
        is_adoption_eligible=True,
        is_introduction_eligible=True,
        reason="Affirmative declarative usage of vocabulary term.",
        clarification_response=None,
    )
