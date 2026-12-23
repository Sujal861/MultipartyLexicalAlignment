"""Longest-phrase-first vocabulary extraction using the single glossary source."""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.app.nlp.fraction_glossary import get_all_glossary_entries

_APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u201A\u201B\u2032`]")
_DASH_RE = re.compile(r"[\-\u2010\u2011\u2012\u2013\u2014]")
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")


@dataclass(frozen=True)
class Token:
    text: str
    index: int
    start_char: int
    end_char: int


@dataclass(frozen=True)
class ExtractedMatch:
    concept_id: str
    standard_term: str
    matched_phrase: str
    start_token: int
    end_token: int  # exclusive
    start_char: int
    end_char: int


@dataclass(frozen=True)
class _PhraseCandidate:
    concept_id: str
    standard_term: str
    phrase: str
    tokens: tuple[str, ...]
    char_length: int


def normalize_text(text: str) -> str:
    """Normalise text while keeping consistent token boundaries."""
    normalized = _APOSTROPHE_RE.sub("'", text.lower())
    normalized = _DASH_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def tokenize_with_spans(normalized_text: str) -> list[Token]:
    """Tokenise normalised text into word tokens with character spans."""
    return [
        Token(
            text=match.group(0),
            index=idx,
            start_char=match.start(),
            end_char=match.end(),
        )
        for idx, match in enumerate(_TOKEN_RE.finditer(normalized_text))
    ]


def tokenize(text: str) -> list[str]:
    """Normalise and tokenise text into plain token strings."""
    return [tok.text for tok in tokenize_with_spans(normalize_text(text))]


def _build_candidates() -> tuple[_PhraseCandidate, ...]:
    """Build deduplicated glossary candidates sorted longest-phrase-first."""
    seen: set[tuple[str, tuple[str, ...]]] = set()
    candidates: list[_PhraseCandidate] = []

    for entry in get_all_glossary_entries():
        for raw_expression in entry.all_expressions():
            normalized_phrase = normalize_text(raw_expression)
            phrase_tokens = tuple(tok.text for tok in tokenize_with_spans(normalized_phrase))
            if not phrase_tokens:
                continue
            dedupe_key = (entry.concept_id, phrase_tokens)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            candidates.append(
                _PhraseCandidate(
                    concept_id=entry.concept_id,
                    standard_term=entry.standard_term,
                    phrase=normalized_phrase,
                    tokens=phrase_tokens,
                    char_length=len(normalized_phrase),
                )
            )

    # Sort descending by token count first, then character length, then phrase text for determinism.
    candidates.sort(key=lambda c: (-len(c.tokens), -c.char_length, c.phrase, c.concept_id))
    return tuple(candidates)


_CANDIDATES: tuple[_PhraseCandidate, ...] = _build_candidates()


def extract_vocabulary(text: str) -> list[ExtractedMatch]:
    """Extract non-overlapping glossary expressions using longest-phrase-first matching.

    Steps:
    1. Normalise the input.
    2. Tokenise the text.
    3. Search glossary expressions by descending phrase length.
    4. Match the longest available phrase first on exact token boundaries.
    5. Mark matched token positions as occupied.
    6. Exclude overlapping shorter matches.
    7. Continue searching for other non-overlapping expressions.
    """
    normalized = normalize_text(text)
    if not normalized:
        return []

    tokens = tokenize_with_spans(normalized)
    if not tokens:
        return []

    token_texts = tuple(tok.text for tok in tokens)
    num_tokens = len(token_texts)
    occupied: set[int] = set()
    matches: list[ExtractedMatch] = []

    for candidate in _CANDIDATES:
        phrase_len = len(candidate.tokens)
        if phrase_len > num_tokens:
            continue

        for start_idx in range(num_tokens - phrase_len + 1):
            end_idx = start_idx + phrase_len

            # Skip if any token position is already claimed by a longer/earlier match.
            if any(pos in occupied for pos in range(start_idx, end_idx)):
                continue

            if token_texts[start_idx:end_idx] == candidate.tokens:
                matches.append(
                    ExtractedMatch(
                        concept_id=candidate.concept_id,
                        standard_term=candidate.standard_term,
                        matched_phrase=candidate.phrase,
                        start_token=start_idx,
                        end_token=end_idx,
                        start_char=tokens[start_idx].start_char,
                        end_char=tokens[end_idx - 1].end_char,
                    )
                )
                occupied.update(range(start_idx, end_idx))

    matches.sort(key=lambda m: (m.start_token, m.end_token))
    return matches
