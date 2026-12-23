"""Live multi-party Lexical Alignment (LA) calculation engine.

Computes speaker-dependent alignment metrics across ALL speakers in a session,
regardless of addressee and across non-adjacent turns:
- IE_S  = (# shared expressions initiated by S) / (# shared expressions)
- EsE_S = (# shared expressions established by S) / (# shared expressions)
- ER_S  = (# tokens from S in new or existing shared expr.) / (# tokens from S)
- EE_S  = (# tokens from S used to establish new shared expr.) / (# tokens from S)
- Vocabulary Overlap = |∩ Tokens_Si| / |∪ Tokens_Si|
- Optional stopword exclusion (`exclude_stopwords=True`) for content-word focus.
- Explicit broadcast (`addressee_id == "all"`) vs directed pair-wise tracking.
- Turn-by-turn cumulative `timeline` for interactive trend charts.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "am",
        "do", "does", "did", "done", "have", "has", "had", "will", "would", "shall",
        "should", "can", "could", "may", "might", "must", "to", "of", "in", "on",
        "at", "for", "with", "by", "from", "into", "about", "as", "it", "its", "this",
        "that", "these", "those", "i", "me", "my", "we", "us", "our", "you", "your",
        "he", "him", "his", "she", "her", "they", "them", "their", "and", "or", "but",
        "if", "so", "than", "then", "not", "no", "yes", "ok", "okay", "here", "there",
        "what", "which", "who", "how", "when", "where", "why", "very", "just", "also",
        "it's", "that's", "i'm", "we're", "you're", "don't", "didn't", "doesn't",
    }
)


@dataclass(frozen=True)
class UtteranceRecord:
    turn_index: int
    speaker_id: str
    speaker_role: str  # "human" | "robot"
    text: str
    addressee_id: str = "all"


@dataclass(frozen=True)
class SharedExpressionOccurrence:
    turn_index: int
    speaker_id: str
    addressee_id: str
    start_token: int
    end_token: int
    role_in_expr: str  # "initiator" | "participant" | "establisher" | "repetition"


@dataclass(frozen=True)
class SharedExpression:
    expression: str
    tokens: tuple[str, ...]
    length: int
    initiated_by: str
    initiated_turn: int
    established_by: str
    established_turn: int
    in_pairwise_intersection: bool | None  # None when no directed pair-wise turns exist
    occurrences: tuple[SharedExpressionOccurrence, ...]

    def to_dict(self) -> dict:
        return {
            "expression": self.expression,
            "length": self.length,
            "initiated_by": self.initiated_by,
            "initiated_turn": self.initiated_turn,
            "established_by": self.established_by,
            "established_turn": self.established_turn,
            "in_pairwise_intersection": self.in_pairwise_intersection,
            "occurrence_count": len(self.occurrences),
            "occurrences": [
                {
                    "turn_index": o.turn_index,
                    "speaker_id": o.speaker_id,
                    "addressee_id": o.addressee_id,
                    "role_in_expr": o.role_in_expr,
                }
                for o in self.occurrences
            ],
        }


def tokenize_utterance(text: str, exclude_stopwords: bool = False) -> list[str]:
    """Lowercase and tokenize utterance into surface word tokens."""
    normalized = re.sub(r"[\u2018\u2019`]", "'", text.lower())
    normalized = re.sub(r"[\-\u2013\u2014]", " ", normalized)
    tokens = _TOKEN_RE.findall(normalized)
    if exclude_stopwords:
        return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return tokens


def _find_all_subarrays(haystack: list[str], needle: tuple[str, ...]) -> list[tuple[int, int]]:
    n = len(needle)
    h = len(haystack)
    if n == 0 or n > h:
        return []
    return [
        (i, i + n)
        for i in range(h - n + 1)
        if tuple(haystack[i : i + n]) == needle
    ]


def _extract_maximal_shared_expressions(
    tokenized_utterances: list[tuple[UtteranceRecord, list[str]]],
    required_speakers: set[str],
    max_ngram: int = 8,
) -> list[tuple[str, ...]]:
    if len(required_speakers) < 2:
        return []

    ngram_speakers: dict[tuple[str, ...], set[str]] = defaultdict(set)
    ngram_utterance_spans: dict[tuple[str, ...], list[tuple[int, int, int]]] = defaultdict(list)

    for u_idx, (utt, toks) in enumerate(tokenized_utterances):
        if utt.speaker_id not in required_speakers:
            continue
        tlen = len(toks)
        limit = min(max_ngram, tlen)
        for length in range(1, limit + 1):
            for start in range(tlen - length + 1):
                gram = tuple(toks[start : start + length])
                ngram_speakers[gram].add(utt.speaker_id)
                ngram_utterance_spans[gram].append((u_idx, start, start + length))

    shared_set: set[tuple[str, ...]] = {
        gram for gram, spks in ngram_speakers.items() if required_speakers.issubset(spks)
    }
    if not shared_set:
        return []

    occupied_by_longer: dict[int, set[int]] = defaultdict(set)
    maximal: list[tuple[str, ...]] = []

    for gram in sorted(shared_set, key=lambda g: (-len(g), g)):
        spans = ngram_utterance_spans[gram]
        has_free_occurrence = any(
            any(pos not in occupied_by_longer[u_idx] for pos in range(s, e))
            for u_idx, s, e in spans
        )
        if has_free_occurrence:
            maximal.append(gram)
            for u_idx, s, e in spans:
                occupied_by_longer[u_idx].update(range(s, e))

    maximal.sort(key=lambda g: (-len(g), g))
    return maximal


def _in_pairwise_intersection(
    gram: tuple[str, ...],
    tokenized_utterances: list[tuple[UtteranceRecord, list[str]]],
    speakers: list[str],
) -> bool:
    if len(speakers) < 2:
        return False

    pair_speaker_coverage: dict[frozenset[str], set[str]] = {}
    for i in range(len(speakers)):
        for j in range(i + 1, len(speakers)):
            pair_speaker_coverage[frozenset({speakers[i], speakers[j]})] = set()

    for utt, toks in tokenized_utterances:
        if utt.addressee_id == "all" or utt.addressee_id == utt.speaker_id:
            continue
        pair_key = frozenset({utt.speaker_id, utt.addressee_id})
        if pair_key not in pair_speaker_coverage:
            continue
        if _find_all_subarrays(toks, gram):
            pair_speaker_coverage[pair_key].add(utt.speaker_id)

    return all(
        pair_key.issubset(covered)
        for pair_key, covered in pair_speaker_coverage.items()
    )


def _compute_core_metrics(
    utterances: list[UtteranceRecord],
    unique_participants: list[str],
    robot_id: str,
    exclude_stopwords: bool,
) -> dict:
    human_ids = [pid for pid in unique_participants if pid != robot_id]
    required_set = set(unique_participants)

    tokenized: list[tuple[UtteranceRecord, list[str]]] = [
        (u, tokenize_utterance(u.text, exclude_stopwords=exclude_stopwords))
        for u in utterances
    ]

    broadcast_turn_count = sum(1 for u, _ in tokenized if u.addressee_id == "all")
    directed_turn_count = len(tokenized) - broadcast_turn_count
    pairwise_applicable = directed_turn_count >= 2

    speaker_token_counts: dict[str, int] = {pid: 0 for pid in unique_participants}
    speaker_vocab: dict[str, set[str]] = {pid: set() for pid in unique_participants}
    for utt, toks in tokenized:
        if utt.speaker_id in speaker_token_counts:
            speaker_token_counts[utt.speaker_id] += len(toks)
            speaker_vocab[utt.speaker_id].update(toks)

    if unique_participants and all(len(speaker_vocab[p]) > 0 for p in unique_participants):
        vocab_inter = set.intersection(*(speaker_vocab[p] for p in unique_participants))
        vocab_union = set.union(*(speaker_vocab[p] for p in unique_participants))
        vocabulary_overlap = len(vocab_inter) / len(vocab_union) if vocab_union else 0.0
    else:
        vocab_inter = set()
        vocab_union = set().union(*speaker_vocab.values()) if speaker_vocab else set()
        vocabulary_overlap = 0.0

    maximal_grams = _extract_maximal_shared_expressions(tokenized, required_set)

    shared_expressions: list[SharedExpression] = []
    initiated_counts: dict[str, int] = {pid: 0 for pid in unique_participants}
    established_counts: dict[str, int] = {pid: 0 for pid in unique_participants}
    er_token_positions: dict[str, dict[int, set[int]]] = {
        pid: defaultdict(set) for pid in unique_participants
    }
    ee_token_positions: dict[str, dict[int, set[int]]] = {
        pid: defaultdict(set) for pid in unique_participants
    }

    for gram in maximal_grams:
        seen_speakers: set[str] = set()
        initiated_by = ""
        initiated_turn = -1
        established_by = ""
        established_turn = -1
        occurrences: list[SharedExpressionOccurrence] = []

        for u_idx, (utt, toks) in enumerate(tokenized):
            if utt.speaker_id not in required_set:
                continue
            spans = _find_all_subarrays(toks, gram)
            if not spans:
                continue
            for s, e in spans:
                if not initiated_by:
                    role = "initiator"
                    initiated_by = utt.speaker_id
                    initiated_turn = utt.turn_index
                    seen_speakers.add(utt.speaker_id)
                elif utt.speaker_id not in seen_speakers:
                    seen_speakers.add(utt.speaker_id)
                    if seen_speakers == required_set and not established_by:
                        role = "establisher"
                        established_by = utt.speaker_id
                        established_turn = utt.turn_index
                    else:
                        role = "participant"
                else:
                    role = "repetition"

                occurrences.append(
                    SharedExpressionOccurrence(
                        turn_index=utt.turn_index,
                        speaker_id=utt.speaker_id,
                        addressee_id=utt.addressee_id,
                        start_token=s,
                        end_token=e,
                        role_in_expr=role,
                    )
                )
                er_token_positions[utt.speaker_id][u_idx].update(range(s, e))
                if role == "establisher":
                    ee_token_positions[utt.speaker_id][u_idx].update(range(s, e))

        if initiated_by and established_by:
            initiated_counts[initiated_by] += 1
            established_counts[established_by] += 1
            in_pw: bool | None = (
                _in_pairwise_intersection(gram, tokenized, unique_participants)
                if pairwise_applicable
                else None
            )
            shared_expressions.append(
                SharedExpression(
                    expression=" ".join(gram),
                    tokens=gram,
                    length=len(gram),
                    initiated_by=initiated_by,
                    initiated_turn=initiated_turn,
                    established_by=established_by,
                    established_turn=established_turn,
                    in_pairwise_intersection=in_pw,
                    occurrences=tuple(occurrences),
                )
            )

    total_expr = len(shared_expressions)

    def _metrics_for_group(label: str, members: list[str]) -> dict:
        tok_total = sum(speaker_token_counts.get(m, 0) for m in members)
        init_sum = sum(initiated_counts.get(m, 0) for m in members)
        est_sum = sum(established_counts.get(m, 0) for m in members)
        er_tok = sum(
            len(pos_set)
            for m in members
            for pos_set in er_token_positions.get(m, {}).values()
        )
        ee_tok = sum(
            len(pos_set)
            for m in members
            for pos_set in ee_token_positions.get(m, {}).values()
        )
        return {
            "id": label,
            "members": members,
            "token_count": tok_total,
            "initiated_count": init_sum,
            "established_count": est_sum,
            "IE": round(init_sum / total_expr, 3) if total_expr else 0.0,
            "EsE": round(est_sum / total_expr, 3) if total_expr else 0.0,
            "ER": round(er_tok / tok_total, 3) if tok_total else 0.0,
            "EE": round(ee_tok / tok_total, 3) if tok_total else 0.0,
        }

    per_speaker = {pid: _metrics_for_group(pid, [pid]) for pid in unique_participants}
    students_group = _metrics_for_group("students", human_ids)
    robot_group = _metrics_for_group(robot_id, [robot_id] if robot_id in required_set else [])

    pw_exprs = [se for se in shared_expressions if se.in_pairwise_intersection is True]
    mp_avg_words = (
        round(sum(se.length for se in shared_expressions) / len(shared_expressions), 2)
        if shared_expressions
        else 0.0
    )
    pw_avg_words = (
        round(sum(se.length for se in pw_exprs) / len(pw_exprs), 2)
        if (pairwise_applicable and pw_exprs)
        else 0.0
    )
    mp_max_words = max((se.length for se in shared_expressions), default=0)
    pw_max_words = max((se.length for se in pw_exprs), default=0) if pairwise_applicable else 0

    shared_expressions.sort(key=lambda se: (-se.length, se.established_turn, se.expression))

    return {
        "total_shared_expressions": total_expr,
        "required_speakers": unique_participants,
        "exclude_stopwords": exclude_stopwords,
        "broadcast_turn_count": broadcast_turn_count,
        "directed_turn_count": directed_turn_count,
        "pairwise_applicable": pairwise_applicable,
        "vocabulary_overlap": round(vocabulary_overlap, 3),
        "vocab_intersection_count": len(vocab_inter),
        "vocab_union_count": len(vocab_union),
        "robot_metrics": robot_group,
        "students_metrics": students_group,
        "per_speaker": per_speaker,
        "shared_expressions": [se.to_dict() for se in shared_expressions],
        "comparison_vs_pairwise": {
            "applicable": pairwise_applicable,
            "multiparty": {
                "count": total_expr,
                "avg_words": mp_avg_words,
                "max_words": mp_max_words,
            },
            "pairwise_intersection": {
                "count": len(pw_exprs) if pairwise_applicable else None,
                "avg_words": pw_avg_words if pairwise_applicable else None,
                "max_words": pw_max_words if pairwise_applicable else None,
            },
        },
    }


def compute_multiparty_la(
    utterances: list[UtteranceRecord],
    participant_ids: list[str],
    robot_id: str = "robot",
    exclude_stopwords: bool = False,
    include_timeline: bool = True,
) -> dict:
    """Compute live multi-party LA metrics plus optional turn-by-turn cumulative timeline."""
    unique_participants = list(dict.fromkeys(participant_ids))
    result = _compute_core_metrics(
        utterances=utterances,
        unique_participants=unique_participants,
        robot_id=robot_id,
        exclude_stopwords=exclude_stopwords,
    )

    timeline: list[dict] = []
    if include_timeline and utterances:
        # Cap timeline snapshots to last 40 turns to keep API payloads crisp on very long sessions.
        start_idx = max(0, len(utterances) - 40)
        for end in range(start_idx + 1, len(utterances) + 1):
            snap = _compute_core_metrics(
                utterances=utterances[:end],
                unique_participants=unique_participants,
                robot_id=robot_id,
                exclude_stopwords=exclude_stopwords,
            )
            timeline.append(
                {
                    "turn": utterances[end - 1].turn_index,
                    "speaker_id": utterances[end - 1].speaker_id,
                    "shared_expr_count": snap["total_shared_expressions"],
                    "IE_robot": snap["robot_metrics"]["IE"],
                    "EsE_robot": snap["robot_metrics"]["EsE"],
                    "ER_robot": snap["robot_metrics"]["ER"],
                    "EE_robot": snap["robot_metrics"]["EE"],
                    "ER_students": snap["students_metrics"]["ER"],
                    "EE_students": snap["students_metrics"]["EE"],
                    "vocab_overlap": snap["vocabulary_overlap"],
                }
            )
    result["timeline"] = timeline
    return result
