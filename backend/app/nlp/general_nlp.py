"""Subject-independent dynamic concept, phrase, and definition extraction.

Works across ANY domain (science, economics, literature, coding, music, history,
everyday life, or brand-new unfamiliar terms) WITHOUT depending on a fixed
glossary as the main source of knowledge.

Runs AFTER optional glossary longest-phrase-first matching so occupied token
spans never double-extract overlapping phrases.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.app.nlp.vocabulary_extractor import (
    ExtractedMatch,
    normalize_text,
    tokenize_with_spans,
)

# High-frequency general words / conversational filler that should NOT become concepts on their own.
_NON_CONCEPT_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "am",
        "do", "does", "did", "done", "doing", "have", "has", "had", "having",
        "will", "would", "shall", "should", "can", "could", "may", "might", "must",
        "i", "me", "my", "mine", "we", "us", "our", "ours", "you", "your", "yours",
        "he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their",
        "this", "that", "these", "those", "here", "there", "where", "when", "what",
        "which", "who", "whom", "whose", "why", "how", "whether", "if",
        "in", "on", "at", "to", "of", "for", "with", "by", "from", "into", "onto",
        "about", "over", "under", "above", "below", "between", "through", "during",
        "before", "after", "near", "around", "against", "without", "within",
        "and", "or", "but", "nor", "so", "yet", "because", "although", "though",
        "however", "whereas", "while", "since", "until", "unless",
        "yes", "no", "not", "never", "neither", "maybe", "perhaps", "okay", "ok",
        "yeah", "yep", "nope", "sure", "well", "oh", "ah", "um", "uh", "hmm", "hey",
        "hi", "hello", "bye", "thanks", "thank", "please", "sorry", "wait", "excuse",
        "really", "very", "quite", "just", "only", "also", "even", "still", "already",
        "always", "often", "sometimes", "usually", "basically", "actually", "literally",
        "totally", "completely", "especially", "mostly", "simply", "clearly",
        "some", "any", "all", "both", "each", "every", "few", "many", "much", "more",
        "most", "less", "least", "other", "another", "such", "same", "different",
        "good", "bad", "nice", "great", "cool", "fun", "easy", "hard", "difficult",
        "big", "bigger", "small", "smaller", "large", "larger", "little", "tiny",
        "new", "old", "young", "long", "short", "high", "higher", "low", "lower",
        "top", "bottom", "left", "right", "first", "second", "third", "last", "next",
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "thing", "things", "stuff", "something", "anything", "nothing", "everything",
        "someone", "anyone", "everyone", "nobody", "people", "person", "friend",
        "friends", "student", "students", "child", "children", "kid", "kids", "teacher",
        "robot", "buddy", "team", "group", "room", "class", "school",
        "part", "parts", "piece", "pieces", "number", "numbers", "word", "words",
        "term", "terms", "idea", "ideas", "way", "ways", "time", "times", "line",
        "kind", "type", "sort", "form", "example", "question", "answer", "story",
        "use", "using", "used", "make", "makes", "making", "made", "get", "gets",
        "got", "getting", "give", "gives", "given", "take", "takes", "taken", "flip",
        "put", "keep", "let", "lets", "let's", "call", "called", "calling", "known",
        "say", "says", "said", "saying", "tell", "tells", "told", "ask", "asking",
        "mean", "means", "meant", "meaning", "refer", "refers", "think", "thinks",
        "thought", "know", "knows", "knew", "understand", "understood", "agree",
        "agreed", "disagree", "confused", "unsure", "forget", "forgot", "remember",
        "explain", "help", "learn", "learning", "try", "trying", "like", "love",
        "want", "wants", "need", "needs", "feel", "feels", "seem", "seems", "sound",
        "sounds", "look", "looks", "work", "works", "happen", "happens", "start",
        "stop", "show", "shows", "turn", "turns", "move", "moves", "read", "write",
        "talk", "talking", "speak", "watch", "see", "seen", "hear", "heard",
        "don't", "doesn't", "didn't", "can't", "cannot", "couldn't", "won't",
        "wouldn't", "shouldn't", "isn't", "aren't", "wasn't", "weren't", "haven't",
        "hasn't", "hadn't", "it's", "that's", "there's", "i'm", "we're", "you're",
        "they're", "i'll", "we'll", "you'll", "i've", "we've", "i'd", "we'd",
        "later", "now", "today", "tomorrow", "yesterday", "again", "already", "together",
        "maybe", "because", "before", "after", "when", "then", "than", "into",
        "problem", "okay", "sense", "heard", "before", "about", "going", "called",
        "above", "below", "between", "inside", "outside", "smaller", "bigger",
        "larger", "greater", "equal", "value", "size", "amount", "place",
        # Common general verbs & adverbs (prevent subject+verb glue like "metaphor compares")
        "compare", "compares", "compared", "comparing", "control", "controls", "controlled",
        "store", "stores", "stored", "affect", "affects", "affected", "cause", "causes",
        "caused", "create", "creates", "created", "produce", "produces", "produced",
        "convert", "converts", "converted", "converting", "absorb", "absorbs", "absorbed",
        "release", "releases", "released", "build", "builds", "built", "form", "forms",
        "formed", "hold", "holds", "held", "bring", "brings", "brought", "send", "sends",
        "sent", "feed", "feeds", "fed", "grow", "grows", "grew", "live", "lives", "lived",
        "flow", "flows", "flowed", "fall", "falls", "fell", "pull", "pulls", "pulled",
        "push", "pushes", "pushed", "rise", "rises", "drop", "drops", "connect", "connects",
        "connected", "separate", "separates", "combine", "combines", "divide", "divides",
        "measure", "measures", "count", "counts", "filter", "filters", "check", "checks",
        "run", "runs", "play", "plays", "cut", "cuts", "mix", "mixes", "add", "adds",
        "remove", "removes", "reduce", "reduces", "increase", "increases", "decrease",
        "decreases", "learns", "learned", "change", "changes", "changed", "shift", "shifts",
        "shifted", "travel", "travels", "carry", "carries", "reach", "reaches", "stay", "stays",
        "directly", "indirectly", "quickly", "slowly", "easily", "mainly", "naturally",
        "normally", "suddenly", "gradually", "constantly", "continuously", "properly",
        "different", "similar", "common", "general", "simple", "complex", "important",
        "special", "possible", "famous", "popular", "modern", "ancient", "certain",
        "likely", "able", "ready", "alive", "alone", "whole", "entire", "total",
    }
)

# Explicit multi-word or single-word framing patterns across ALL domains.
_EXPLICIT_TERM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:is called|are called|we call it|call this|call it|known as|named)\s+(?:a|an|the)?\s*([a-z][a-z0-9'\-]*(?:\s+[a-z][a-z0-9'\-]*){0,2}?)(?=[.,!?;]|(?:\s+(?:is|are|was|were|because|when|which|that|in|on|at|for|to|and|or|but|as))|$)", re.IGNORECASE),
    re.compile(r"\b(?:i understand|now i understand|i get|got|i will use|i'll use|i am going to use|i'm going to use|let's use|lets use|agree to use|we should use|we can use|explain|what is|what are|what does)\s+(?:a|an|the)?\s*([a-z][a-z0-9'\-]*(?:\s+[a-z][a-z0-9'\-]*){0,2}?)(?=[.,!?;]|(?:\s+(?:mean|is|are|work|works|because|when|which|that|in|on|at|for|to|and|or|but))|$)", re.IGNORECASE),
    re.compile(r"\b(?:not sure about|confused about|don't understand|do not understand|don't know|do not know|won't use|will not use|don't agree to use|do not agree to use)\s+(?:a|an|the)?\s*([a-z][a-z0-9'\-]*(?:\s+[a-z][a-z0-9'\-]*){0,2}?)(?=[.,!?;]|(?:\s+(?:because|when|which|that|in|on|at|for|to|and|or|but))|$)", re.IGNORECASE),
    re.compile(r"\b(?:a|an|the)?\s*([a-z][a-z0-9'\-]*(?:\s+[a-z][a-z0-9'\-]*){0,2})\s+(?:is|are|means|refers to)\s+(?:a|an|the|when|how|something|making|turning|converting|comparing|using|what)\b", re.IGNORECASE),
)

_DEFINITION_PAIR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # "Photosynthesis is the process where plants turn sunlight into food"
    ("term_first", re.compile(r"^\s*(?:a|an|the)?\s*([a-z][a-z0-9'\-\s]{1,36}?)\s+(?:is|are|means|refers to)\s+(.+?)\s*[.!]?\s*$", re.IGNORECASE)),
    # "Plants turning sunlight into food is called photosynthesis"
    ("def_first", re.compile(r"^\s*(.+?)\s+(?:is called|are called|is known as|we call (?:it|that|this))\s+(?:a|an|the)?\s*([a-z][a-z0-9'\-\s]{1,36}?)\s*[.!]?\s*$", re.IGNORECASE)),
)


@dataclass(frozen=True)
class DynamicConceptMatch:
    concept_id: str
    standard_term: str
    matched_phrase: str
    start_token: int
    end_token: int
    start_char: int
    end_char: int
    source: str  # "dynamic" | "session_known"
    definition_text: str | None = None


@dataclass(frozen=True)
class DefinitionPair:
    term: str
    description: str


def slugify_concept_id(phrase: str) -> str:
    """Turn any general-domain phrase into a stable concept ID."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", normalize_text(phrase)).strip("_")
    return cleaned or "concept"


def _is_valid_dynamic_phrase(phrase: str) -> bool:
    tokens = [t.text for t in tokenize_with_spans(normalize_text(phrase))]
    if not tokens or len(tokens) > 3:
        return False
    # At least one substantive non-stopword token.
    substantive = [t for t in tokens if t not in _NON_CONCEPT_WORDS and len(t) >= 3]
    if not substantive:
        return False
    # Edge tokens cannot be stopwords or pure digits.
    if tokens[0] in _NON_CONCEPT_WORDS or tokens[-1] in _NON_CONCEPT_WORDS:
        return False
    if all(t.isdigit() for t in tokens):
        return False
    return True


def extract_definition_pairs(text: str) -> list[DefinitionPair]:
    """Detect natural-language concept definitions in any domain."""
    pairs: list[DefinitionPair] = []
    for sentence in re.split(r"[.!?;]+", text):
        sent = sentence.strip()
        if not sent or sent.endswith("?"):
            continue
        for kind, pat in _DEFINITION_PAIR_PATTERNS:
            m = pat.match(sent)
            if not m:
                continue
            if kind == "term_first":
                raw_term, raw_desc = m.group(1).strip(), m.group(2).strip()
            else:
                raw_desc, raw_term = m.group(1).strip(), m.group(2).strip()
            if _is_valid_dynamic_phrase(raw_term) and len(raw_desc.split()) >= 2:
                pairs.append(
                    DefinitionPair(
                        term=normalize_text(raw_term),
                        description=raw_desc,
                    )
                )
                break
    return pairs


def extract_dynamic_concepts(
    text: str,
    occupied_tokens: set[int],
    known_session_phrases: dict[str, tuple[str, str]] | None = None,
    min_standalone_len: int = 7,
) -> list[DynamicConceptMatch]:
    """Extract non-overlapping general-purpose concepts from uncovered token spans.

    Order of precedence (longest-phrase-first inside each tier):
    1. Concepts already introduced/discovered earlier in this session (`known_session_phrases`).
    2. Explicit framed concepts ("is called X", "I understand X", "X is ...", etc.).
    3. Multi-word noun-like content spans & substantive standalone terms (len >= 7).

    `known_session_phrases` maps normalized_phrase -> (concept_id, standard_term).
    """
    normalized = normalize_text(text)
    if not normalized:
        return []

    tokens = tokenize_with_spans(normalized)
    if not tokens:
        return []

    token_texts = tuple(t.text for t in tokens)
    num_tokens = len(token_texts)
    claimed = set(occupied_tokens)
    results: list[DynamicConceptMatch] = []

    def _span_free(start_idx: int, end_idx: int) -> bool:
        return all(pos not in claimed for pos in range(start_idx, end_idx))

    def _find_phrase_span(phrase: str) -> tuple[int, int] | None:
        p_tokens = tuple(t.text for t in tokenize_with_spans(normalize_text(phrase)))
        if not p_tokens or len(p_tokens) > num_tokens:
            return None
        plen = len(p_tokens)
        for s in range(num_tokens - plen + 1):
            e = s + plen
            if _span_free(s, e) and token_texts[s:e] == p_tokens:
                return s, e
        return None

    # 1. Previously learned dynamic concepts in this session (longest-phrase-first).
    if known_session_phrases:
        sorted_known = sorted(
            known_session_phrases.items(),
            key=lambda kv: (-len(kv[0].split()), -len(kv[0]), kv[0]),
        )
        for phrase, (cid, std_term) in sorted_known:
            p_tokens = tuple(t.text for t in tokenize_with_spans(normalize_text(phrase)))
            plen = len(p_tokens)
            if plen == 0 or plen > num_tokens:
                continue
            for s in range(num_tokens - plen + 1):
                e = s + plen
                if _span_free(s, e) and token_texts[s:e] == p_tokens:
                    results.append(
                        DynamicConceptMatch(
                            concept_id=cid,
                            standard_term=std_term,
                            matched_phrase=normalize_text(phrase),
                            start_token=s,
                            end_token=e,
                            start_char=tokens[s].start_char,
                            end_char=tokens[e - 1].end_char,
                            source="session_known",
                        )
                    )
                    claimed.update(range(s, e))

    # Build definition lookup from sentence framing.
    def_pairs = extract_definition_pairs(text)
    def_map = {dp.term: dp.description for dp in def_pairs}

    # 2. Explicit framing patterns (works for ANY word length, including short terms like "zorb", "rna", "gdp").
    candidate_phrases: list[str] = []
    for dp in def_pairs:
        candidate_phrases.append(dp.term)

    for pat in _EXPLICIT_TERM_PATTERNS:
        for m in pat.finditer(text):
            raw = normalize_text(m.group(1))
            if _is_valid_dynamic_phrase(raw):
                candidate_phrases.append(raw)

    # Try longest framed candidate phrases first.
    seen_cands: set[str] = set()
    for phrase in sorted(candidate_phrases, key=lambda p: (-len(p.split()), -len(p), p)):
        if phrase in seen_cands:
            continue
        seen_cands.add(phrase)
        span = _find_phrase_span(phrase)
        if span is None:
            continue
        s, e = span
        cid = slugify_concept_id(phrase)
        results.append(
            DynamicConceptMatch(
                concept_id=cid,
                standard_term=phrase,
                matched_phrase=phrase,
                start_token=s,
                end_token=e,
                start_char=tokens[s].start_char,
                end_char=tokens[e - 1].end_char,
                source="dynamic",
                definition_text=def_map.get(phrase),
            )
        )
        claimed.update(range(s, e))

    # If the utterance already defines a term ("X is Y" / "Y is called X"), avoid extracting
    # noisy supporting words from inside the definition body as separate competing concepts.
    if def_pairs:
        results.sort(key=lambda m: (m.start_token, m.end_token))
        return results

    # 3. Uncovered contiguous multi-word concept phrases (2-3 non-stopword tokens)
    #    e.g., "neural network", "plate tectonics", "compound interest", "water cycle".
    for win in (3, 2):
        for s in range(num_tokens - win + 1):
            e = s + win
            if not _span_free(s, e):
                continue
            chunk = token_texts[s:e]
            # Allow "X and Y" only for 3-token phrases like "supply and demand" or "cause and effect".
            if win == 3 and chunk[1] == "and":
                if chunk[0] in _NON_CONCEPT_WORDS or chunk[2] in _NON_CONCEPT_WORDS:
                    continue
            elif any(tok in _NON_CONCEPT_WORDS or tok.isdigit() or len(tok) < 3 for tok in chunk):
                continue
            phrase = " ".join(chunk)
            cid = slugify_concept_id(phrase)
            results.append(
                DynamicConceptMatch(
                    concept_id=cid,
                    standard_term=phrase,
                    matched_phrase=phrase,
                    start_token=s,
                    end_token=e,
                    start_char=tokens[s].start_char,
                    end_char=tokens[e - 1].end_char,
                    source="dynamic",
                    definition_text=def_map.get(phrase),
                )
            )
            claimed.update(range(s, e))

    # 4. Uncovered substantive standalone single tokens (e.g., "photosynthesis", "metaphor",
    #    "democracy", "algorithm", "chlorophyll", "ecosystem", "gravity").
    for s in range(num_tokens):
        if s in claimed:
            continue
        tok = token_texts[s]
        if tok in _NON_CONCEPT_WORDS or tok.isdigit():
            continue
        if len(tok) >= min_standalone_len:
            cid = slugify_concept_id(tok)
            results.append(
                DynamicConceptMatch(
                    concept_id=cid,
                    standard_term=tok,
                    matched_phrase=tok,
                    start_token=s,
                    end_token=s + 1,
                    start_char=tokens[s].start_char,
                    end_char=tokens[s].end_char,
                    source="dynamic",
                    definition_text=def_map.get(tok),
                )
            )
            claimed.add(s)

    results.sort(key=lambda m: (m.start_token, m.end_token))
    return results


def occupied_tokens_from_glossary(matches: list[ExtractedMatch]) -> set[int]:
    """Return the set of token positions already claimed by glossary matches."""
    occupied: set[int] = set()
    for m in matches:
        occupied.update(range(m.start_token, m.end_token))
    return occupied
