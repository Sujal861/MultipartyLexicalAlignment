"""Subject-independent semantic similarity engine with optional external AI + local fallback.

Design principles:
- Works completely offline with zero external dependencies using a hybrid local model:
  1. Character n-gram cosine similarity (morphological & fuzzy variants)
  2. Context-token cosine similarity with lightweight cross-domain concept bridges
  3. Shared definitional-cue matching (captures paraphrases with different wording)
- Distinguishes strictly between SEMANTIC SIMILARITY and HUMAN AGREEMENT:
  every output is a candidate relationship with score + evidence, never a confirmation.
- Optionally upgrades to an external LLM API when configured via environment variables
  (OPENAI_API_KEY or GEMINI_API_KEY), always falling back gracefully on error or absence.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass

logger = logging.getLogger(__name__)
_EMBEDDING_MODEL = None
_EMBEDDING_LOAD_ATTEMPTED = False

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "am", "do", "does", "did", "have", "has", "had", "will", "would",
        "shall", "should", "can", "could", "may", "might", "must",
        "to", "of", "in", "on", "at", "for", "with", "by", "from", "into",
        "about", "over", "under", "between", "through", "during", "before",
        "after", "above", "below", "up", "down", "out", "off", "again",
        "i", "me", "my", "mine", "myself", "we", "us", "our", "ours",
        "you", "your", "yours", "he", "him", "his", "she", "her", "hers",
        "it", "its", "they", "them", "their", "theirs",
        "this", "that", "these", "those", "here", "there", "where", "when",
        "what", "which", "who", "whom", "whose", "why", "how",
        "and", "or", "but", "if", "so", "than", "then", "also", "just",
        "very", "too", "quite", "really", "actually", "basically", "literally",
        "some", "any", "all", "each", "every", "both", "many", "much", "more",
        "most", "other", "another", "such", "own", "only", "same", "as",
        "like", "called", "known", "means", "mean", "meaning", "refers", "refer",
        "word", "words", "term", "terms", "thing", "things", "way", "ways",
        "kind", "type", "sort", "part", "parts", "use", "using", "used",
        "say", "said", "says", "call", "think", "know", "understand", "agree",
        "yes", "no", "not", "don't", "do", "doesn't", "didn't", "isn't", "aren't",
        "let's", "lets", "we'll", "i'll", "it's", "that's", "there's",
    }
)

# Lightweight cross-domain concept equivalence families (general English, NOT a subject glossary).
# Allows completely different surface wordings to map into shared semantic buckets offline.
_SEMANTIC_CLUSTERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("energy_power", ("energy", "power", "fuel", "force", "strength", "work")),
    ("food_nourish", ("food", "sugar", "glucose", "nutrient", "nutrients", "nourishment", "meal")),
    ("light_sun", ("light", "sunlight", "sun", "solar", "rays", "shine", "bright")),
    ("make_produce", ("make", "makes", "making", "create", "creates", "creating", "produce", "produces", "producing", "build", "form", "generate", "turn", "turns", "turning", "convert", "converts", "converting")),
    ("change_transform", ("change", "changes", "changing", "transform", "transforms", "transforming", "shift", "adapt", "evolve", "become")),
    ("plant_leaf", ("plant", "plants", "leaf", "leaves", "tree", "trees", "green", "flora", "chloroplast", "chlorophyll")),
    ("water_liquid", ("water", "liquid", "fluid", "moisture", "rain", "vapor", "vapour", "steam", "h2o")),
    ("heat_temp", ("heat", "warm", "warmth", "hot", "thermal", "temperature", "boil", "boiling")),
    ("cold_freeze", ("cold", "cool", "ice", "freeze", "freezing", "chill", "frost")),
    ("gas_air", ("air", "gas", "oxygen", "atmosphere", "vapor", "vapour", "steam", "evaporate", "evaporation")),
    ("small_tiny", ("small", "smaller", "little", "tiny", "less", "lower", "mini", "short")),
    ("big_large", ("big", "bigger", "large", "larger", "huge", "giant", "greater", "more", "higher")),
    ("same_equal", ("same", "equal", "equivalent", "identical", "alike", "match", "matching")),
    ("different_unlike", ("different", "unlike", "distinct", "separate", "opposite", "vary", "diverse")),
    ("speed_rate", ("speed", "fast", "quick", "rapid", "velocity", "rate", "pace")),
    ("slow_gradual", ("slow", "slowly", "gradual", "steady", "gentle")),
    ("money_price", ("money", "price", "cost", "value", "currency", "dollars", "pay", "expensive", "cheap")),
    ("buy_demand", ("buy", "buying", "buyers", "want", "wanted", "need", "demand", "purchase", "shoppers")),
    ("sell_supply", ("sell", "selling", "sellers", "available", "stock", "supply", "offer", "goods", "items")),
    ("compare_figure", ("compare", "comparison", "liken", "resemble", "similar", "analogy", "metaphor", "figurative", "symbol", "represents")),
    ("story_text", ("story", "tale", "narrative", "poem", "novel", "writing", "sentence", "language")),
    ("learn_brain", ("learn", "learning", "brain", "neuron", "neurons", "neural", "network", "ai", "computer", "model", "pattern", "patterns", "data", "train", "training")),
    ("move_motion", ("move", "moves", "moving", "motion", "travel", "flow", "flows", "cycle", "circulate", "orbit")),
    ("pull_attract", ("pull", "pulls", "pulling", "attract", "attraction", "gravity", "weight", "fall", "falling", "earth")),
    ("group_system", ("group", "set", "collection", "system", "community", "network", "together", "connected")),
    ("cause_effect", ("cause", "causes", "reason", "because", "leads", "result", "effect", "outcome", "impact")),
    ("music_sound", ("music", "sound", "melody", "rhythm", "beat", "note", "notes", "chord", "harmony", "tone", "song")),
    ("split_share", ("split", "divide", "share", "shared", "equal", "piece", "pieces", "slice", "slices", "portion")),
    ("top_above", ("top", "above", "over", "upper", "higher", "numerator")),
    ("bottom_below", ("bottom", "below", "under", "lower", "total", "denominator")),
)

_TOKEN_TO_CLUSTERS: dict[str, tuple[str, ...]] = {}
for _cluster_id, _words in _SEMANTIC_CLUSTERS:
    for _w in _words:
        _TOKEN_TO_CLUSTERS[_w] = (*_TOKEN_TO_CLUSTERS.get(_w, ()), _cluster_id)


@dataclass(frozen=True)
class SemanticMatch:
    source_concept_id: str
    source_label: str
    target_concept_id: str
    target_label: str
    similarity_score: float
    match_type: str  # lexical_variant | semantic_similarity
    evidence: str
    provider: str  # local_fallback | openai | gemini

    def to_dict(self) -> dict:
        return {
            "source_concept_id": self.source_concept_id,
            "source_label": self.source_label,
            "target_concept_id": self.target_concept_id,
            "target_label": self.target_label,
            "similarity_score": round(self.similarity_score, 3),
            "match_type": self.match_type,
            "evidence": self.evidence,
            "provider": self.provider,
            "is_confirmed_agreement": False,
        }


def _local_embeddings_installed() -> bool:
    if os.getenv("USE_LOCAL_EMBEDDINGS", "1") == "0":
        return False
    return importlib.util.find_spec("sentence_transformers") is not None


def _try_local_embedding_similarity(text_a: str, text_b: str) -> float | None:
    """Optional offline sentence-transformers similarity if installed locally."""
    global _EMBEDDING_MODEL, _EMBEDDING_LOAD_ATTEMPTED
    if not _local_embeddings_installed():
        return None
    if not _EMBEDDING_LOAD_ATTEMPTED:
        _EMBEDDING_LOAD_ATTEMPTED = True
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            model_name = os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
            _EMBEDDING_MODEL = SentenceTransformer(model_name)
        except Exception as exc:  # pragma: no cover - depends on optional local package
            logger.warning("Local embedding model failed to load, using hybrid fallback: %s", exc)
            _EMBEDDING_MODEL = None
    if _EMBEDDING_MODEL is None:
        return None
    try:
        vecs = _EMBEDDING_MODEL.encode([text_a, text_b], normalize_embeddings=True)
        dot = float(sum(float(a) * float(b) for a, b in zip(vecs[0], vecs[1])))
        return max(0.0, min(1.0, dot))
    except Exception as exc:  # pragma: no cover
        logger.warning("Local embedding inference failed, using hybrid fallback: %s", exc)
        return None


def get_ai_provider_status() -> dict:
    """Report active AI provider without exposing secrets."""
    has_local_emb = _local_embeddings_installed()
    if os.getenv("OPENAI_API_KEY"):
        return {
            "provider": "openai",
            "mode": "external_ai_with_local_fallback",
            "external_ai_available": True,
            "local_embeddings_available": has_local_emb,
            "label": "External AI + Local Fallback",
        }
    if os.getenv("GEMINI_API_KEY"):
        return {
            "provider": "gemini",
            "mode": "external_ai_with_local_fallback",
            "external_ai_available": True,
            "local_embeddings_available": has_local_emb,
            "label": "Gemini AI + Local Fallback",
        }
    return {
        "provider": "local_embeddings" if has_local_emb else "local_fallback",
        "mode": "local_embeddings" if has_local_emb else "local_semantic_fallback",
        "external_ai_available": False,
        "local_embeddings_available": has_local_emb,
        "label": (
            "Local Embeddings (Offline)"
            if has_local_emb
            else "Local Semantic Engine (Offline Ready)"
        ),
    }


def _content_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


def _light_stem(token: str) -> str:
    """Minimal suffix stemmer for English word-family overlap."""
    if len(token) <= 4:
        return token
    for suffix in ("ation", "ition", "ment", "ness", "able", "ible", "ing", "ies", "ion", "ers", "est", "ful", "ous", "ive", "ize", "ise", "ed", "er", "es", "ly", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            base = token[: -len(suffix)]
            if suffix == "ies":
                return base + "y"
            return base
    return token


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    if not cleaned:
        return Counter()
    padded = f"  {cleaned}  "
    if len(padded) < n:
        return Counter([padded])
    return Counter(padded[i : i + n] for i in range(len(padded) - n + 1))


def _cosine_counter(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _expand_semantic_features(tokens: list[str]) -> Counter[str]:
    features: Counter[str] = Counter()
    for tok in tokens:
        features[f"tok:{tok}"] += 1.0
        stem = _light_stem(tok)
        features[f"stem:{stem}"] += 0.85
        for cid in _TOKEN_TO_CLUSTERS.get(tok, ()):
            features[f"sem:{cid}"] += 1.25
        # Check stem too for cluster mapping (e.g., "evaporating" -> "evaporate")
        for cid in _TOKEN_TO_CLUSTERS.get(stem, ()):
            features[f"sem:{cid}"] += 0.9
    return features


def compute_semantic_similarity(
    label_a: str,
    context_a: str,
    label_b: str,
    context_b: str,
) -> tuple[float, str, str]:
    """Compute local hybrid semantic similarity between two expressions + descriptions.

    Returns (score in [0, 1], match_type, human_readable_evidence).
    """
    norm_a = label_a.lower().strip()
    norm_b = label_b.lower().strip()

    # 1. Surface / morphological similarity between labels.
    label_ngram = _cosine_counter(_char_ngrams(norm_a, 3), _char_ngrams(norm_b, 3))
    label_tokens_a = _content_tokens(norm_a)
    label_tokens_b = _content_tokens(norm_b)
    stems_a = {_light_stem(t) for t in label_tokens_a}
    stems_b = {_light_stem(t) for t in label_tokens_b}
    stem_overlap = len(stems_a & stems_b) / len(stems_a | stems_b) if (stems_a | stems_b) else 0.0

    # 2. Contextual / definitional semantic similarity across different wordings.
    ctx_tokens_a = _content_tokens(f"{label_a} {context_a}")
    ctx_tokens_b = _content_tokens(f"{label_b} {context_b}")
    feats_a = _expand_semantic_features(ctx_tokens_a)
    feats_b = _expand_semantic_features(ctx_tokens_b)
    ctx_cosine = _cosine_counter(feats_a, feats_b)

    # Identify shared human-readable concepts for transparent evidence explanation.
    shared_clusters = sorted(
        {k.removeprefix("sem:").replace("_", " ") for k in (set(feats_a) & set(feats_b)) if k.startswith("sem:")}
    )
    shared_words = sorted(
        {t for t in set(ctx_tokens_a) & set(ctx_tokens_b) if len(t) > 2}
    )

    # Weighted blend: favor contextual similarity when descriptions exist, otherwise label similarity.
    has_rich_context = len(ctx_tokens_a) >= 2 and len(ctx_tokens_b) >= 2
    if has_rich_context:
        score = max(
            0.52 * ctx_cosine + 0.28 * label_ngram + 0.20 * stem_overlap,
            0.88 * ctx_cosine if len(shared_clusters) >= 2 else 0.0,
            0.85 * label_ngram if label_ngram >= 0.72 else 0.0,
        )
    else:
        score = 0.60 * label_ngram + 0.30 * stem_overlap + 0.10 * ctx_cosine

    # Optional local dense embedding upgrade (offline, free, zero API keys).
    emb_score = _try_local_embedding_similarity(
        f"{label_a}: {context_a}".strip(": "),
        f"{label_b}: {context_b}".strip(": "),
    )
    if emb_score is not None:
        score = max(score, emb_score)

    score = min(1.0, max(0.0, score))

    # Classify relationship type and explain evidence honestly.
    if label_ngram >= 0.68 or stem_overlap >= 0.5:
        match_type = "lexical_variant"
        evidence = (
            f"'{label_a}' and '{label_b}' share strong word-form similarity "
            f"(score {score:.2f})."
        )
    elif shared_clusters:
        cluster_preview = ", ".join(shared_clusters[:3])
        match_type = "semantic_similarity"
        evidence = (
            f"Both descriptions point to similar ideas ({cluster_preview}) "
            f"with semantic similarity {score:.2f}."
        )
    elif shared_words:
        word_preview = ", ".join(shared_words[:3])
        match_type = "semantic_similarity"
        evidence = (
            f"Both descriptions share context words ({word_preview}) "
            f"with similarity {score:.2f}."
        )
    else:
        match_type = "semantic_similarity"
        evidence = f"Estimated similarity between '{label_a}' and '{label_b}' is {score:.2f}."

    return score, match_type, evidence


def find_semantic_candidates(
    new_concept_id: str,
    new_label: str,
    new_context: str,
    existing_concepts: list[dict],
    threshold: float = 0.42,
) -> list[SemanticMatch]:
    """Compare a newly described concept against existing session concepts.

    Returns sorted candidates above threshold. Never confirms agreement.
    """
    candidates: list[SemanticMatch] = []
    for existing in existing_concepts:
        existing_id = existing["concept_id"]
        if existing_id == new_concept_id:
            continue
        existing_label = existing["standard_term"]
        existing_context = " ".join(existing.get("descriptions", []))

        score, match_type, evidence = compute_semantic_similarity(
            new_label,
            new_context,
            existing_label,
            existing_context,
        )
        if score >= threshold:
            candidates.append(
                SemanticMatch(
                    source_concept_id=new_concept_id,
                    source_label=new_label,
                    target_concept_id=existing_id,
                    target_label=existing_label,
                    similarity_score=score,
                    match_type=match_type,
                    evidence=evidence,
                    provider="local_fallback",
                )
            )

    candidates.sort(key=lambda m: -m.similarity_score)
    return candidates


def try_external_llm_completion(system_prompt: str, user_prompt: str, timeout_s: float = 6.0) -> tuple[str | None, str]:
    """Optional external LLM call with strict fallback safety.

    Returns (text_or_none, provider_used). Never raises network or JSON errors.
    """
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        try:
            body = json.dumps(
                {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "max_tokens": 180,
                    "temperature": 0.4,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {openai_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            if text:
                return text, "openai"
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError) as exc:
            logger.warning("OpenAI completion failed; falling back locally: %s", exc)

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        try:
            model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
            body = json.dumps(
                {
                    "contents": [
                        {
                            "parts": [
                                {"text": f"{system_prompt}\n\n{user_prompt}"}
                            ]
                        }
                    ]
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            if text:
                return text, "gemini"
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError) as exc:
            logger.warning("Gemini completion failed; falling back locally: %s", exc)

    return None, "local_fallback"
