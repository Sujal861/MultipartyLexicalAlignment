"""General-purpose, subject-independent teachable robot responder.

Always generates a helpful, warm, context-aware reply to human learners across
ANY topic — using an external LLM when configured (OPENAI_API_KEY / GEMINI_API_KEY)
and seamlessly falling back to a rich local conversational engine when offline.

Important guarantees:
- Robot replies NEVER grant human introducer, adoption, or agreement credit.
- Robot replies NEVER resolve or create overlapping pending suggestions.
"""

from __future__ import annotations

import re

from backend.app.nlp.fraction_glossary import get_glossary_entry
from backend.app.nlp.semantic_engine import SemanticMatch, try_external_llm_completion

_LOCAL_WORLD_FACTS: dict[str, str] = {
    "photosynthesis": "how green plants use sunlight, water, and carbon dioxide to make food (sugar) and release oxygen.",
    "chlorophyll": "the green pigment in plant leaves that absorbs sunlight for photosynthesis.",
    "gravity": "the force that pulls objects with mass toward each other, like keeping our feet on Earth.",
    "ecosystem": "a community of living things interacting with each other and their non-living environment.",
    "evaporation": "when a liquid warms up and changes into a gas or vapor.",
    "water cycle": "the continuous movement of water through evaporation, condensation, precipitation, and collection.",
    "supply and demand": "how the amount of something available (supply) and how much people want it (demand) affect its price.",
    "inflation": "a general rise in prices over time so each unit of money buys slightly less.",
    "democracy": "a system of government where people participate in choosing leaders or shaping laws.",
    "metaphor": "a figure of speech that compares two different things directly without using 'like' or 'as'.",
    "simile": "a figure of speech that compares two different things using 'like' or 'as'.",
    "algorithm": "a clear, step-by-step set of instructions for solving a problem or finishing a task.",
    "neural network": "a computing model inspired by brain connections that learns patterns from examples.",
    "plate tectonics": "the movement of giant slabs of Earth's crust that shapes mountains, earthquakes, and volcanoes.",
    "compound interest": "earning interest not only on your starting amount, but also on the interest earned before.",
    "climate change": "long-term shifts in global temperatures and weather patterns over time.",
    "electricity": "the flow of electric charge that powers lights, computers, and everyday devices.",
    "solar energy": "energy captured from sunlight and turned into heat or electricity.",
    "friction": "a force that slows things down when two surfaces rub against each other.",
    "atom": "the tiny basic building block of all matter.",
    "molecule": "two or more atoms bonded together, like water (H2O).",
    "dna": "the molecule inside living cells that carries genetic instructions.",
    "black hole": "a region in space where gravity is so strong that nothing, not even light, can escape.",
}

_ROBOT_SYSTEM_PROMPT = (
    "You are a warm, curious, peer-like teachable robot helping two learners collaborate "
    "in a multi-party learning room about ANY subject. Keep replies concise (1-3 friendly "
    "sentences), echo shared terms naturally to support learning, ask clarifying or peer-inviting "
    "questions, and never declare vocabulary confirmed without human agreement."
)

_GREETING_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+|heya|yo+|hola|sup|namaste|good\s+(?:morning|afternoon|evening))\b",
    re.IGNORECASE,
)
_HOW_ARE_YOU_RE = re.compile(
    r"\b(?:how are you|how's it going|how r u|what's up|whats up|you okay|how do you feel)\b",
    re.IGNORECASE,
)
_IDENTITY_RE = re.compile(
    r"\b(?:who are you|what are you|what's your name|what is your name|what can you do|how do you work|how does this work|help me|help us)\b",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(
    r"\b(?:thanks|thank you|thx|appreciate it|good job|well done|nice job|awesome|great job|you're cool|smart robot)\b",
    re.IGNORECASE,
)
_SIMPLE_ACK_RE = re.compile(
    r"^\s*(?:ok|okay|sure|yeah|yep|yup|alright|got it|cool|nice|great|hmm|maybe|i think so|makes sense|sounds good|true|right)[.!?\s]*$",
    re.IGNORECASE,
)


def _lookup_local_explanation(term: str, learner_descriptions: list[str] | None = None) -> str | None:
    norm = term.lower().strip()
    if learner_descriptions:
        latest = learner_descriptions[-1].strip().rstrip(".")
        if len(latest.split()) >= 3 and latest.lower() != norm:
            return f"based on what your group shared, {latest}."
    if norm in _LOCAL_WORLD_FACTS:
        return _LOCAL_WORLD_FACTS[norm]
    slug = norm.replace(" ", "_")
    entry = get_glossary_entry(slug)
    if entry is not None:
        return f"{entry.definition} For example: {entry.example_sentence}"
    return None


def _other_learner_name(speaker_name: str, human_names: list[str] | None) -> str:
    if not human_names:
        return "your partner"
    for name in human_names:
        if name.lower() != speaker_name.lower():
            return name
    return "your partner"


def generate_clarification(
    concept_id: str,
    term: str,
    speech_act: str,
    user_text: str,
    learner_descriptions: list[str] | None = None,
) -> tuple[str, str]:
    """Generate a helpful clarification for a question, negation, or confusion."""
    prompt = (
        f"A learner said: \"{user_text}\"\n"
        f"Focus term: \"{term}\" (speech act: {speech_act}).\n"
        f"Context from group so far: {learner_descriptions or 'None yet'}.\n"
        "Give a clear, friendly explanation and a brief follow-up question inviting the group to confirm."
    )
    ext_text, provider = try_external_llm_completion(_ROBOT_SYSTEM_PROMPT, prompt)
    if ext_text:
        return ext_text, provider

    entry = get_glossary_entry(concept_id)
    if entry is not None:
        if speech_act == "question":
            return (
                f"Great question! A {entry.standard_term} is: {entry.definition} "
                f"Example: {entry.example_sentence}",
                "local_fallback",
            )
        if speech_act == "negation":
            return (
                f"No problem — let's review {entry.standard_term}: {entry.definition} "
                f"Example: {entry.example_sentence}",
                "local_fallback",
            )
        return (
            f"Let's clarify {entry.standard_term}: {entry.definition} "
            f"Example: {entry.example_sentence}",
            "local_fallback",
        )

    explanation = _lookup_local_explanation(term, learner_descriptions)
    if explanation:
        if speech_act == "question":
            return (
                f"Great question! '{term}' is {explanation} "
                f"Does that match how your group wants to use '{term}'?",
                "local_fallback",
            )
        return (
            f"No worries — let's unpack '{term}': {explanation} "
            f"Can another learner share an example of '{term}' in their own words?",
            "local_fallback",
        )

    if speech_act == "question":
        return (
            f"Good question about '{term}'! I'm still learning what your group means by '{term}'. "
            "Could someone describe it in their own words or share an example?",
            "local_fallback",
        )
    return (
        f"Totally okay not to be sure about '{term}' yet! "
        f"Let's figure it out together — how would you explain '{term}' in your own words?",
        "local_fallback",
    )


def generate_semantic_suggestion_prompt(match: SemanticMatch) -> str:
    """Ask learners to explicitly confirm or reject a suspected lexical relationship."""
    pct = int(round(match.similarity_score * 100))
    return (
        f"I noticed '{match.source_label}' and '{match.target_label}' seem closely related "
        f"(estimated similarity: {pct}% — {match.evidence}). "
        "Should our group confirm this shared vocabulary? Please reply 'Yes' or 'No'."
    )


def generate_teachable_followup(
    term: str,
    definition_text: str | None = None,
    is_new_unfamiliar: bool = False,
) -> tuple[str, str]:
    """Curious teachable-robot response when learners introduce a new concept."""
    if is_new_unfamiliar and definition_text:
        prompt = (
            f"A student just taught you a concept: '{term}' means '{definition_text}'. "
            "Respond enthusiastically in 1-2 sentences showing you understood and asking a curious check-in question."
        )
        ext_text, provider = try_external_llm_completion(_ROBOT_SYSTEM_PROMPT, prompt)
        if ext_text:
            return ext_text, provider
        return (
            f"Thanks for teaching me '{term}'! So I understand it as: {definition_text}. "
            f"Can someone else give an example of '{term}'?",
            "local_fallback",
        )
    return (
        f"I'm listening and learning about '{term}'! Can you tell me what makes '{term}' special or give an example?",
        "local_fallback",
    )


def generate_conversational_reply(
    speaker_name: str,
    user_text: str,
    human_names: list[str] | None = None,
    recent_history: list[str] | None = None,
    extracted_terms: list[str] | None = None,
    definition_text: str | None = None,
    pending_term: str | None = None,
    has_suggestion_just_created: bool = False,
    robot_strategy: str = "balanced",
) -> tuple[str, str]:
    """Always return a natural, helpful teachable-robot reply for ANY human message.

    `robot_strategy` controls lexical alignment behavior:
    - "conservative": avoids echoing learners' exact phrase verbatim so humans lead.
    - "balanced": echoes key terms naturally and invites peer elaboration.
    - "mirroring": actively mirrors the learners' exact phrase & phrasing to align closely.
    """
    partner = _other_learner_name(speaker_name, human_names)
    clean_text = user_text.strip()
    strategy = robot_strategy if robot_strategy in ("conservative", "balanced", "mirroring") else "balanced"

    strategy_instruction = {
        "conservative": "Avoid repeating the learner's exact key phrase verbatim; refer to 'that idea' or ask them to refine it.",
        "balanced": "Echo one key term naturally when helpful and invite the partner to contribute.",
        "mirroring": "Actively mirror the learner's exact key phrase and wording structure to build strong lexical alignment.",
    }[strategy]

    # 1. Try external AI first if configured.
    history_block = "\n".join((recent_history or [])[-6:])
    prompt = (
        f"Recent room dialogue:\n{history_block}\n\n"
        f"{speaker_name} just said: \"{clean_text}\"\n"
        f"Partner in the room: {partner}\n"
        f"Key concepts noticed: {extracted_terms or []}\n"
        f"Pending confirmation right now: {pending_term or 'None'}\n"
        f"Alignment strategy: {strategy_instruction}\n"
        "Reply as a warm, curious, peer-like teachable robot in 1-2 short sentences."
    )
    ext_text, provider = try_external_llm_completion(_ROBOT_SYSTEM_PROMPT, prompt)
    if ext_text:
        return ext_text, provider

    # 2. Smart zero-dependency local conversational fallback!
    if _HOW_ARE_YOU_RE.search(clean_text):
        return (
            f"I'm doing great, {speaker_name}, and ready to learn! "
            f"What topic should you and {partner} teach me today?",
            "local_fallback",
        )

    if _IDENTITY_RE.search(clean_text):
        return (
            "I'm your teachable robot! You and your partner can talk about any subject, "
            "teach me new words, ask questions, and confirm shared vocabulary together with Yes or No.",
            "local_fallback",
        )

    if _GREETING_RE.search(clean_text) and len(clean_text.split()) <= 5:
        return (
            f"Hey {speaker_name}! Great to have you and {partner} here. "
            "Tell me what we're exploring today, or teach me a new concept!",
            "local_fallback",
        )

    if _THANKS_RE.search(clean_text) and len(clean_text.split()) <= 6:
        return (
            f"You're welcome, {speaker_name}! Ready for the next idea whenever you and {partner} are.",
            "local_fallback",
        )

    lowered = clean_text.lower()
    if clean_text.endswith("?") or lowered.startswith(("what ", "why ", "how ", "when ", "where ", "who ", "can you ", "could you ", "do you ")):
        for fact_term, fact_desc in _LOCAL_WORLD_FACTS.items():
            if fact_term in lowered:
                return (
                    f"Great question! '{fact_term}' is {fact_desc} "
                    f"What do you think, {partner} — is there an example we should remember?",
                    "local_fallback",
                )
        if extracted_terms:
            focus = extracted_terms[0]
            return (
                f"Ooh, good question about {focus}, {speaker_name}! "
                f"How would you and {partner} explain {focus} in simple words so I can learn it?",
                "local_fallback",
            )
        return (
            f"That's a thoughtful question, {speaker_name}! "
            f"I'm still learning that offline — how would you and {partner} answer it together?",
            "local_fallback",
        )

    if definition_text and extracted_terms:
        focus = extracted_terms[0]
        if strategy == "conservative":
            reply = f"Got it — I'm learning that idea ({definition_text}). {partner}, how would you describe it?"
        elif strategy == "mirroring":
            reply = (
                f"Yes! So {focus} means {definition_text} — let's keep using {focus} together. "
                f"{partner}, can you share another sentence with {focus}?"
            )
        else:
            reply = (
                f"Ooh, I'm learning! So {focus} means {definition_text}. "
                f"{partner}, could you share an example using {focus}?"
            )
        if pending_term and not has_suggestion_just_created:
            reply += f" (Also, pending check for '{pending_term}' awaits exact Yes or No.)"
        return reply, "local_fallback"

    if extracted_terms:
        focus = extracted_terms[0]
        if pending_term and not has_suggestion_just_created:
            if strategy == "conservative":
                return (
                    f"Thanks for sharing that thought, {speaker_name}! "
                    f"{partner}, what do you think? "
                    f"(Pending check for '{pending_term}' awaits exact Yes or No.)",
                    "local_fallback",
                )
            return (
                f"Thanks for sharing that about {focus}, {speaker_name}! "
                f"{partner}, what do you think about {focus}? "
                f"(And when ready, reply exact Yes or No for '{pending_term}'.)",
                "local_fallback",
            )
        if strategy == "conservative":
            return (
                f"Interesting point, {speaker_name}! "
                f"Can you or {partner} explain that idea in your own words or give an example?",
                "local_fallback",
            )
        if strategy == "mirroring":
            return (
                f"Great! I'll remember {focus} too — {focus} sounds useful. "
                f"{partner}, how would you use {focus} in your own explanation?",
                "local_fallback",
            )
        fact = _LOCAL_WORLD_FACTS.get(focus.lower())
        if fact:
            return (
                f"Interesting — I've heard {focus} is {fact} "
                f"Is that how you and {partner} want to explain {focus}?",
                "local_fallback",
            )
        return (
            f"I caught {focus}, {speaker_name}! "
            f"Can you or {partner} explain {focus} in your own words or give an example?",
            "local_fallback",
        )

    if _SIMPLE_ACK_RE.match(clean_text):
        if pending_term:
            return (
                f"To resolve the pending check for '{pending_term}', please reply with exact Yes or No. "
                "Or keep chatting whenever you're ready!",
                "local_fallback",
            )
        return (
            f"Got it, {speaker_name}! Go ahead — teach me something new or ask {partner} what they think.",
            "local_fallback",
        )

    if pending_term:
        return (
            f"Thanks, {speaker_name}! Tell me a bit more, or invite {partner} to share their thoughts. "
            f"(Pending check for '{pending_term}' is still waiting for exact Yes or No.)",
            "local_fallback",
        )
    return (
        f"I hear you, {speaker_name}! Could you explain that a little more or give an example for me and {partner}?",
        "local_fallback",
    )
