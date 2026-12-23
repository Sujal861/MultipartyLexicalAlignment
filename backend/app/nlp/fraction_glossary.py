"""Single source of truth for the fraction vocabulary glossary.

All NLP extractors, clarification responses, and API views MUST import
glossary definitions from this module. Do not duplicate these entries in
other files or expose glossary-editing UI/endpoints.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GlossaryEntry:
    concept_id: str
    standard_term: str
    alternative_expressions: tuple[str, ...]
    definition: str
    example_sentence: str

    def all_expressions(self) -> tuple[str, ...]:
        """Return the standard term followed by all alternative expressions."""
        return (self.standard_term, *self.alternative_expressions)


FRACTION_GLOSSARY: tuple[GlossaryEntry, ...] = (
    GlossaryEntry(
        concept_id="proper_fraction",
        standard_term="proper fraction",
        alternative_expressions=("proper fractions",),
        definition=(
            "A fraction whose numerator is smaller than its denominator, "
            "so its value is less than one."
        ),
        example_sentence="A proper fraction is smaller than one, such as 3/4.",
    ),
    GlossaryEntry(
        concept_id="improper_fraction",
        standard_term="improper fraction",
        alternative_expressions=(
            "improper fractions",
            "top-heavy fraction",
            "top-heavy fractions",
            "top heavy fraction",
            "top heavy fractions",
        ),
        definition=(
            "A fraction whose numerator is greater than or equal to its denominator, "
            "so its value is one or greater."
        ),
        example_sentence="5/4 is an improper fraction because 5 is greater than 4.",
    ),
    GlossaryEntry(
        concept_id="mixed_number",
        standard_term="mixed number",
        alternative_expressions=(
            "mixed numbers",
            "mixed fraction",
            "mixed fractions",
        ),
        definition="A number written as a whole number combined with a proper fraction.",
        example_sentence="1 1/2 is a mixed number representing one and a half.",
    ),
    GlossaryEntry(
        concept_id="unit_fraction",
        standard_term="unit fraction",
        alternative_expressions=("unit fractions",),
        definition="A fraction whose numerator is 1.",
        example_sentence="1/5 is a unit fraction showing one out of five equal parts.",
    ),
    GlossaryEntry(
        concept_id="equivalent_fraction",
        standard_term="equivalent fraction",
        alternative_expressions=(
            "equivalent fractions",
            "equal fraction",
            "equal fractions",
        ),
        definition=(
            "Fractions that have different numerators and denominators "
            "but represent the same value."
        ),
        example_sentence="1/2 and 2/4 are equivalent fractions because both equal half.",
    ),
    GlossaryEntry(
        concept_id="like_fraction",
        standard_term="like fraction",
        alternative_expressions=("like fractions",),
        definition="Fractions that have the same denominator.",
        example_sentence="2/7 and 4/7 are like fractions because both have denominator 7.",
    ),
    GlossaryEntry(
        concept_id="unlike_fraction",
        standard_term="unlike fraction",
        alternative_expressions=("unlike fractions",),
        definition="Fractions that have different denominators.",
        example_sentence="1/3 and 1/4 are unlike fractions because their denominators differ.",
    ),
    GlossaryEntry(
        concept_id="benchmark_fraction",
        standard_term="benchmark fraction",
        alternative_expressions=("benchmark fractions",),
        definition=(
            "A common, familiar fraction such as 0, 1/2, or 1 used to compare "
            "or estimate other fractions."
        ),
        example_sentence="We can use 1/2 as a benchmark fraction to compare 3/8 and 5/8.",
    ),
    GlossaryEntry(
        concept_id="least_common_denominator",
        standard_term="least common denominator",
        alternative_expressions=(
            "lowest common denominator",
            "lcd",
        ),
        definition=(
            "The smallest positive common multiple of the denominators of two or more fractions."
        ),
        example_sentence="The least common denominator of 1/3 and 1/4 is 12.",
    ),
    GlossaryEntry(
        concept_id="common_denominator",
        standard_term="common denominator",
        alternative_expressions=(
            "common denominators",
            "same denominator",
        ),
        definition="A shared denominator used by two or more fractions.",
        example_sentence="Convert 1/2 and 1/3 to have a common denominator of 6.",
    ),
    GlossaryEntry(
        concept_id="greatest_common_factor",
        standard_term="greatest common factor",
        alternative_expressions=(
            "highest common factor",
            "gcf",
            "hcf",
        ),
        definition="The largest whole number that divides two or more numbers evenly.",
        example_sentence="The greatest common factor of 8 and 12 is 4.",
    ),
    GlossaryEntry(
        concept_id="simplest_form",
        standard_term="simplest form",
        alternative_expressions=(
            "lowest terms",
            "reduced form",
            "simplified fraction",
            "simplified fractions",
        ),
        definition=(
            "A fraction whose numerator and denominator share no common factor other than 1."
        ),
        example_sentence="Written in simplest form, 4/8 becomes 1/2.",
    ),
    GlossaryEntry(
        concept_id="fraction_bar",
        standard_term="fraction bar",
        alternative_expressions=(
            "fraction bars",
            "vinculum",
            "division bar",
        ),
        definition="The horizontal line separating the numerator and the denominator.",
        example_sentence="The fraction bar shows that the numerator is divided by the denominator.",
    ),
    GlossaryEntry(
        concept_id="numerator",
        standard_term="numerator",
        alternative_expressions=(
            "numerators",
            "top number",
            "top numbers",
        ),
        definition="The number above the fraction bar showing how many equal parts are taken.",
        example_sentence="In 3/4, the numerator is 3.",
    ),
    GlossaryEntry(
        concept_id="denominator",
        standard_term="denominator",
        alternative_expressions=(
            "denominators",
            "bottom number",
            "bottom numbers",
        ),
        definition=(
            "The number below the fraction bar showing the total number of equal parts in a whole."
        ),
        example_sentence="In 3/4, the denominator is 4.",
    ),
    GlossaryEntry(
        concept_id="reciprocal",
        standard_term="reciprocal",
        alternative_expressions=(
            "reciprocals",
            "multiplicative inverse",
        ),
        definition="The fraction formed by swapping the numerator and denominator of a nonzero fraction.",
        example_sentence="The reciprocal of 2/3 is 3/2.",
    ),
    GlossaryEntry(
        concept_id="fraction",
        standard_term="fraction",
        alternative_expressions=("fractions",),
        definition="A number that represents one or more equal parts of a whole.",
        example_sentence="1/2 is a fraction representing one of two equal parts.",
    ),
    GlossaryEntry(
        concept_id="whole",
        standard_term="whole",
        alternative_expressions=("whole unit", "one whole"),
        definition="The complete amount or object that is divided into equal fractional parts.",
        example_sentence="Four quarters make one whole pizza.",
    ),
)

_GLOSSARY_INDEX: dict[str, GlossaryEntry] = {
    entry.concept_id: entry for entry in FRACTION_GLOSSARY
}


def get_all_glossary_entries() -> tuple[GlossaryEntry, ...]:
    """Return all predefined fraction glossary entries."""
    return FRACTION_GLOSSARY


def get_glossary_entry(concept_id: str) -> GlossaryEntry | None:
    """Look up a glossary entry by its canonical concept ID."""
    return _GLOSSARY_INDEX.get(concept_id)


def get_glossary_dict() -> dict[str, GlossaryEntry]:
    """Return a shallow mapping of concept_id -> GlossaryEntry."""
    return dict(_GLOSSARY_INDEX)
