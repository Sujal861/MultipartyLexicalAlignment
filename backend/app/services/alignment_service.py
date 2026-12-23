"""Overall Lexical Alignment calculation adhering strictly to Rules 2 & 7."""

from __future__ import annotations

from dataclasses import dataclass

from backend.app.models.domain import ConceptRecord, ConceptStatus


@dataclass(frozen=True)
class ConceptAlignmentMetric:
    concept_id: str
    standard_term: str
    human_introducer: str
    credited_participants: list[str]
    credited_count: int
    total_human_participants: int
    coverage_percent: float

    def to_dict(self) -> dict:
        return {
            "concept_id": self.concept_id,
            "standard_term": self.standard_term,
            "human_introducer": self.human_introducer,
            "credited_participants": list(self.credited_participants),
            "credited_count": self.credited_count,
            "total_human_participants": self.total_human_participants,
            "coverage_percent": round(self.coverage_percent, 2),
        }


@dataclass(frozen=True)
class AlignmentReport:
    overall_alignment_percent: float
    overall_alignment_display: str
    total_human_participants: int
    eligible_concepts: list[ConceptAlignmentMetric]
    unconfirmed_concepts: list[dict]
    rejected_concepts: list[dict]

    def to_dict(self) -> dict:
        return {
            "overall_alignment_percent": round(self.overall_alignment_percent, 2),
            "overall_alignment_display": self.overall_alignment_display,
            "total_human_participants": self.total_human_participants,
            "eligible_concept_count": len(self.eligible_concepts),
            "eligible_concepts": [m.to_dict() for m in self.eligible_concepts],
            "unconfirmed_concepts": list(self.unconfirmed_concepts),
            "rejected_concepts": list(self.rejected_concepts),
        }


def format_alignment_percent(value: float) -> str:
    """Format percentage cleanly (e.g., 0.0 -> '0%', 100.0 -> '100%', 66.67 -> '66.67%')."""
    rounded = round(value, 2)
    if rounded == int(rounded):
        return f"{int(rounded)}%"
    return f"{rounded:.2f}%"


def calculate_alignment(
    concepts: dict[str, ConceptRecord],
    total_human_participants: int,
) -> AlignmentReport:
    """Compute Overall Lexical Alignment strictly over eligible confirmed concepts.

    Eligibility criteria (Rule 7):
    - status == CONFIRMED
    - NOT rejected_in_session
    - human_introducer is not None

    Coverage = (Number of credited human participants / Total human participants) * 100
    Overall Alignment = Mean coverage across all eligible confirmed concepts.
    If there are no eligible confirmed concepts (or 0 human participants), displays "0%".
    """
    eligible_metrics: list[ConceptAlignmentMetric] = []
    unconfirmed: list[dict] = []
    rejected: list[dict] = []

    for concept in concepts.values():
        if concept.rejected_in_session or concept.status == ConceptStatus.REJECTED:
            rejected.append(concept.to_dict())
            continue

        if not concept.is_alignment_eligible():
            unconfirmed.append(concept.to_dict())
            continue

        if total_human_participants <= 0:
            unconfirmed.append(concept.to_dict())
            continue

        credited = concept.credited_participants()
        # Cap defensively at total_human_participants just in case of stale records.
        credited_count = min(len(credited), total_human_participants)
        coverage = (credited_count / total_human_participants) * 100.0
        assert concept.human_introducer is not None
        eligible_metrics.append(
            ConceptAlignmentMetric(
                concept_id=concept.concept_id,
                standard_term=concept.standard_term,
                human_introducer=concept.human_introducer,
                credited_participants=credited,
                credited_count=credited_count,
                total_human_participants=total_human_participants,
                coverage_percent=coverage,
            )
        )

    if not eligible_metrics or total_human_participants <= 0:
        overall = 0.0
    else:
        overall = sum(m.coverage_percent for m in eligible_metrics) / len(eligible_metrics)

    return AlignmentReport(
        overall_alignment_percent=overall,
        overall_alignment_display=format_alignment_percent(overall),
        total_human_participants=total_human_participants,
        eligible_concepts=eligible_metrics,
        unconfirmed_concepts=unconfirmed,
        rejected_concepts=rejected,
    )
