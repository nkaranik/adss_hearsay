"""Canonical no-QBAF baseline for the explicit-target protocol.

Only arguments whose independently assessed ``claim_relation`` directly supports
or attacks ``phi`` are aggregated. Argument-to-argument relations and the broad
``stance_to_claim`` field are deliberately ignored.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean

from src.data.models import (
    ArgumentStrength,
    ClaimRelationType,
    Decision,
    ExtractionResult,
)


@dataclass(frozen=True)
class DirectAggregationOutput:
    sigma_phi: float
    forced_binary_prediction: Decision
    mean_support: float
    mean_attack: float
    supporting_argument_ids: list[str]
    attacking_argument_ids: list[str]
    disconnected_argument_ids: list[str]
    tie: bool
    no_direct_claim_relations: bool


def direct_strength_aggregation(
    extraction: ExtractionResult,
    strengths: list[ArgumentStrength],
    *,
    phi_tau: float = 0.5,
    decision_threshold: float = 0.5,
    direct_claim_relation_min_confidence: float = 0.5,
) -> DirectAggregationOutput:
    """Aggregate intrinsic strengths using explicit direct-claim semantics.

    ``claim_relation.type`` is the single source of direct alignment:
    ``support`` contributes to the numerator, ``attack`` contributes to the
    denominator, and ``none`` is excluded. Relation confidence is used only as
    an eligibility threshold; the numerical contribution remains the stored
    intrinsic strength ``tau`` so this stays a strength-only ablation.
    """
    if not 0.0 <= phi_tau <= 1.0:
        raise ValueError("phi_tau must be in [0, 1]")
    if not 0.0 <= decision_threshold <= 1.0:
        raise ValueError("decision_threshold must be in [0, 1]")
    if not 0.0 <= direct_claim_relation_min_confidence <= 1.0:
        raise ValueError("direct_claim_relation_min_confidence must be in [0, 1]")

    strength_map = {item.argument_id: item.tau for item in strengths}
    arguments = {argument.id: argument for argument in extraction.arguments}

    direct_support: set[str] = set()
    direct_attack: set[str] = set()
    excluded: list[str] = []

    for argument in extraction.arguments:
        relation = argument.claim_relation
        if relation is None:
            raise ValueError(
                f"Argument {argument.id} lacks claim_relation required by "
                "the explicit-target direct aggregation protocol."
            )
        if relation.confidence < direct_claim_relation_min_confidence:
            excluded.append(argument.id)
            continue
        if relation.type == ClaimRelationType.SUPPORT:
            direct_support.add(argument.id)
        elif relation.type == ClaimRelationType.ATTACK:
            direct_attack.add(argument.id)
        else:
            excluded.append(argument.id)

    support_values = [
        strength_map.get(argument_id, arguments[argument_id].confidence)
        for argument_id in sorted(direct_support)
        if argument_id in arguments
    ]
    attack_values = [
        strength_map.get(argument_id, arguments[argument_id].confidence)
        for argument_id in sorted(direct_attack)
        if argument_id in arguments
    ]

    mean_support = fmean(support_values) if support_values else 0.0
    mean_attack = fmean(attack_values) if attack_values else 0.0
    denominator = mean_support + mean_attack
    no_direct = denominator == 0.0
    sigma_phi = phi_tau if no_direct else mean_support / denominator
    forced = Decision.YES if sigma_phi >= decision_threshold else Decision.NO

    return DirectAggregationOutput(
        sigma_phi=sigma_phi,
        forced_binary_prediction=forced,
        mean_support=mean_support,
        mean_attack=mean_attack,
        supporting_argument_ids=sorted(direct_support),
        attacking_argument_ids=sorted(direct_attack),
        disconnected_argument_ids=sorted(excluded),
        tie=abs(sigma_phi - decision_threshold) <= 1e-12,
        no_direct_claim_relations=no_direct,
    )
