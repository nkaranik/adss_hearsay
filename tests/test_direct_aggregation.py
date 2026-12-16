import pytest

from src.baselines.direct_strength_aggregation import direct_strength_aggregation
from src.data.models import (
    Argument,
    ArgumentStrength,
    ClaimNode,
    ClaimRelation,
    ClaimRelationType,
    ExtractionResult,
    Relation,
    RelationType,
    RubricScore,
    Stance,
)


def strength(argument_id, tau):
    rubric = RubricScore(
        legal_relevance=.5,
        factual_grounding=.5,
        specificity=.5,
        logical_coherence=.5,
        fre_801c_applicability=.5,
    )
    return ArgumentStrength(
        argument_id=argument_id,
        tau=tau,
        rubric=rubric,
        justification="x",
    )


def argument(argument_id, stance, claim_type, confidence=.9):
    return Argument(
        id=argument_id,
        text=argument_id,
        stance_to_claim=stance,
        claim_relation=ClaimRelation(
            type=claim_type,
            confidence=confidence,
            justification="explicit direct-claim assessment",
        ),
        legal_rule="",
        confidence=.8,
    )


def result(arguments, relations=None):
    return ExtractionResult(
        case_id="c",
        input_text="",
        claim=ClaimNode(text="q"),
        arguments=arguments,
        relations=relations or [],
    )


def test_empty_uses_phi_tau_and_reports_no_direct_relations():
    extraction = result([])
    output = direct_strength_aggregation(extraction, [], phi_tau=.5)
    assert output.sigma_phi == .5
    assert output.tie
    assert output.no_direct_claim_relations is True


def test_uses_explicit_support_and_attack_claim_relations():
    arguments = [
        argument("s", Stance.SUPPORT, ClaimRelationType.SUPPORT),
        argument("a", Stance.ATTACK, ClaimRelationType.ATTACK),
    ]
    output = direct_strength_aggregation(
        result(arguments),
        [strength("s", .8), strength("a", .2)],
    )
    assert output.sigma_phi == pytest.approx(.8)
    assert output.supporting_argument_ids == ["s"]
    assert output.attacking_argument_ids == ["a"]
    assert output.no_direct_claim_relations is False


def test_claim_relation_none_is_excluded_even_with_attack_stance():
    mediated = argument("m", Stance.ATTACK, ClaimRelationType.NONE)
    output = direct_strength_aggregation(
        result([mediated]),
        [strength("m", .95)],
    )
    assert output.sigma_phi == .5
    assert output.attacking_argument_ids == []
    assert output.disconnected_argument_ids == ["m"]
    assert output.no_direct_claim_relations is True


def test_ignores_argument_to_argument_relations():
    supporter = argument("s", Stance.SUPPORT, ClaimRelationType.SUPPORT)
    undercutter = argument("u", Stance.ATTACK, ClaimRelationType.NONE)
    relation = Relation(
        source="u",
        target="s",
        type=RelationType.ATTACK,
        confidence=1,
    )
    output = direct_strength_aggregation(
        result([supporter, undercutter], [relation]),
        [strength("s", .8), strength("u", .9)],
    )
    assert output.sigma_phi == 1.0
    assert output.supporting_argument_ids == ["s"]
    assert "u" not in output.attacking_argument_ids


def test_relation_confidence_threshold_filters_direct_relation():
    low = argument(
        "s",
        Stance.SUPPORT,
        ClaimRelationType.SUPPORT,
        confidence=.49,
    )
    output = direct_strength_aggregation(
        result([low]),
        [strength("s", .9)],
        direct_claim_relation_min_confidence=.5,
    )
    assert output.sigma_phi == .5
    assert output.supporting_argument_ids == []
    assert output.disconnected_argument_ids == ["s"]


def test_missing_claim_relation_is_rejected():
    legacy = Argument(
        id="legacy",
        text="legacy",
        stance_to_claim=Stance.SUPPORT,
        legal_rule="",
        confidence=.8,
    )
    with pytest.raises(ValueError, match="lacks claim_relation"):
        direct_strength_aggregation(
            result([legacy]),
            [strength("legacy", .8)],
        )


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError, match="direct_claim_relation_min_confidence"):
        direct_strength_aggregation(
            result([]),
            [],
            direct_claim_relation_min_confidence=1.1,
        )
