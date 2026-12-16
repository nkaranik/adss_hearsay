import pytest
from pydantic import ValidationError

from src.data.models import (
    Argument,
    ClaimNode,
    ClaimRelation,
    ClaimRelationType,
    ExtractionResult,
    Relation,
    RelationType,
    Stance,
)
from src.qbaf.graph import build_qbaf


def argument(argument_id, stance, claim_type, confidence=0.9):
    return Argument(
        id=argument_id,
        text=argument_id,
        stance_to_claim=stance,
        claim_relation=ClaimRelation(
            type=claim_type,
            confidence=confidence,
            justification="independently assessed",
        ),
        legal_rule="rule",
        confidence=confidence,
    )


def extraction(arguments, relations=None):
    return ExtractionResult(
        case_id="case",
        input_text="text",
        claim=ClaimNode(text="claim"),
        arguments=arguments,
        relations=relations or [],
    )


def edge_keys(graph):
    return {(edge.source, edge.target, edge.type) for edge in graph.edges}


def test_explicit_direct_supporter():
    value = extraction([
        argument("a1", Stance.SUPPORT, ClaimRelationType.SUPPORT)
    ])
    graph = build_qbaf(value, [], graph_policy="explicit_target")
    assert ("a1", "phi", RelationType.SUPPORT) in edge_keys(graph)


def test_explicit_direct_attacker():
    value = extraction([
        argument("a1", Stance.ATTACK, ClaimRelationType.ATTACK)
    ])
    graph = build_qbaf(value, [], graph_policy="explicit_target")
    assert ("a1", "phi", RelationType.ATTACK) in edge_keys(graph)


def test_pure_undercutter_has_no_phi_edge():
    values = [
        argument("a1", Stance.SUPPORT, ClaimRelationType.SUPPORT),
        argument("a2", Stance.ATTACK, ClaimRelationType.NONE),
    ]
    relation = Relation(
        source="a2",
        target="a1",
        type=RelationType.ATTACK,
        confidence=0.9,
    )
    graph = build_qbaf(
        extraction(values, [relation]),
        [],
        graph_policy="explicit_target",
    )
    keys = edge_keys(graph)
    assert ("a2", "a1", RelationType.ATTACK) in keys
    assert not any(source == "a2" and target == "phi" for source, target, _ in keys)


def test_dual_role_is_allowed_explicitly():
    values = [
        argument("a1", Stance.SUPPORT, ClaimRelationType.SUPPORT),
        argument("a2", Stance.ATTACK, ClaimRelationType.ATTACK),
    ]
    relation = Relation(
        source="a2",
        target="a1",
        type=RelationType.ATTACK,
        confidence=0.8,
    )
    keys = edge_keys(build_qbaf(
        extraction(values, [relation]),
        [],
        graph_policy="explicit_target",
    ))
    assert ("a2", "a1", RelationType.ATTACK) in keys
    assert ("a2", "phi", RelationType.ATTACK) in keys


def test_low_confidence_claim_relation_is_filtered():
    value = extraction([
        argument("a1", Stance.SUPPORT, ClaimRelationType.SUPPORT, confidence=0.4)
    ])
    graph = build_qbaf(
        value,
        [],
        graph_policy="explicit_target",
        direct_claim_relation_min_confidence=0.5,
    )
    assert not graph.edges


def test_explicit_policy_rejects_legacy_argument_without_claim_relation():
    value = ExtractionResult(
        case_id="legacy",
        input_text="text",
        claim=ClaimNode(text="claim"),
        arguments=[Argument(
            id="a1",
            text="legacy",
            stance_to_claim=Stance.SUPPORT,
            legal_rule="rule",
            confidence=0.9,
        )],
    )
    with pytest.raises(ValueError, match="lacks claim_relation"):
        build_qbaf(value, [], graph_policy="explicit_target")


def test_duplicate_relation_is_rejected():
    values = [
        argument("a1", Stance.SUPPORT, ClaimRelationType.SUPPORT),
        argument("a2", Stance.ATTACK, ClaimRelationType.NONE),
    ]
    relation = Relation(source="a2", target="a1", type=RelationType.ATTACK, confidence=0.8)
    with pytest.raises(ValidationError, match="Duplicate relation"):
        extraction(values, [relation, relation])


def test_self_relation_is_rejected():
    value = argument("a1", Stance.SUPPORT, ClaimRelationType.SUPPORT)
    with pytest.raises(ValidationError, match="Self-relations"):
        extraction([
            value
        ], [Relation(source="a1", target="a1", type=RelationType.ATTACK, confidence=0.8)])
