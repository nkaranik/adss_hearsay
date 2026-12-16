"""QBAF construction with selectable explicit-target and legacy policies."""
from __future__ import annotations

from src.data.models import (
    ArgumentStrength,
    ClaimRelationType,
    ExtractionResult,
    QBAFEdge,
    QBAFGraph,
    QBAFNode,
    RelationType,
    SolverType,
    Stance,
)


SUPPORTED_GRAPH_POLICIES = {
    "explicit_target",
    "revised_no_double_count",
    "v1_compatible_direct_claim_edges",
}


def build_qbaf(
    extraction: ExtractionResult,
    strengths: list[ArgumentStrength],
    phi_tau: float = 0.5,
    solver_type: SolverType = SolverType.ISBP,
    include_neutral: bool = False,
    graph_policy: str = "explicit_target",
    direct_claim_relation_min_confidence: float = 0.5,
) -> QBAFGraph:
    if graph_policy not in SUPPORTED_GRAPH_POLICIES:
        raise ValueError(f"Unknown graph policy: {graph_policy}")
    if not 0.0 <= direct_claim_relation_min_confidence <= 1.0:
        raise ValueError("direct_claim_relation_min_confidence must be in [0, 1]")

    strength_map = {item.argument_id: item.tau for item in strengths}
    nodes: dict[str, QBAFNode] = {
        "phi": QBAFNode(
            id="phi",
            text=extraction.claim.text,
            tau=phi_tau,
            sigma=phi_tau,
            is_claim=True,
        )
    }
    for argument in extraction.arguments:
        tau = max(0.1, min(1.0, strength_map.get(argument.id, argument.confidence)))
        nodes[argument.id] = QBAFNode(
            id=argument.id,
            text=argument.text,
            tau=tau,
            sigma=tau,
        )

    edges: list[QBAFEdge] = []
    seen: set[tuple[str, str, RelationType]] = set()

    def add_edge(source: str, target: str, edge_type: RelationType, confidence: float) -> None:
        if source not in nodes or target not in nodes:
            return
        if source == target:
            raise ValueError(f"Self-relation is not permitted: {source} -> {target}")
        if edge_type == RelationType.NEUTRAL and not include_neutral:
            return
        key = (source, target, edge_type)
        if key in seen:
            return
        seen.add(key)
        edges.append(QBAFEdge(
            source=source,
            target=target,
            type=edge_type,
            confidence=confidence,
        ))

    # Explicit LLM relations between arguments are always retained. Under the
    # explicit-target policy, any LLM-supplied phi relation is ignored because
    # the argument-level claim_relation is the single source of truth.
    for relation in extraction.relations:
        if graph_policy == "explicit_target" and relation.target == "phi":
            continue
        add_edge(relation.source, relation.target, relation.type, relation.confidence)

    if graph_policy == "explicit_target":
        for argument in extraction.arguments:
            relation = argument.claim_relation
            if relation is None:
                raise ValueError(
                    f"Argument {argument.id} lacks claim_relation required by explicit_target policy"
                )
            if relation.type == ClaimRelationType.NONE:
                continue
            if relation.confidence < direct_claim_relation_min_confidence:
                continue
            edge_type = (
                RelationType.SUPPORT
                if relation.type == ClaimRelationType.SUPPORT
                else RelationType.ATTACK
            )
            add_edge(argument.id, "phi", edge_type, relation.confidence)

    elif graph_policy == "revised_no_double_count":
        outgoing_sources = {edge.source for edge in edges}
        direct_phi_sources = {edge.source for edge in edges if edge.target == "phi"}
        for argument in extraction.arguments:
            if argument.id in direct_phi_sources or argument.id in outgoing_sources:
                continue
            edge_type = (
                RelationType.SUPPORT
                if argument.stance_to_claim == Stance.SUPPORT
                else RelationType.ATTACK
            )
            add_edge(argument.id, "phi", edge_type, argument.confidence)

    else:  # v1_compatible_direct_claim_edges
        direct_phi_sources = {edge.source for edge in edges if edge.target == "phi"}
        for argument in extraction.arguments:
            if argument.id in direct_phi_sources:
                continue
            edge_type = (
                RelationType.SUPPORT
                if argument.stance_to_claim == Stance.SUPPORT
                else RelationType.ATTACK
            )
            add_edge(argument.id, "phi", edge_type, argument.confidence)

    return QBAFGraph(nodes=nodes, edges=edges, solver_type=solver_type)
