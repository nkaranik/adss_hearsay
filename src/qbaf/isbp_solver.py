"""Intrinsic-Strength Bipolar Propagation (ISBP) semantics.

For every node x:
    S_v(x) = 1 - product(1 - v(y)) over supporters y
    A_v(x) = 1 - product(1 - v(y)) over attackers y
    F(v)(x) = tau(x) + (1 - tau(x))*S_v(x) - tau(x)*A_v(x)

DAGs are evaluated exactly in topological order. Cyclic graphs use synchronous
fixed-point iteration. A non-converged cyclic graph never yields a valid score.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from src.data.models import (
    QBAFGraph,
    SolverOutput,
    SolverStatus,
    SolverType,
)


@dataclass(frozen=True)
class GraphDiagnostics:
    node_count: int
    edge_count: int
    is_acyclic: bool
    strongly_connected_component_count: int
    cyclic_scc_sizes: list[int]
    topological_order: list[str]


def probabilistic_sum(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    result = 1.0 - math.prod(1.0 - value for value in values)
    return min(1.0, max(0.0, result))


def _adjacency(graph: QBAFGraph) -> tuple[dict[str, list[str]], dict[str, int]]:
    adjacency = {node_id: [] for node_id in graph.nodes}
    indegree = {node_id: 0 for node_id in graph.nodes}
    for edge in graph.edges:
        if edge.source not in graph.nodes or edge.target not in graph.nodes:
            raise ValueError(f"Invalid edge endpoint: {edge.source} -> {edge.target}")
        adjacency[edge.source].append(edge.target)
        indegree[edge.target] += 1
    for values in adjacency.values():
        values.sort()
    return adjacency, indegree


def _topological_order(graph: QBAFGraph) -> list[str]:
    adjacency, indegree = _adjacency(graph)
    queue = sorted(node_id for node_id, degree in indegree.items() if degree == 0)
    order: list[str] = []
    while queue:
        node_id = queue.pop(0)
        order.append(node_id)
        for target in adjacency[node_id]:
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
                queue.sort()
    return order


def _strongly_connected_components(graph: QBAFGraph) -> list[list[str]]:
    adjacency, _ = _adjacency(graph)
    index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    components: list[list[str]] = []

    def visit(node_id: str) -> None:
        nonlocal index
        indices[node_id] = index
        lowlink[node_id] = index
        index += 1
        stack.append(node_id)
        on_stack.add(node_id)

        for target in adjacency[node_id]:
            if target not in indices:
                visit(target)
                lowlink[node_id] = min(lowlink[node_id], lowlink[target])
            elif target in on_stack:
                lowlink[node_id] = min(lowlink[node_id], indices[target])

        if lowlink[node_id] == indices[node_id]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node_id:
                    break
            components.append(sorted(component))

    for node_id in sorted(graph.nodes):
        if node_id not in indices:
            visit(node_id)
    return components


def analyse_graph(graph: QBAFGraph) -> GraphDiagnostics:
    order = _topological_order(graph)
    components = _strongly_connected_components(graph)
    self_loops = {(edge.source, edge.target) for edge in graph.edges if edge.source == edge.target}
    cyclic_sizes = sorted(
        [
            len(component)
            for component in components
            if len(component) > 1 or (component[0], component[0]) in self_loops
        ],
        reverse=True,
    )
    return GraphDiagnostics(
        node_count=len(graph.nodes),
        edge_count=len(graph.edges),
        is_acyclic=len(order) == len(graph.nodes),
        strongly_connected_component_count=len(components),
        cyclic_scc_sizes=cyclic_sizes,
        topological_order=order,
    )


class ISBPSolver:
    solver_name = "isbp"

    def __init__(self, tolerance: float = 1e-6, max_iterations: int = 1000):
        if tolerance <= 0:
            raise ValueError("tolerance must be positive")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        self.tolerance = tolerance
        self.max_iterations = max_iterations

    @staticmethod
    def _update(graph: QBAFGraph, node_id: str, valuation: dict[str, float]) -> float:
        node = graph.nodes[node_id]
        support = probabilistic_sum(valuation[source] for source in graph.supporters_of(node_id))
        attack = probabilistic_sum(valuation[source] for source in graph.attackers_of(node_id))
        value = node.tau + (1.0 - node.tau) * support - node.tau * attack
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite ISBP value for node {node_id}")
        return min(1.0, max(0.0, value))

    def solve(self, graph: QBAFGraph, case_id: str = "") -> SolverOutput:
        graph.solver_type = SolverType.ISBP
        try:
            if "phi" not in graph.nodes:
                return self._failure(graph, case_id, SolverStatus.INVALID_GRAPH, "Missing claim node 'phi'.")
            diagnostics = analyse_graph(graph)
            initial = {node_id: node.tau for node_id, node in graph.nodes.items()}
            if any(not math.isfinite(value) for value in initial.values()):
                return self._failure(graph, case_id, SolverStatus.NON_FINITE_SCORE, "Non-finite intrinsic strength.", diagnostics)

            if diagnostics.is_acyclic:
                scores = dict(initial)
                for node_id in diagnostics.topological_order:
                    scores[node_id] = self._update(graph, node_id, scores)
                return self._success(graph, case_id, scores, 1, 0.0, diagnostics)

            current = dict(initial)
            residual = math.inf
            for iteration in range(1, self.max_iterations + 1):
                next_scores = {
                    node_id: self._update(graph, node_id, current)
                    for node_id in sorted(graph.nodes)
                }
                residual = max(abs(next_scores[node] - current[node]) for node in current)
                current = next_scores
                if residual < self.tolerance:
                    return self._success(graph, case_id, current, iteration, residual, diagnostics)

            return self._failure(
                graph,
                case_id,
                SolverStatus.SOLVER_NON_CONVERGENCE,
                f"ISBP did not converge in {self.max_iterations} iterations; residual={residual:.12g}",
                diagnostics,
                iterations=self.max_iterations,
                residual=residual,
            )
        except ValueError as exc:
            return self._failure(graph, case_id, SolverStatus.INVALID_GRAPH, str(exc))
        except FloatingPointError as exc:
            return self._failure(graph, case_id, SolverStatus.NON_FINITE_SCORE, str(exc))
        except Exception as exc:  # defensive boundary for pipeline status reporting
            return self._failure(graph, case_id, SolverStatus.SOLVER_ERROR, repr(exc))

    @staticmethod
    def _success(graph, case_id, scores, iterations, residual, diagnostics) -> SolverOutput:
        for node_id, score in scores.items():
            graph.nodes[node_id].sigma = score
        return SolverOutput(
            case_id=case_id,
            graph=graph,
            sigma_phi=scores["phi"],
            sigma_all=scores,
            iterations=iterations,
            final_residual=residual,
            converged=True,
            solver_type=SolverType.ISBP,
            solver_status=SolverStatus.CONVERGED,
            node_count=diagnostics.node_count,
            edge_count=diagnostics.edge_count,
            is_acyclic=diagnostics.is_acyclic,
            strongly_connected_component_count=diagnostics.strongly_connected_component_count,
            cyclic_scc_sizes=diagnostics.cyclic_scc_sizes,
        )

    @staticmethod
    def _failure(
        graph,
        case_id,
        status,
        message,
        diagnostics=None,
        iterations=0,
        residual=None,
    ) -> SolverOutput:
        diagnostics = diagnostics or analyse_graph(graph)
        return SolverOutput(
            case_id=case_id,
            graph=graph,
            sigma_phi=None,
            sigma_all={},
            iterations=iterations,
            final_residual=residual,
            converged=False,
            solver_type=SolverType.ISBP,
            solver_status=status,
            node_count=diagnostics.node_count,
            edge_count=diagnostics.edge_count,
            is_acyclic=diagnostics.is_acyclic,
            strongly_connected_component_count=diagnostics.strongly_connected_component_count,
            cyclic_scc_sizes=diagnostics.cyclic_scc_sizes,
            error_message=message,
        )
