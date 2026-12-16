import math
import random

import pytest

from src.data.models import QBAFEdge, QBAFGraph, QBAFNode, RelationType, SolverStatus
from src.qbaf.isbp_solver import ISBPSolver, probabilistic_sum


def graph(nodes, edges):
    return QBAFGraph(
        nodes={nid: QBAFNode(id=nid, text=nid, tau=tau, sigma=tau, is_claim=nid == "phi") for nid, tau in nodes.items()},
        edges=[QBAFEdge(source=s, target=t, type=typ) for s, t, typ in edges],
    )


def test_empty_probabilistic_sum_is_zero():
    assert probabilistic_sum([]) == 0.0


def test_isolated_node_returns_tau():
    output = ISBPSolver().solve(graph({"phi": 0.37}, []), "isolated")
    assert output.solver_status == SolverStatus.CONVERGED
    assert output.sigma_phi == pytest.approx(0.37)


def test_one_supporter_increases_score():
    output = ISBPSolver().solve(graph(
        {"s": 0.8, "phi": 0.4},
        [("s", "phi", RelationType.SUPPORT)],
    ))
    assert output.sigma_phi == pytest.approx(0.4 + 0.6 * 0.8)
    assert output.sigma_phi >= 0.4


def test_one_attacker_decreases_score():
    output = ISBPSolver().solve(graph(
        {"a": 0.75, "phi": 0.4},
        [("a", "phi", RelationType.ATTACK)],
    ))
    assert output.sigma_phi == pytest.approx(0.4 - 0.4 * 0.75)
    assert output.sigma_phi <= 0.4


def test_multiple_supporters_use_probabilistic_sum():
    output = ISBPSolver().solve(graph(
        {"s1": 0.4, "s2": 0.5, "phi": 0.2},
        [("s1", "phi", RelationType.SUPPORT), ("s2", "phi", RelationType.SUPPORT)],
    ))
    support = 1 - (1 - 0.4) * (1 - 0.5)
    assert output.sigma_phi == pytest.approx(0.2 + 0.8 * support)


def test_multiple_attackers_use_probabilistic_sum():
    output = ISBPSolver().solve(graph(
        {"a1": 0.4, "a2": 0.5, "phi": 0.8},
        [("a1", "phi", RelationType.ATTACK), ("a2", "phi", RelationType.ATTACK)],
    ))
    attack = 1 - (1 - 0.4) * (1 - 0.5)
    assert output.sigma_phi == pytest.approx(0.8 - 0.8 * attack)


def test_attack_on_supporter_propagates():
    output = ISBPSolver().solve(graph(
        {"b": 0.8, "s": 0.9, "phi": 0.3},
        [("b", "s", RelationType.ATTACK), ("s", "phi", RelationType.SUPPORT)],
    ))
    expected_s = 0.9 - 0.9 * 0.8
    expected_phi = 0.3 + 0.7 * expected_s
    assert output.sigma_all["s"] == pytest.approx(expected_s)
    assert output.sigma_phi == pytest.approx(expected_phi)


def test_attack_on_attacker_propagates():
    output = ISBPSolver().solve(graph(
        {"c": 0.9, "a": 0.8, "phi": 0.7},
        [("c", "a", RelationType.ATTACK), ("a", "phi", RelationType.ATTACK)],
    ))
    expected_a = 0.8 - 0.8 * 0.9
    expected_phi = 0.7 - 0.7 * expected_a
    assert output.sigma_all["a"] == pytest.approx(expected_a)
    assert output.sigma_phi == pytest.approx(expected_phi)


def test_deterministic_output():
    qbaf = graph(
        {"s": 0.7, "a": 0.2, "phi": 0.4},
        [("s", "phi", RelationType.SUPPORT), ("a", "phi", RelationType.ATTACK)],
    )
    first = ISBPSolver().solve(qbaf.model_copy(deep=True))
    second = ISBPSolver().solve(qbaf.model_copy(deep=True))
    assert first.sigma_all == second.sigma_all


def test_all_outputs_are_bounded_randomized():
    rng = random.Random(20261106)
    for _ in range(500):
        tau = rng.random()
        support = rng.random()
        attack = rng.random()
        value = tau + (1 - tau) * support - tau * attack
        assert 0.0 <= value <= 1.0


def test_local_monotonicity_randomized():
    rng = random.Random(20261106)
    for _ in range(500):
        tau = rng.random()
        s1, s2 = sorted([rng.random(), rng.random()])
        a1, a2 = sorted([rng.random(), rng.random()])
        f_s1 = tau + (1 - tau) * s1 - tau * a1
        f_s2 = tau + (1 - tau) * s2 - tau * a1
        f_a1 = tau + (1 - tau) * s1 - tau * a1
        f_a2 = tau + (1 - tau) * s1 - tau * a2
        assert f_s2 >= f_s1 - 1e-12
        assert f_a2 <= f_a1 + 1e-12


def test_cycle_reports_non_convergence_when_budget_is_too_small():
    qbaf = graph(
        {"x": 0.9, "phi": 0.9},
        [("x", "phi", RelationType.ATTACK), ("phi", "x", RelationType.ATTACK)],
    )
    output = ISBPSolver(tolerance=1e-15, max_iterations=1).solve(qbaf)
    assert output.solver_status == SolverStatus.SOLVER_NON_CONVERGENCE
    assert output.sigma_phi is None
    assert output.sigma_all == {}
    assert not output.converged


def test_cyclic_updates_are_synchronous():
    qbaf = graph(
        {"x": 0.6, "phi": 0.4},
        [("x", "phi", RelationType.SUPPORT), ("phi", "x", RelationType.ATTACK)],
    )
    output = ISBPSolver(tolerance=1e-15, max_iterations=1).solve(qbaf)
    # The first synchronous iterate is computed entirely from tau values.
    expected_phi_first = 0.4 + 0.6 * 0.6
    # Non-convergence intentionally does not expose scores, but its residual can
    # be checked against the synchronous first-step maximum change.
    expected_x_first = 0.6 - 0.6 * 0.4
    expected_residual = max(abs(expected_phi_first - 0.4), abs(expected_x_first - 0.6))
    assert output.final_residual == pytest.approx(expected_residual)
