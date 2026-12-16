"""Prediction policy and operational-failure handling for ADSS revision."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.data.models import (
    Decision,
    FailureType,
    PolicyOutput,
    SolverOutput,
    SolverStatus,
    UncertaintyFlags,
)


@dataclass(frozen=True)
class PolicyDecision:
    sigma_phi: Optional[float]
    forced_binary_prediction: Optional[Decision]
    policy_output: PolicyOutput
    genuine_score_abstention: bool
    operational_failure: bool
    failure_type: Optional[FailureType]
    uncertainty: UncertaintyFlags


def threshold_score(score: float, decision_threshold: float = 0.5) -> Decision:
    return Decision.YES if score >= decision_threshold else Decision.NO


def apply_score_policy(
    sigma_phi: float,
    *,
    decision_threshold: float = 0.5,
    uncertainty_low: float = 0.45,
    uncertainty_high: float = 0.55,
) -> PolicyDecision:
    if not 0.0 <= sigma_phi <= 1.0:
        return operational_failure_decision(
            FailureType.NON_FINITE_SCORE,
            uncertainty_low=uncertainty_low,
            uncertainty_high=uncertainty_high,
        )
    if uncertainty_low > uncertainty_high:
        raise ValueError("uncertainty_low cannot exceed uncertainty_high")

    forced = threshold_score(sigma_phi, decision_threshold)
    abstain = uncertainty_low <= sigma_phi <= uncertainty_high
    policy = PolicyOutput.UNCERTAIN if abstain else PolicyOutput(forced.value)
    return PolicyDecision(
        sigma_phi=sigma_phi,
        forced_binary_prediction=forced,
        policy_output=policy,
        genuine_score_abstention=abstain,
        operational_failure=False,
        failure_type=None,
        uncertainty=UncertaintyFlags(
            is_uncertain=abstain,
            sigma_phi=sigma_phi,
            threshold_low=uncertainty_low,
            threshold_high=uncertainty_high,
            escalation_triggered=abstain,
        ),
    )


def operational_failure_decision(
    failure_type: FailureType,
    *,
    uncertainty_low: float = 0.45,
    uncertainty_high: float = 0.55,
) -> PolicyDecision:
    return PolicyDecision(
        sigma_phi=None,
        forced_binary_prediction=None,
        policy_output=PolicyOutput.ERROR,
        genuine_score_abstention=False,
        operational_failure=True,
        failure_type=failure_type,
        uncertainty=UncertaintyFlags(
            is_uncertain=False,
            sigma_phi=None,
            threshold_low=uncertainty_low,
            threshold_high=uncertainty_high,
            escalation_triggered=False,
        ),
    )


def policy_from_solver_output(
    output: SolverOutput,
    *,
    decision_threshold: float = 0.5,
    uncertainty_low: float = 0.45,
    uncertainty_high: float = 0.55,
) -> PolicyDecision:
    status_to_failure = {
        SolverStatus.SOLVER_NON_CONVERGENCE: FailureType.SOLVER_NON_CONVERGENCE,
        SolverStatus.INVALID_GRAPH: FailureType.INVALID_GRAPH,
        SolverStatus.NON_FINITE_SCORE: FailureType.NON_FINITE_SCORE,
        SolverStatus.SOLVER_ERROR: FailureType.SOLVER_ERROR,
    }
    if output.solver_status != SolverStatus.CONVERGED or not output.converged:
        return operational_failure_decision(
            status_to_failure.get(output.solver_status, FailureType.SOLVER_ERROR),
            uncertainty_low=uncertainty_low,
            uncertainty_high=uncertainty_high,
        )
    if output.sigma_phi is None:
        return operational_failure_decision(
            FailureType.SOLVER_ERROR,
            uncertainty_low=uncertainty_low,
            uncertainty_high=uncertainty_high,
        )
    return apply_score_policy(
        output.sigma_phi,
        decision_threshold=decision_threshold,
        uncertainty_low=uncertainty_low,
        uncertainty_high=uncertainty_high,
    )
