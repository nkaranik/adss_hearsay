"""Canonical simulated contestability evaluation for converged ISBP graphs."""
from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.data.models import ADSSPrediction, Decision, RelationType, SolverStatus


@dataclass
class SimulationDetail:
    case_id: str
    regime: str
    original_decision: str
    new_decision: str
    gold_label: str
    original_sigma: float
    new_sigma: float
    flipped: bool
    corrective: bool
    harmful: bool
    neutral: bool
    edits_used: int
    score_shift: float
    solver_status: str


@dataclass
class ContestabilityMetrics:
    regime: str
    n_total: int
    decision_flip_rate: float
    corrective_flip_rate: float
    harmful_flip_rate: float
    neutral_intervention_rate: float
    minimal_edit_count: float
    score_shift_magnitude: float
    details: list[SimulationDetail] = field(default_factory=list)


def _forced(score: float, threshold: float) -> Decision:
    return Decision.YES if score >= threshold else Decision.NO


def _apply_oracle(graph, gold: str, edit_index: int) -> bool:
    desired_support = gold == "Yes"
    direct_edges = [edge for edge in graph.edges if edge.target == "phi"]
    counter_edges = [edge for edge in direct_edges if (edge.type == RelationType.ATTACK) == desired_support]
    if counter_edges:
        counter_edges.sort(key=lambda edge: (-graph.nodes[edge.source].tau, edge.source))
        edge = counter_edges[edit_index % len(counter_edges)]
        edge.type = RelationType.SUPPORT if desired_support else RelationType.ATTACK
        return True
    candidates = sorted((node_id for node_id in graph.nodes if node_id != "phi"), key=lambda node_id: (-graph.nodes[node_id].tau, node_id))
    if not candidates: return False
    node = graph.nodes[candidates[edit_index % len(candidates)]]
    node.tau = 1.0 if desired_support else 0.0; node.sigma = node.tau
    return True


def _apply_confidence(graph, rng: random.Random) -> bool:
    candidates = [(edge.confidence, "edge", edge) for edge in graph.edges]
    candidates += [(abs(graph.nodes[node_id].tau - .5), "node", graph.nodes[node_id]) for node_id in graph.nodes if node_id != "phi"]
    if not candidates: return False
    candidates.sort(key=lambda item: item[0]); _, kind, obj = candidates[0]
    if kind == "edge": obj.type = RelationType.ATTACK if obj.type == RelationType.SUPPORT else RelationType.SUPPORT
    else: obj.tau = 0.0 if rng.random() < .5 else 1.0; obj.sigma = obj.tau
    return True


def simulate_one(prediction: ADSSPrediction, solver, cfg: dict, regime: str, max_edits: int, seed: int) -> SimulationDetail | None:
    if prediction.operational_failure or prediction.solver_output is None or prediction.solver_output.solver_status != SolverStatus.CONVERGED or prediction.forced_binary_prediction is None or prediction.sigma_phi is None or prediction.gold_label not in {"Yes", "No"}: return None
    threshold = float(cfg.get("qbaf", {}).get("decision_threshold", .5)); rng = random.Random(seed); graph = prediction.solver_output.graph.model_copy(deep=True)
    original = prediction.forced_binary_prediction; new_decision = original; new_sigma = prediction.sigma_phi; edits = 0; status = SolverStatus.CONVERGED
    for index in range(max_edits):
        applied = _apply_oracle(graph, prediction.gold_label, index) if regime == "oracle" else _apply_confidence(graph, rng)
        if not applied: break
        edits += 1; output = solver.solve(graph, prediction.case_id); status = output.solver_status
        if status != SolverStatus.CONVERGED or output.sigma_phi is None: break
        new_sigma = output.sigma_phi; new_decision = _forced(new_sigma, threshold)
        if new_decision != original: break
    flipped = status == SolverStatus.CONVERGED and new_decision != original
    originally_correct = original.value == prediction.gold_label; newly_correct = new_decision.value == prediction.gold_label
    corrective = flipped and (not originally_correct) and newly_correct
    harmful = flipped and originally_correct and (not newly_correct)
    neutral = not corrective and not harmful
    return SimulationDetail(prediction.case_id, regime, original.value, new_decision.value, prediction.gold_label, prediction.sigma_phi, new_sigma, flipped, corrective, harmful, neutral, edits, abs(new_sigma - prediction.sigma_phi), status.value)


def run_contestability_simulation(predictions: list[ADSSPrediction], solver, cfg: dict, regime: str, max_edits: int = 3, seed: int = 42) -> ContestabilityMetrics:
    details = [detail for index, prediction in enumerate(predictions) if (detail := simulate_one(prediction, solver, cfg, regime, max_edits, seed + index)) is not None]
    n = len(details); flipped = [d for d in details if d.flipped]
    return ContestabilityMetrics(
        regime, n,
        sum(d.flipped for d in details)/n if n else 0.0,
        sum(d.corrective for d in details)/n if n else 0.0,
        sum(d.harmful for d in details)/n if n else 0.0,
        sum(d.neutral for d in details)/n if n else 0.0,
        sum(d.edits_used for d in flipped)/len(flipped) if flipped else 0.0,
        sum(d.score_shift for d in details)/n if n else 0.0,
        details,
    )


def write_contestability_report(results: list[ContestabilityMetrics], output_dir: str | Path) -> None:
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    (output / "contestability_metrics.json").write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    rows = [{k: v for k, v in asdict(result).items() if k != "details"} for result in results]
    with (output / "contestability_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
