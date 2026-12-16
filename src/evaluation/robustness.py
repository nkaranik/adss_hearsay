"""Deterministic robustness evaluation for ISBP."""
from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import json
from typing import Any

from src.data.models import ADSSPrediction, PolicyOutput, RelationType, SolverStatus
from src.evaluation.metrics import evaluate_predictions
from src.pipeline.policy import policy_from_solver_output


@dataclass
class RobustnessRecord:
    perturbation: str
    level: float
    n_total: int
    forced_accuracy: float
    forced_macro_f1: float
    strict_accuracy: float
    coverage: float
    selective_accuracy: float | None
    selective_macro_f1: float | None
    mean_absolute_score_shift: float
    decision_flip_rate: float
    convergence_rate: float
    operational_failure_rate: float


def _stable_seed(seed: int, perturbation: str, level: float) -> int:
    digest = hashlib.sha256(f"{seed}|{perturbation}|{level:.8f}".encode()).digest()
    return seed + int.from_bytes(digest[:4], "big")


def _argument_ids(graph) -> list[str]:
    return sorted(node_id for node_id, node in graph.nodes.items() if node_id != "phi" and not node.is_claim)


def perturb_graph(graph, perturbation: str, level: float, rng: random.Random, tau_noise_scale: float = 0.15):
    modified = graph.model_copy(deep=True)
    level = max(0.0, min(1.0, level))
    if perturbation == "argument_removal":
        ids = _argument_ids(modified); rng.shuffle(ids); removed = set(ids[:round(level * len(ids))])
        for node_id in removed: modified.nodes.pop(node_id, None)
        modified.edges = [edge for edge in modified.edges if edge.source not in removed and edge.target not in removed]
    elif perturbation == "relation_removal":
        edges = list(modified.edges); rng.shuffle(edges); removed = {id(edge) for edge in edges[:round(level * len(edges))]}
        modified.edges = [edge for edge in modified.edges if id(edge) not in removed]
    elif perturbation == "relation_polarity_flip":
        edges = list(modified.edges); rng.shuffle(edges)
        for edge in edges[:round(level * len(edges))]:
            edge.type = RelationType.ATTACK if edge.type == RelationType.SUPPORT else RelationType.SUPPORT
    elif perturbation == "tau_noise":
        for node_id in _argument_ids(modified):
            if rng.random() <= level:
                node = modified.nodes[node_id]
                node.tau = max(0.0, min(1.0, node.tau + rng.uniform(-tau_noise_scale, tau_noise_scale)))
                node.sigma = node.tau
    elif perturbation == "claim_alignment":
        direct = [edge for edge in modified.edges if edge.target == "phi"]
        rng.shuffle(direct)
        candidates = _argument_ids(modified)
        for edge in direct[:round(level * len(direct))]:
            alternatives = [node_id for node_id in candidates if node_id != edge.source]
            if alternatives: edge.target = rng.choice(alternatives)
    else:
        raise ValueError(f"Unknown perturbation: {perturbation}")
    return modified


def run_robustness_suite(predictions: list[ADSSPrediction], solver, cfg: dict, *, perturbations=("argument_removal", "relation_removal", "relation_polarity_flip", "tau_noise", "claim_alignment"), levels=(0.0, 0.1, 0.2, 0.3, 0.5), seed=42) -> list[RobustnessRecord]:
    usable = [p for p in predictions if not p.operational_failure and p.solver_output and p.solver_output.solver_status == SolverStatus.CONVERGED and p.sigma_phi is not None and p.gold_label in {"Yes", "No"}]
    qbaf = cfg.get("qbaf", {}); threshold = float(qbaf.get("decision_threshold", .5)); low, high = qbaf.get("uncertainty_band", [.45, .55])
    results = []
    for perturbation in perturbations:
        for level in levels:
            rng = random.Random(_stable_seed(seed, perturbation, level)); revised = []; shifts = []; flips = 0; converged = 0
            for prediction in usable:
                graph = perturb_graph(prediction.solver_output.graph, perturbation, level, rng)
                output = solver.solve(graph, prediction.case_id)
                clone = prediction.model_copy(deep=True); clone.solver_output = output
                policy = policy_from_solver_output(output, decision_threshold=threshold, uncertainty_low=low, uncertainty_high=high)
                clone.sigma_phi = policy.sigma_phi; clone.forced_binary_prediction = policy.forced_binary_prediction; clone.policy_output = policy.policy_output
                clone.genuine_score_abstention = policy.genuine_score_abstention; clone.operational_failure = policy.operational_failure; clone.failure_type = policy.failure_type; clone.uncertainty = policy.uncertainty
                if output.solver_status == SolverStatus.CONVERGED:
                    converged += 1; shifts.append(abs(prediction.sigma_phi - output.sigma_phi))
                    flips += int(policy.forced_binary_prediction != prediction.forced_binary_prediction)
                revised.append(clone)
            metrics = evaluate_predictions(revised)
            results.append(RobustnessRecord(
                perturbation, level, len(revised), metrics.forced.accuracy, metrics.forced.macro_f1, metrics.strict_accuracy, metrics.coverage,
                metrics.selective.accuracy if metrics.selective else None, metrics.selective.macro_f1 if metrics.selective else None,
                sum(shifts)/len(shifts) if shifts else 0.0, flips/len(usable) if usable else 0.0, converged/len(usable) if usable else 0.0, metrics.operational_failure_rate,
            ))
    return results


def write_robustness_report(results: list[RobustnessRecord], output_dir: str | Path) -> None:
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True); rows = [asdict(row) for row in results]
    (output / "robustness_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with (output / "robustness_results.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
