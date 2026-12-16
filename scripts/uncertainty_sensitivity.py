"""Re-evaluate saved valid scores across uncertainty bands.

Input: JSON list of revised prediction objects. Operational failures remain
failures for every band and are never converted into abstentions.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.data.models import ADSSPrediction
from src.evaluation.metrics import evaluate_predictions
from src.pipeline.policy import apply_score_policy

BANDS = [(None, None), (0.49, 0.51), (0.475, 0.525), (0.45, 0.55), (0.40, 0.60)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    records = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    original = [ADSSPrediction.model_validate(record) for record in records]
    rows = []
    for low, high in BANDS:
        revised = []
        for prediction in original:
            clone = prediction.model_copy(deep=True)
            if clone.operational_failure or clone.sigma_phi is None:
                revised.append(clone); continue
            if low is None:
                from src.data.models import PolicyOutput
                from src.pipeline.policy import threshold_score
                forced = threshold_score(clone.sigma_phi)
                clone.forced_binary_prediction = forced
                clone.policy_output = PolicyOutput(forced.value)
                clone.genuine_score_abstention = False
                clone.uncertainty.is_uncertain = False
                clone.uncertainty.escalation_triggered = False
            else:
                policy = apply_score_policy(clone.sigma_phi, uncertainty_low=low, uncertainty_high=high)
                clone.forced_binary_prediction = policy.forced_binary_prediction
                clone.policy_output = policy.policy_output
                clone.genuine_score_abstention = policy.genuine_score_abstention
                clone.uncertainty = policy.uncertainty
            revised.append(clone)
        metrics = evaluate_predictions(revised)
        rows.append({
            "band": "forced_choice" if low is None else f"[{low},{high}]",
            "genuine_abstentions": metrics.n_genuine_abstentions,
            "coverage": metrics.coverage,
            "strict_accuracy": metrics.strict_accuracy,
            "selective_accuracy": metrics.selective.accuracy if metrics.selective else None,
            "selective_macro_f1": metrics.selective.macro_f1 if metrics.selective else None,
            "false_certainty_rate": metrics.false_certainty_rate,
            "operational_failures": metrics.n_operational_failures,
            "operational_failure_rate": metrics.operational_failure_rate,
        })
    output = Path(args.out); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    main()
