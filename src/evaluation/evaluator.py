"""Report writer for revised forced, strict and selective evaluation."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from src.data.models import ADSSPrediction, BaselinePrediction
from src.evaluation.metrics import bootstrap_binary_ci, evaluate_predictions


def evaluate_and_write(
    predictions: Sequence[ADSSPrediction | BaselinePrediction],
    system_name: str,
    output_dir: str | Path,
    *,
    bootstrap_samples: int = 1000,
    bootstrap_seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    metrics = evaluate_predictions(predictions)
    valid = [p for p in predictions if p.gold_label in {"Yes", "No"} and p.forced_binary_prediction is not None]
    ci = bootstrap_binary_ci(
        [p.gold_label for p in valid],
        [p.forced_binary_prediction.value for p in valid],
        samples=bootstrap_samples,
        confidence=confidence,
        seed=bootstrap_seed,
    ) if valid else {"accuracy": (None, None), "macro_f1": (None, None)}
    report = {
        "system_name": system_name,
        "evaluation_policy": "forced_strict_selective",
        **metrics.__dict__,
        "forced": metrics.forced.__dict__,
        "selective": metrics.selective.__dict__ if metrics.selective else None,
        "forced_accuracy_ci": ci["accuracy"],
        "forced_macro_f1_ci": ci["macro_f1"],
    }
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    (output / f"{system_name}_metrics.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    with (output / f"{system_name}_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["case_id", "gold_label", "sigma_phi", "forced_binary_prediction", "policy_output", "genuine_score_abstention", "operational_failure", "failure_type"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for prediction in predictions:
            writer.writerow({
                "case_id": prediction.case_id,
                "gold_label": prediction.gold_label,
                "sigma_phi": prediction.sigma_phi,
                "forced_binary_prediction": prediction.forced_binary_prediction.value if prediction.forced_binary_prediction else None,
                "policy_output": prediction.policy_output.value,
                "genuine_score_abstention": getattr(prediction, "genuine_score_abstention", False),
                "operational_failure": prediction.operational_failure,
                "failure_type": prediction.failure_type.value if prediction.failure_type else None,
            })
    return report
