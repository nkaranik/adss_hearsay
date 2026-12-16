"""Diagnostic error taxonomy separating reasoning errors from operations."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.data.models import ADSSPrediction, PolicyOutput, RelationType

CATEGORIES = (
    "argument_omission", "relation_wrong_polarity", "relation_wrong_target",
    "missing_edge", "spurious_edge", "wrong_claim_alignment",
    "strength_miscalibration", "genuine_uncertainty_failure",
    "operational_failure", "non_convergence",
)


@dataclass
class ErrorCase:
    case_id: str
    gold_label: str | None
    predicted_label: str | None
    sigma_phi: float | None
    category: str
    reason: str
    failure_type: str | None = None


def categorize_error(prediction: ADSSPrediction, band=(.45, .55)) -> ErrorCase | None:
    failure = prediction.failure_type.value if prediction.failure_type else None
    if prediction.operational_failure:
        category = "non_convergence" if failure == "solver_non_convergence" else "operational_failure"
        return ErrorCase(prediction.case_id, prediction.gold_label, None, None, category, prediction.failure_message or failure or "Operational failure", failure)
    if prediction.gold_label not in {"Yes", "No"} or prediction.forced_binary_prediction is None: return None
    if prediction.forced_binary_prediction.value == prediction.gold_label: return None
    args = prediction.extraction.arguments; relations = prediction.extraction.relations; sigma = prediction.sigma_phi
    if prediction.genuine_score_abstention:
        return ErrorCase(prediction.case_id, prediction.gold_label, prediction.forced_binary_prediction.value, sigma, "genuine_uncertainty_failure", "Forced decision is incorrect and the valid score lies inside the abstention band.")
    if not args:
        category, reason = "argument_omission", "No arguments were retained."
    elif not relations:
        category, reason = "missing_edge", "No relations were retained."
    elif any(r.target not in {"phi", *(a.id for a in args)} for r in relations):
        category, reason = "relation_wrong_target", "At least one relation targets a missing node."
    elif not any(r.target == "phi" for r in relations):
        category, reason = "wrong_claim_alignment", "No argument is directly aligned with the target claim."
    else:
        direct = [r for r in relations if r.target == "phi" and r.type in {RelationType.SUPPORT, RelationType.ATTACK}]
        if len(direct) > len(args):
            category, reason = "spurious_edge", "The graph contains more direct claim edges than retained arguments."
        elif prediction.strengths and (sum(s.tau for s in prediction.strengths)/len(prediction.strengths) < .2 or sum(s.tau for s in prediction.strengths)/len(prediction.strengths) > .95):
            category, reason = "strength_miscalibration", "Mean intrinsic strength is extreme in an incorrect prediction."
        else:
            category, reason = "relation_wrong_polarity", "Diagnostic fallback: direct relation polarity is implicated; manual adjudication is required."
    return ErrorCase(prediction.case_id, prediction.gold_label, prediction.forced_binary_prediction.value, sigma, category, reason, failure)


def analyse_errors(predictions: list[ADSSPrediction]) -> tuple[list[ErrorCase], dict[str, float]]:
    errors = [case for prediction in predictions if (case := categorize_error(prediction)) is not None]
    denominator = len(errors) or 1
    return errors, {category: sum(case.category == category for case in errors)/denominator for category in CATEGORIES}


def write_error_report(errors: list[ErrorCase], proportions: dict[str, float], output_dir: str | Path) -> None:
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True); rows = [asdict(error) for error in errors]
    (output / "error_analysis.json").write_text(json.dumps({"proportions": proportions, "errors": rows}, indent=2), encoding="utf-8")
    if rows:
        with (output / "error_cases.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
