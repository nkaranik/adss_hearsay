"""Forced, strict, and selective evaluation without abstention coercion."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from random import Random
from typing import Iterable, Optional, Sequence

from src.data.models import ADSSPrediction, BaselinePrediction, Decision, PolicyOutput

LABELS = ("No", "Yes")


@dataclass(frozen=True)
class BinaryMetrics:
    accuracy: float
    macro_f1: float
    per_class: dict[str, dict[str, float | int]]
    confusion_matrix: list[list[int]]
    n: int


@dataclass(frozen=True)
class EvaluationMetrics:
    n_total: int
    n_valid_forced: int
    n_genuine_abstentions: int
    n_operational_failures: int
    forced: BinaryMetrics
    strict_accuracy: float
    abstention_rate: float
    operational_failure_rate: float
    coverage: float
    selective: Optional[BinaryMetrics]
    selective_error_rate: Optional[float]
    false_certainty_count: int
    false_certainty_rate: float


def _binary(gold: Sequence[str], predicted: Sequence[str]) -> BinaryMetrics:
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted lengths differ")
    n = len(gold)
    matrix = [[0, 0], [0, 0]]
    index = {label: i for i, label in enumerate(LABELS)}
    for actual, guess in zip(gold, predicted):
        if actual not in index or guess not in index:
            raise ValueError(f"Non-binary label: gold={actual!r}, predicted={guess!r}")
        matrix[index[actual]][index[guess]] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    for idx, label in enumerate(LABELS):
        tp = matrix[idx][idx]
        fp = sum(matrix[row][idx] for row in range(2) if row != idx)
        fn = sum(matrix[idx][column] for column in range(2) if column != idx)
        support = sum(matrix[idx])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        f1_values.append(f1)
    accuracy = sum(matrix[i][i] for i in range(2)) / n if n else 0.0
    return BinaryMetrics(
        accuracy=accuracy,
        macro_f1=sum(f1_values) / 2.0,
        per_class=per_class,
        confusion_matrix=matrix,
        n=n,
    )


def evaluate_predictions(predictions: Sequence[ADSSPrediction | BaselinePrediction]) -> EvaluationMetrics:
    rows = [prediction for prediction in predictions if prediction.gold_label in LABELS]
    n_total = len(rows)
    valid_forced = [row for row in rows if row.forced_binary_prediction is not None]
    forced = _binary(
        [row.gold_label for row in valid_forced],
        [row.forced_binary_prediction.value for row in valid_forced],
    )
    abstentions = [row for row in rows if getattr(row, "genuine_score_abstention", False)]
    failures = [row for row in rows if row.operational_failure]
    retained = [
        row for row in rows
        if row.policy_output in {PolicyOutput.YES, PolicyOutput.NO}
        and not row.operational_failure
    ]
    selective = _binary(
        [row.gold_label for row in retained],
        [row.policy_output.value for row in retained],
    ) if retained else None

    strict_correct = sum(
        1 for row in rows
        if row.policy_output in {PolicyOutput.YES, PolicyOutput.NO}
        and row.policy_output.value == row.gold_label
    )
    false_certainties = sum(
        1 for row in retained if row.policy_output.value != row.gold_label
    )
    return EvaluationMetrics(
        n_total=n_total,
        n_valid_forced=len(valid_forced),
        n_genuine_abstentions=len(abstentions),
        n_operational_failures=len(failures),
        forced=forced,
        strict_accuracy=strict_correct / n_total if n_total else 0.0,
        abstention_rate=len(abstentions) / n_total if n_total else 0.0,
        operational_failure_rate=len(failures) / n_total if n_total else 0.0,
        coverage=len(retained) / n_total if n_total else 0.0,
        selective=selective,
        selective_error_rate=(1.0 - selective.accuracy) if selective else None,
        false_certainty_count=false_certainties,
        false_certainty_rate=false_certainties / n_total if n_total else 0.0,
    )


def bootstrap_binary_ci(
    gold: Sequence[str],
    predicted: Sequence[str],
    *,
    samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    if len(gold) != len(predicted) or not gold:
        raise ValueError("bootstrap requires equal non-empty vectors")
    rng = Random(seed)
    acc: list[float] = []
    f1: list[float] = []
    n = len(gold)
    for _ in range(samples):
        indices = [rng.randrange(n) for _ in range(n)]
        metrics = _binary([gold[i] for i in indices], [predicted[i] for i in indices])
        acc.append(metrics.accuracy)
        f1.append(metrics.macro_f1)
    acc.sort(); f1.sort()
    alpha = (1.0 - confidence) / 2.0
    low = max(0, min(samples - 1, int(alpha * samples)))
    high = max(0, min(samples - 1, int((1.0 - alpha) * samples) - 1))
    return {"accuracy": (acc[low], acc[high]), "macro_f1": (f1[low], f1[high])}


def mcnemar_exact(
    gold: Sequence[str],
    prediction_a: Sequence[str],
    prediction_b: Sequence[str],
) -> dict[str, float | int | str]:
    if not (len(gold) == len(prediction_a) == len(prediction_b)):
        raise ValueError("McNemar vectors must have equal length")
    b = sum(a != y and c == y for y, a, c in zip(gold, prediction_a, prediction_b))
    c = sum(a == y and c_ != y for y, a, c_ in zip(gold, prediction_a, prediction_b))
    discordant = b + c
    corrected = ((abs(b - c) - 1.0) ** 2 / discordant) if discordant else 0.0
    # Exact two-sided binomial p-value for p=.5, computed without SciPy.
    if discordant == 0:
        exact_p = 1.0
    else:
        from math import comb
        tail = sum(comb(discordant, k) for k in range(0, min(b, c) + 1)) / (2 ** discordant)
        exact_p = min(1.0, 2.0 * tail)
    return {
        "prediction_policy": "forced_binary",
        "n01_b": b,
        "n10_c": c,
        "discordant": discordant,
        "continuity_corrected_statistic": corrected,
        "exact_two_sided_binomial_p": exact_p,
    }
