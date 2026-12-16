from src.data.models import (
    ADSSPrediction, ClaimNode, Decision, ExtractionResult, FailureType, PolicyOutput,
)
from src.evaluation.metrics import evaluate_predictions, mcnemar_exact
from src.pipeline.policy import apply_score_policy, operational_failure_decision


def extraction(case_id):
    return ExtractionResult(case_id=case_id, input_text="x", claim=ClaimNode(text="q"))


def prediction(case_id, gold, score, low=.45, high=.55):
    policy = apply_score_policy(score, uncertainty_low=low, uncertainty_high=high)
    return ADSSPrediction(
        case_id=case_id, input_text="x", gold_label=gold, extraction=extraction(case_id),
        sigma_phi=score, forced_binary_prediction=policy.forced_binary_prediction,
        policy_output=policy.policy_output, genuine_score_abstention=policy.genuine_score_abstention,
        uncertainty=policy.uncertainty,
    )


def test_forced_strict_selective_are_separate():
    rows = [
        prediction("a", "Yes", .9),
        prediction("b", "No", .49),  # valid forced No, policy abstention
        prediction("c", "No", .8),   # false certainty
    ]
    metrics = evaluate_predictions(rows)
    assert metrics.forced.n == 3
    assert metrics.n_genuine_abstentions == 1
    assert metrics.coverage == 2/3
    assert metrics.strict_accuracy == 1/3
    assert metrics.selective.accuracy == .5
    assert metrics.false_certainty_count == 1


def test_failure_is_not_abstention():
    failure = ADSSPrediction(
        case_id="f", input_text="x", gold_label="No", extraction=extraction("f"),
        policy_output=PolicyOutput.ERROR, operational_failure=True,
        failure_type=FailureType.PARSE_ERROR,
    )
    metrics = evaluate_predictions([failure])
    assert metrics.n_genuine_abstentions == 0
    assert metrics.n_operational_failures == 1
    assert metrics.coverage == 0


def test_mcnemar_exact_fields():
    result = mcnemar_exact(
        ["Yes", "Yes", "No", "No"],
        ["Yes", "No", "No", "Yes"],
        ["Yes", "Yes", "Yes", "No"],
    )
    assert result["prediction_policy"] == "forced_binary"
    assert result["n01_b"] == 2
    assert result["n10_c"] == 1
