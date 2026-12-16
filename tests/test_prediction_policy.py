import pytest
from pydantic import ValidationError

from src.data.models import (
    ADSSPrediction,
    ClaimNode,
    Decision,
    ExtractionResult,
    FailureType,
    PolicyOutput,
)


def extraction():
    return ExtractionResult(case_id="c", input_text="x", claim=ClaimNode(text="q"))


def test_operational_failure_is_not_uncertain():
    prediction = ADSSPrediction(
        case_id="c",
        input_text="x",
        extraction=extraction(),
        policy_output=PolicyOutput.ERROR,
        operational_failure=True,
        failure_type=FailureType.PARSE_ERROR,
    )
    assert prediction.sigma_phi is None
    assert not prediction.genuine_score_abstention
    assert prediction.policy_is_correct() is None


def test_genuine_abstention_keeps_forced_prediction_separate():
    prediction = ADSSPrediction(
        case_id="c",
        input_text="x",
        gold_label="No",
        extraction=extraction(),
        sigma_phi=0.51,
        forced_binary_prediction=Decision.YES,
        policy_output=PolicyOutput.UNCERTAIN,
        genuine_score_abstention=True,
    )
    assert prediction.forced_is_correct() is False
    assert prediction.policy_is_correct() is None
    assert prediction.is_correct() is None


def test_failure_cannot_carry_sigma_half():
    with pytest.raises(ValidationError):
        ADSSPrediction(
            case_id="c",
            input_text="x",
            extraction=extraction(),
            sigma_phi=0.5,
            policy_output=PolicyOutput.ERROR,
            operational_failure=True,
            failure_type=FailureType.SOLVER_ERROR,
        )
