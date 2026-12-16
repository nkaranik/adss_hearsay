import pytest
from src.data.models import Decision
from src.pipeline.orchestrator import BaselineRunner


def test_exact_answer_parser():
    assert BaselineRunner.extract_decision("Reasoning\nAnswer: Yes") == Decision.YES
    assert BaselineRunner.extract_decision("Answer: No") == Decision.NO


def test_malformed_baseline_is_not_silently_no():
    with pytest.raises(ValueError):
        BaselineRunner.extract_decision("The answer is probably negative.")
