import pytest

from src.data.models import Decision
from src.pipeline.orchestrator import BaselineRunner


def config():
    return {
        "backend": "lmstudio",
        "lmstudio": {
            "model": "qwen/qwen3.6-35b-a3b",
            "max_tokens": 12000,
        },
        "baselines": {
            "max_tokens": 16000,
            "max_reasoning_sentences": 3,
        },
    }


def test_baseline_token_budget_is_separate(monkeypatch):
    captured = {}

    def fake_call(prompt, cfg, max_tokens=None):
        captured["prompt"] = prompt
        captured["max_tokens"] = max_tokens
        return "Answer: Yes"

    monkeypatch.setattr(
        "src.pipeline.orchestrator._llm.call_llm",
        fake_call,
    )

    runner = BaselineRunner(config())
    assert runner._call("test") == "Answer: Yes"
    assert captured["max_tokens"] == 16000


def test_parser_accepts_explicit_answer_with_period():
    assert (
        BaselineRunner.extract_decision(
            "Short reason.\nAnswer: Yes."
        )
        == Decision.YES
    )


def test_parser_rejects_conflicting_markers():
    with pytest.raises(ValueError, match="conflicting"):
        BaselineRunner.extract_decision(
            "Answer: Yes\nAnswer: No"
        )


def test_parser_rejects_implicit_negative_answer():
    with pytest.raises(ValueError):
        BaselineRunner.extract_decision(
            "The answer is probably negative."
        )
