"""Integration tests for the revised ADSS pipeline using mocked LLM calls."""
from __future__ import annotations

import json
from unittest.mock import patch

from src.data.models import (
    Decision,
    HearsayExample,
    HITLIntervention,
    PolicyOutput,
    SolverStatus,
)


_COMBINED = json.dumps(
    {
        "case_id": "t1",
        "arguments": [
            {
                "id": "a1",
                "text": "Out-of-court statement.",
                "stance_to_claim": "support",
                "claim_relation": {
                    "type": "support",
                    "confidence": 0.9,
                    "justification": "Independent direct relation to phi.",
                },
                "legal_rule": "FRE 801(c)(1)",
                "evidence_span": None,
                "confidence": 0.9,
                "rubric": {
                    "legal_relevance": 0.9,
                    "factual_grounding": 0.8,
                    "specificity": 0.7,
                    "logical_coherence": 0.9,
                    "fre_801c_applicability": 0.9,
                },
                "tau": 0.85,
                "justification": "Strong argument.",
            },
            {
                "id": "a2",
                "text": "Offered for truth of matter asserted.",
                "stance_to_claim": "support",
                "claim_relation": {
                    "type": "support",
                    "confidence": 0.9,
                    "justification": "Independent direct relation to phi.",
                },
                "legal_rule": "FRE 801(c)(2)",
                "evidence_span": None,
                "confidence": 0.85,
                "rubric": {
                    "legal_relevance": 0.85,
                    "factual_grounding": 0.75,
                    "specificity": 0.7,
                    "logical_coherence": 0.85,
                    "fre_801c_applicability": 0.85,
                },
                "tau": 0.80,
                "justification": "Good argument.",
            },
        ],        "relations": [],
    }
)

_CFG = {
    "backend": "gemini",
    "gemini": {
        "model": "gemini-2.5-flash",
        "max_tokens": 4096,
        "temperature": 0.0,
    },
    "mining": {
        "max_arguments": 6,
        "min_confidence": 0.3,
        "include_neutral_relations": False,
        "max_retries": 1,
    },
    "qbaf": {
        "solver": "isbp",
        "max_iterations": 1000,
        "convergence_eps": 1e-6,
        "decision_threshold": 0.5,
        "uncertainty_band": [0.45, 0.55],
        "phi_initial_strength": 0.5,
    },
    "system": {"artifact_dir": "artifacts/revision_isbp/test_predictions"},
}

# Patch the module-level references actually used by the extractor/orchestrator.
_EXT = "src.mining.extractor._llm.call_llm"
_ORCH = "src.pipeline.orchestrator._llm.call_llm"


def test_full_pipeline_single_call():
    """One mocked LLM call produces a valid converged ISBP prediction."""
    call_count = 0

    def _mock(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return _COMBINED

    from src.pipeline.orchestrator import ADSSPipeline

    with patch(_EXT, side_effect=_mock):
        prediction = ADSSPipeline(_CFG).run_case(
            HearsayExample(
                case_id="t1",
                text="Witness said victim told him 'car was red'.",
                split="test",
            ),
            save_artifacts=False,
        )

    assert call_count == 1, f"Expected 1 LLM call, got {call_count}"
    assert prediction.case_id == "t1"
    assert prediction.operational_failure is False
    assert prediction.solver_output is not None
    assert prediction.solver_output.solver_status == SolverStatus.CONVERGED
    assert prediction.solver_output.converged is True
    assert prediction.sigma_phi is not None
    assert 0.0 <= prediction.sigma_phi <= 1.0
    assert prediction.forced_binary_prediction in {Decision.YES, Decision.NO}
    assert prediction.policy_output in {
        PolicyOutput.YES,
        PolicyOutput.NO,
        PolicyOutput.UNCERTAIN,
    }
    assert len(prediction.extraction.arguments) == 2
    assert len(prediction.strengths) == 2
    assert prediction.strengths[0].tau > 0.1


def test_hitl_edit_tau():
    """A HITL strength edit is recorded and triggers converged recomputation."""
    from src.pipeline.orchestrator import ADSSPipeline

    with patch(_EXT, return_value=_COMBINED):
        pipeline = ADSSPipeline(_CFG)
        prediction = pipeline.run_case(
            HearsayExample(
                case_id="t1",
                text="Witness test.",
                split="test",
            ),
            save_artifacts=False,
        )

    assert prediction.solver_output is not None
    assert prediction.solver_output.solver_status == SolverStatus.CONVERGED
    assert "a1" in prediction.solver_output.graph.nodes
    old_sigma = prediction.sigma_phi

    updated = pipeline.apply_hitl_intervention(
        prediction,
        HITLIntervention(
            intervention_type="edit_tau",
            target_id="a1",
            old_value=0.85,
            new_value=0.1,
        ),
    )

    assert updated.solver_output is not None
    assert updated.solver_output.solver_status == SolverStatus.CONVERGED
    assert updated.operational_failure is False
    assert updated.sigma_phi is not None
    assert updated.sigma_phi != old_sigma
    assert len(updated.hitl_interventions) == 1
    assert updated.hitl_interventions[0].recomputed_sigma_phi == updated.sigma_phi
    assert updated.hitl_interventions[0].recomputed_decision == updated.forced_binary_prediction


def test_baseline_cot():
    """A well-formed CoT response yields separate forced and policy outputs."""
    from src.pipeline.orchestrator import BaselineRunner

    response = "The statement is out-of-court and offered for truth.\nAnswer: Yes"
    with patch(_ORCH, return_value=response):
        result = BaselineRunner(_CFG).run_cot(
            HearsayExample(
                case_id="b1",
                text="test",
                split="test",
                label="Yes",
            ),
            decision_problem="Is the statement hearsay under FRE 801(c)?",
        )

    assert result.forced_binary_prediction == Decision.YES
    assert result.policy_output == PolicyOutput.YES
    assert result.operational_failure is False
    assert result.gold_label == "Yes"


def test_lmstudio_backend_routes_correctly():
    cfg_lmstudio = {
        **_CFG,
        "backend": "lmstudio",
        "lmstudio": {
            "model": "qwen/qwen3.6-35b-a3b",
            "base_url": "http://127.0.0.1:1234/v1",
            "max_tokens": 4096,
            "temperature": 0.0,
            "disable_thinking": True,
        },
    }

    import src.utils.lmstudio_client as lmstudio_client
    from src.pipeline.orchestrator import ADSSPipeline

    with patch.object(
        lmstudio_client,
        "call_lmstudio",
        return_value=_COMBINED,
    ) as mock_lmstudio:
        prediction = ADSSPipeline(cfg_lmstudio).run_case(
            HearsayExample(
                case_id="t2",
                text="test",
                split="test",
            ),
            save_artifacts=False,
        )

    assert mock_lmstudio.called
    assert prediction.operational_failure is False
    assert prediction.solver_output is not None
    assert prediction.solver_output.solver_status == SolverStatus.CONVERGED
    assert len(prediction.extraction.arguments) == 2
