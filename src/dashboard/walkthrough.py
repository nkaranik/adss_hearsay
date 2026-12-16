"""Recompute the manuscript's specified inputs with the current graph builder."""
from pathlib import Path

from src.data.models import ADSSPrediction, ExtractionResult
from src.pipeline.policy import policy_from_solver_output
from src.qbaf.graph import build_qbaf
from src.qbaf.solver import get_solver


def lumbar_walkthrough():
    path = Path(__file__).parent / "examples" / "lumbar.json"
    case = ExtractionResult.model_validate_json(path.read_bytes())
    # For this specified input the builder takes tau from argument.confidence.
    graph = build_qbaf(case, [], graph_policy="explicit_target")
    output = get_solver("isbp").solve(graph, case.case_id)
    policy = policy_from_solver_output(output)
    return ADSSPrediction(
        case_id=case.case_id, input_text=case.input_text, phi_text=case.claim.text,
        extraction=case, solver_output=output, **vars(policy),
    )


def replay_qwen():
    """Rebuild the published graph from the exported Qwen extraction and strengths."""
    path = Path(__file__).parent / "examples" / "lumbar_qwen.json"
    saved = ADSSPrediction.model_validate_json(path.read_bytes())
    graph = build_qbaf(saved.extraction, saved.strengths, graph_policy="explicit_target")
    output = get_solver("isbp").solve(graph, saved.case_id)
    policy = policy_from_solver_output(output)
    return ADSSPrediction(
        case_id=saved.case_id, input_text=saved.input_text, phi_text=saved.phi_text,
        extraction=saved.extraction, strengths=saved.strengths, solver_output=output,
        **vars(policy),
    )
