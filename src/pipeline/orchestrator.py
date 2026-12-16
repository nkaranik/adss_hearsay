"""End-to-end ADSS pipeline using ISBP and explicit failure semantics."""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.baselines.direct_strength_aggregation import direct_strength_aggregation
from src.data.models import (
    ADSSPrediction,
    BaselinePrediction,
    ClaimNode,
    Decision,
    ExtractionResult,
    FailureType,
    HearsayExample,
    HITLIntervention,
    PolicyOutput,
    QBAFEdge,
    RelationType,
    SolverStatus,
    SolverType,
)
from src.mining.extractor import ArgumentExtractor, _DEFAULT_DECISION
from src.pipeline.policy import policy_from_solver_output
from src.qbaf.graph import build_qbaf
from src.qbaf.solver import get_solver
from src.scoring.strength import StrengthAttributor
import src.utils.llm_client as _llm

logger = logging.getLogger(__name__)
_GENERIC_FALLBACK_DECISION = "Infer the main yes/no decision from the case."


def _solver_from_cfg(cfg: dict):
    qbaf = cfg.get("qbaf", {})
    return get_solver(
        qbaf.get("solver", "isbp"),
        tolerance=float(qbaf.get("convergence_eps", 1e-6)),
        max_iterations=int(qbaf.get("max_iterations", 1000)),
    )


def _failure_type_from_message(message: str, stage: str = "extraction") -> FailureType:
    lowered = (message or "").lower()
    if "timeout" in lowered or "timed out" in lowered:
        return {
            "extraction": FailureType.EXTRACTION_TIMEOUT,
            "relation": FailureType.RELATION_TIMEOUT,
            "strength": FailureType.STRENGTH_TIMEOUT,
        }.get(stage, FailureType.OTHER_OPERATIONAL_FAILURE)
    if "validation" in lowered:
        return FailureType.SCHEMA_VALIDATION_ERROR
    if "parse" in lowered or "json" in lowered or "truncated" in lowered:
        return FailureType.PARSE_ERROR
    return FailureType.OTHER_OPERATIONAL_FAILURE


def _error_prediction(
    example: HearsayExample,
    error: Exception | str,
    failure_type: FailureType | None = None,
) -> ADSSPrediction:
    message = str(error)
    return ADSSPrediction(
        case_id=example.case_id,
        input_text=example.text,
        gold_label=example.label,
        extraction=ExtractionResult(
            case_id=example.case_id,
            input_text=example.text,
            claim=ClaimNode(text=example.decision_question or ""),
            parse_error=message,
        ),
        policy_output=PolicyOutput.ERROR,
        operational_failure=True,
        failure_type=failure_type or _failure_type_from_message(message),
        failure_message=message,
    )


class ADSSPipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.extractor = ArgumentExtractor(cfg)
        self.attributor = StrengthAttributor(cfg)
        self.solver = _solver_from_cfg(cfg)
        self.artifact_dir = Path(
            cfg.get("system", {}).get(
                "artifact_dir",
                "artifacts/revision_isbp/predictions",
            )
        )
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "ADSSPipeline ready. Backend: %s; solver=isbp",
            _llm.backend_label(cfg),
        )

    def run_case(
        self,
        example: HearsayExample,
        decision_problem: str | None = None,
        save_artifacts: bool = True,
    ) -> ADSSPrediction:
        decision_problem = (
            decision_problem
            or example.decision_question
            or _DEFAULT_DECISION
            or ""
        ).strip() or _GENERIC_FALLBACK_DECISION

        extraction, prefilled = self.extractor.extract_combined(
            case_id=example.case_id,
            narrative=example.text,
            decision_problem=decision_problem,
        )
        if extraction.parse_error:
            prediction = _error_prediction(
                example,
                extraction.parse_error,
                _failure_type_from_message(extraction.parse_error),
            )
            prediction.extraction = extraction
            if save_artifacts:
                self._save(prediction)
            return prediction

        try:
            strengths = self.attributor.score_all(extraction, prefilled)
        except Exception as exc:
            prediction = _error_prediction(
                example,
                exc,
                _failure_type_from_message(str(exc), "strength"),
            )
            prediction.extraction = extraction
            if save_artifacts:
                self._save(prediction)
            return prediction

        qbaf = self.cfg.get("qbaf", {})
        graph = build_qbaf(
            extraction,
            strengths,
            float(qbaf.get("phi_initial_strength", 0.5)),
            SolverType.ISBP,
            graph_policy=str(qbaf.get("graph_policy", "explicit_target")),
            direct_claim_relation_min_confidence=float(
                qbaf.get("direct_claim_relation_min_confidence", 0.5)
            ),
        )
        solver_output = self.solver.solve(graph, example.case_id)
        low, high = qbaf.get("uncertainty_band", [0.45, 0.55])
        policy = policy_from_solver_output(
            solver_output,
            decision_threshold=float(qbaf.get("decision_threshold", 0.5)),
            uncertainty_low=float(low),
            uncertainty_high=float(high),
        )
        prediction = ADSSPrediction(
            case_id=example.case_id,
            input_text=example.text,
            phi_text=extraction.claim.text,
            gold_label=example.label,
            extraction=extraction,
            strengths=strengths,
            solver_output=solver_output,
            sigma_phi=policy.sigma_phi,
            forced_binary_prediction=policy.forced_binary_prediction,
            policy_output=policy.policy_output,
            genuine_score_abstention=policy.genuine_score_abstention,
            operational_failure=policy.operational_failure,
            failure_type=policy.failure_type,
            failure_message=solver_output.error_message,
            uncertainty=policy.uncertainty,
        )
        if save_artifacts:
            self._save(prediction)
        return prediction

    def _save(self, prediction: ADSSPrediction) -> None:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", prediction.case_id)
        (self.artifact_dir / f"{safe}_prediction.json").write_text(
            prediction.model_dump_json(indent=2),
            encoding="utf-8",
        )

    def apply_hitl_intervention(
        self,
        prediction: ADSSPrediction,
        intervention: HITLIntervention,
    ) -> ADSSPrediction:
        intervention.timestamp = datetime.now(timezone.utc).isoformat()
        if (
            prediction.solver_output is None
            or prediction.solver_output.solver_status != SolverStatus.CONVERGED
        ):
            return prediction

        prediction.pre_hitl_decision = (
            prediction.pre_hitl_decision
            or prediction.forced_binary_prediction
        )
        graph = prediction.solver_output.graph.model_copy(deep=True)
        target = intervention.target_id

        if intervention.intervention_type == "edit_tau" and target in graph.nodes:
            intervention.old_value = graph.nodes[target].tau
            graph.nodes[target].tau = max(
                0.0,
                min(1.0, float(intervention.new_value)),
            )
            graph.nodes[target].sigma = graph.nodes[target].tau
        elif intervention.intervention_type in {"flip_edge", "delete_edge"}:
            source, destination = (target.replace("β†’", "→").split("→") + [""])[:2]
            if intervention.intervention_type == "flip_edge":
                for edge in graph.edges:
                    if edge.source == source and edge.target == destination:
                        intervention.old_value = edge.type.value
                        edge.type = (
                            RelationType.ATTACK
                            if edge.type == RelationType.SUPPORT
                            else RelationType.SUPPORT
                        )
                        break
            else:
                graph.edges = [
                    edge
                    for edge in graph.edges
                    if not (
                        edge.source == source
                        and edge.target == destination
                    )
                ]
        elif intervention.intervention_type == "add_edge":
            graph.edges.append(QBAFEdge(**dict(intervention.new_value)))

        output = self.solver.solve(graph, prediction.case_id)
        qbaf = self.cfg.get("qbaf", {})
        low, high = qbaf.get("uncertainty_band", [0.45, 0.55])
        policy = policy_from_solver_output(
            output,
            decision_threshold=float(qbaf.get("decision_threshold", 0.5)),
            uncertainty_low=float(low),
            uncertainty_high=float(high),
        )
        intervention.recomputed_sigma_phi = policy.sigma_phi
        intervention.recomputed_decision = policy.forced_binary_prediction
        prediction.solver_output = output
        prediction.sigma_phi = policy.sigma_phi
        prediction.forced_binary_prediction = policy.forced_binary_prediction
        prediction.policy_output = policy.policy_output
        prediction.genuine_score_abstention = policy.genuine_score_abstention
        prediction.operational_failure = policy.operational_failure
        prediction.failure_type = policy.failure_type
        prediction.uncertainty = policy.uncertainty
        prediction.hitl_interventions.append(intervention)
        return prediction


class BaselineRunner:
    def __init__(
        self,
        cfg: dict,
        few_shot_manifest: dict[str, Any] | None = None,
    ):
        self.cfg = cfg
        self.few_shot_manifest = few_shot_manifest or {}

    def _call(self, prompt: str) -> str:
        baseline_cfg = self.cfg.get("baselines", {})
        max_tokens = int(baseline_cfg.get("max_tokens", 16000))
        return _llm.call_llm(
            prompt,
            self.cfg,
            max_tokens=max_tokens,
        )

    @staticmethod
    def extract_decision(text: str) -> Decision:
        matches = re.findall(
            r"(?im)^\s*Answer:\s*(Yes|No)\s*[.!]?\s*$",
            text or "",
        )
        if not matches:
            raise ValueError(
                "Baseline response does not contain an explicit final "
                "'Answer: Yes' or 'Answer: No' line."
            )

        normalized = [match.lower() for match in matches]
        if len(set(normalized)) > 1:
            raise ValueError(
                "Baseline response contains conflicting explicit Answer markers."
            )

        return Decision.YES if normalized[-1] == "yes" else Decision.NO

    def _baseline_prediction(
        self,
        example: HearsayExample,
        name: str,
        prompt: str,
    ) -> BaselinePrediction:
        try:
            raw = self._call(prompt)
            decision = self.extract_decision(raw)
            return BaselinePrediction(
                case_id=example.case_id,
                baseline_name=name,
                forced_binary_prediction=decision,
                policy_output=PolicyOutput(decision.value),
                raw_response=raw,
                gold_label=example.label,
            )
        except Exception as exc:
            return BaselinePrediction(
                case_id=example.case_id,
                baseline_name=name,
                policy_output=PolicyOutput.ERROR,
                raw_response="",
                gold_label=example.label,
                operational_failure=True,
                failure_type=_failure_type_from_message(str(exc)),
                failure_message=str(exc),
            )

    def _reasoning_limit(self) -> int:
        return int(
            self.cfg.get("baselines", {}).get(
                "max_reasoning_sentences",
                3,
            )
        )

    def run_cot(
        self,
        example: HearsayExample,
        decision_problem: str,
    ) -> BaselinePrediction:
        prompt = (
            f"case_id: {example.case_id}\n"
            "system_name: zero_shot_cot\n"
            "Solve the following binary decision problem.\n"
            f"Use at most {self._reasoning_limit()} short reasoning sentences.\n"
            "End with exactly one separate line containing either:\n"
            "Answer: Yes\n"
            "or:\n"
            "Answer: No\n\n"
            f"Decision problem: {decision_problem}\n\n"
            f"Case:\n{example.text}\n\n"
        )
        return self._baseline_prediction(
            example,
            "zero_shot_cot",
            prompt,
        )

    def run_few_shot(
        self,
        example: HearsayExample,
        decision_problem: str,
        benchmark: str,
    ) -> BaselinePrediction:
        demos = self.few_shot_manifest.get(benchmark, {}).get(
            "demonstrations",
            [],
        )
        if not demos:
            return BaselinePrediction(
                case_id=example.case_id,
                baseline_name="few_shot_prompting",
                policy_output=PolicyOutput.ERROR,
                gold_label=example.label,
                operational_failure=True,
                failure_type=FailureType.SCHEMA_VALIDATION_ERROR,
                failure_message=(
                    f"No few-shot demonstrations configured for {benchmark}."
                ),
            )

        blocks = [
            (
                f"Example {index}\n"
                f"Decision problem: {demo['decision_problem']}\n"
                f"Case:\n{demo['text']}\n"
                f"Reasoning: {demo['reasoning']}\n"
                f"Answer: {demo['label']}"
            )
            for index, demo in enumerate(demos, start=1)
        ]

        prompt = (
            f"case_id: {example.case_id}\n"
            "system_name: few_shot_prompting\n"
            "Follow the demonstrations and solve the target case.\n"
            f"Use at most {self._reasoning_limit()} short reasoning sentences.\n"
            "End with exactly one separate line containing either:\n"
            "Answer: Yes\n"
            "or:\n"
            "Answer: No\n\n"
            + "\n\n".join(blocks)
            + (
                "\n\nTarget case\n"
                f"Decision problem: {decision_problem}\n"
                f"Case:\n{example.text}\n\n"
            )
        )
        return self._baseline_prediction(
            example,
            "few_shot_prompting",
            prompt,
        )

    def run_direct_strength(
        self,
        full_prediction: ADSSPrediction,
    ) -> BaselinePrediction:
        if full_prediction.operational_failure:
            return BaselinePrediction(
                case_id=full_prediction.case_id,
                baseline_name="direct_strength_aggregation",
                policy_output=PolicyOutput.ERROR,
                gold_label=full_prediction.gold_label,
                operational_failure=True,
                failure_type=full_prediction.failure_type,
                failure_message=full_prediction.failure_message,
            )

        output = direct_strength_aggregation(
            full_prediction.extraction,
            full_prediction.strengths,
            phi_tau=float(
                self.cfg.get("qbaf", {}).get(
                    "phi_initial_strength",
                    0.5,
                )
            ),
            decision_threshold=float(
                self.cfg.get("qbaf", {}).get(
                    "decision_threshold",
                    0.5,
                )
            ),
            direct_claim_relation_min_confidence=float(
                self.cfg.get("qbaf", {}).get(
                    "direct_claim_relation_min_confidence",
                    0.5,
                )
            ),
        )
        return BaselinePrediction(
            case_id=full_prediction.case_id,
            baseline_name="direct_strength_aggregation",
            sigma_phi=output.sigma_phi,
            forced_binary_prediction=output.forced_binary_prediction,
            policy_output=PolicyOutput(
                output.forced_binary_prediction.value
            ),
            raw_response=json.dumps(output.__dict__, default=str),
            gold_label=full_prediction.gold_label,
        )
