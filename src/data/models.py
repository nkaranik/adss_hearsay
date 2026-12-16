"""Pydantic models for the revised ADSS/ISBP pipeline.

Canonical distinctions:
- forced_binary_prediction: thresholded Yes/No for a valid converged score;
- policy_output: Yes/No/UNCERTAIN/ERROR after the abstention policy;
- genuine_score_abstention: valid score inside the uncertainty band;
- operational_failure: extraction/schema/solver failure, never uncertainty.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class Stance(str, Enum):
    SUPPORT = "support"
    ATTACK = "attack"


class RelationType(str, Enum):
    SUPPORT = "support"
    ATTACK = "attack"
    NEUTRAL = "neutral"


class ClaimRelationType(str, Enum):
    SUPPORT = "support"
    ATTACK = "attack"
    NONE = "none"


class ClaimRelation(BaseModel):
    """Explicit, independently assessed relation from an argument to phi."""

    type: ClaimRelationType
    confidence: float = Field(ge=0.0, le=1.0)
    justification: str


class Decision(str, Enum):
    YES = "Yes"
    NO = "No"
    UNCERTAIN = "UNCERTAIN"  # retained for compatibility with older UI code only


class PolicyOutput(str, Enum):
    YES = "Yes"
    NO = "No"
    UNCERTAIN = "UNCERTAIN"
    ERROR = "ERROR"


class SolverType(str, Enum):
    ISBP = "isbp"
    LEGACY_NORMALIZED_RATIO = "legacy_normalized_ratio"


class SolverStatus(str, Enum):
    CONVERGED = "converged"
    SOLVER_NON_CONVERGENCE = "solver_non_convergence"
    INVALID_GRAPH = "invalid_graph"
    NON_FINITE_SCORE = "non_finite_score"
    SOLVER_ERROR = "solver_error"


class FailureType(str, Enum):
    EXTRACTION_TIMEOUT = "extraction_timeout"
    RELATION_TIMEOUT = "relation_timeout"
    STRENGTH_TIMEOUT = "strength_timeout"
    PARSE_ERROR = "parse_error"
    SCHEMA_VALIDATION_ERROR = "schema_validation_error"
    SOLVER_NON_CONVERGENCE = "solver_non_convergence"
    SOLVER_ERROR = "solver_error"
    INVALID_GRAPH = "invalid_graph"
    NON_FINITE_SCORE = "non_finite_score"
    OTHER_OPERATIONAL_FAILURE = "other_operational_failure"


class EscalationAction(str, Enum):
    RERUN_EXTRACTION = "rerun_extraction"
    STRONGER_MODEL = "stronger_model"
    HUMAN_REVIEW = "human_review"


class CaseExample(BaseModel):
    case_id: str
    text: str
    decision_question: Optional[str] = None
    label: Optional[str] = None
    split: str = "demo"
    source_task: str = ""
    source_id: Optional[str] = None
    source_index: Optional[int] = None


HearsayExample = CaseExample


class ClaimNode(BaseModel):
    id: str = "phi"
    text: str = ""


class Argument(BaseModel):
    id: str
    text: str
    stance_to_claim: Stance
    claim_relation: Optional[ClaimRelation] = None
    legal_rule: str
    evidence_span: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("id")
    @classmethod
    def id_not_phi(cls, value: str) -> str:
        if value == "phi":
            raise ValueError("'phi' is reserved for the claim node.")
        return value


class Relation(BaseModel):
    source: str
    target: str
    type: RelationType
    confidence: float = Field(ge=0.0, le=1.0)


class ExtractionResult(BaseModel):
    case_id: str
    input_text: str
    claim: ClaimNode = Field(default_factory=ClaimNode)
    arguments: list[Argument] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    extraction_model: str = ""
    raw_llm_response: str = ""
    parse_error: Optional[str] = None
    n_raw_arguments: int = 0

    @model_validator(mode="after")
    def validate_graph_references(self) -> "ExtractionResult":
        ids = [argument.id for argument in self.arguments]
        if len(ids) != len(set(ids)):
            raise ValueError("Argument ids must be unique.")
        valid = set(ids) | {"phi"}
        seen_relations: set[tuple[str, str, RelationType]] = set()
        for relation in self.relations:
            if relation.source not in valid:
                raise ValueError(f"Relation source '{relation.source}' not found.")
            if relation.target not in valid:
                raise ValueError(f"Relation target '{relation.target}' not found.")
            if relation.source == relation.target:
                raise ValueError("Self-relations are not permitted.")
            key = (relation.source, relation.target, relation.type)
            if key in seen_relations:
                raise ValueError(f"Duplicate relation: {key}")
            seen_relations.add(key)
        return self


class RubricScore(BaseModel):
    legal_relevance: float = Field(ge=0.0, le=1.0)
    factual_grounding: float = Field(ge=0.0, le=1.0)
    specificity: float = Field(ge=0.0, le=1.0)
    logical_coherence: float = Field(ge=0.0, le=1.0)
    fre_801c_applicability: float = Field(ge=0.0, le=1.0)
    model_config = {"populate_by_name": True}


class ArgumentStrength(BaseModel):
    argument_id: str
    tau: float = Field(ge=0.1, le=1.0)
    rubric: RubricScore
    justification: str
    model: str = ""


class QBAFNode(BaseModel):
    id: str
    text: str
    tau: float = Field(ge=0.0, le=1.0)
    sigma: float = Field(ge=0.0, le=1.0)
    is_claim: bool = False


class QBAFEdge(BaseModel):
    source: str
    target: str
    type: RelationType
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class QBAFGraph(BaseModel):
    nodes: dict[str, QBAFNode] = Field(default_factory=dict)
    edges: list[QBAFEdge] = Field(default_factory=list)
    solver_type: SolverType = SolverType.ISBP

    def supporters_of(self, node_id: str) -> list[str]:
        return [
            edge.source for edge in self.edges
            if edge.target == node_id and edge.type == RelationType.SUPPORT
        ]

    def attackers_of(self, node_id: str) -> list[str]:
        return [
            edge.source for edge in self.edges
            if edge.target == node_id and edge.type == RelationType.ATTACK
        ]


class SolverOutput(BaseModel):
    case_id: str
    graph: QBAFGraph
    sigma_phi: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    sigma_all: dict[str, float] = Field(default_factory=dict)
    iterations: int = 0
    final_residual: Optional[float] = None
    converged: bool = False
    solver_type: SolverType = SolverType.ISBP
    solver_status: SolverStatus = SolverStatus.SOLVER_ERROR
    node_count: int = 0
    edge_count: int = 0
    is_acyclic: bool = False
    strongly_connected_component_count: int = 0
    cyclic_scc_sizes: list[int] = Field(default_factory=list)
    error_message: Optional[str] = None


class UncertaintyFlags(BaseModel):
    is_uncertain: bool = False
    sigma_phi: Optional[float] = None
    threshold_low: float = 0.45
    threshold_high: float = 0.55
    escalation_triggered: bool = False
    escalation_actions: list[EscalationAction] = Field(default_factory=list)
    escalation_log: list[str] = Field(default_factory=list)


class HITLIntervention(BaseModel):
    intervention_type: str
    target_id: str
    old_value: Any
    new_value: Any
    timestamp: str = ""
    recomputed_sigma_phi: Optional[float] = None
    recomputed_decision: Optional[Decision] = None


class ADSSPrediction(BaseModel):
    case_id: str
    input_text: str
    phi_text: str = ""
    gold_label: Optional[str] = None
    extraction: ExtractionResult
    strengths: list[ArgumentStrength] = Field(default_factory=list)
    solver_output: Optional[SolverOutput] = None

    sigma_phi: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    forced_binary_prediction: Optional[Decision] = None
    policy_output: PolicyOutput = PolicyOutput.ERROR
    genuine_score_abstention: bool = False
    operational_failure: bool = False
    failure_type: Optional[FailureType] = None
    failure_message: Optional[str] = None

    uncertainty: UncertaintyFlags = Field(default_factory=UncertaintyFlags)
    hitl_interventions: list[HITLIntervention] = Field(default_factory=list)
    pre_hitl_decision: Optional[Decision] = None

    @model_validator(mode="after")
    def enforce_prediction_invariants(self) -> "ADSSPrediction":
        if self.operational_failure:
            if self.policy_output != PolicyOutput.ERROR:
                raise ValueError("Operational failures must use policy_output=ERROR.")
            if self.sigma_phi is not None or self.forced_binary_prediction is not None:
                raise ValueError("Operational failures cannot carry valid scores or forced predictions.")
            if self.genuine_score_abstention:
                raise ValueError("Operational failures are not genuine score abstentions.")
            if self.failure_type is None:
                raise ValueError("Operational failures require failure_type.")
        elif self.genuine_score_abstention:
            if self.policy_output != PolicyOutput.UNCERTAIN:
                raise ValueError("Score abstentions must use policy_output=UNCERTAIN.")
            if self.sigma_phi is None or self.forced_binary_prediction is None:
                raise ValueError("Score abstentions require a valid score and forced prediction.")
        elif self.policy_output in {PolicyOutput.YES, PolicyOutput.NO}:
            if self.sigma_phi is None or self.forced_binary_prediction is None:
                raise ValueError("Valid policy decisions require a score and forced prediction.")
        return self

    def forced_is_correct(self) -> Optional[bool]:
        if self.gold_label is None or self.forced_binary_prediction is None:
            return None
        return self.forced_binary_prediction.value == self.gold_label

    def policy_is_correct(self) -> Optional[bool]:
        if self.gold_label is None:
            return None
        if self.policy_output not in {PolicyOutput.YES, PolicyOutput.NO}:
            return None
        return self.policy_output.value == self.gold_label

    def is_correct(self) -> Optional[bool]:
        """Compatibility alias. Never coerces UNCERTAIN or ERROR to No."""
        return self.policy_is_correct()


class BaselinePrediction(BaseModel):
    case_id: str
    baseline_name: str
    forced_binary_prediction: Optional[Decision] = None
    policy_output: PolicyOutput = PolicyOutput.ERROR
    raw_response: str = ""
    sigma_phi: Optional[float] = None
    gold_label: Optional[str] = None
    operational_failure: bool = False
    failure_type: Optional[FailureType] = None
    failure_message: Optional[str] = None


class ClassMetrics(BaseModel):
    label: str
    precision: float
    recall: float
    f1: float
    support: int


class EvaluationReport(BaseModel):
    system_name: str
    evaluation_policy: str
    forced_accuracy: Optional[float] = None
    strict_accuracy: Optional[float] = None
    selective_accuracy: Optional[float] = None
    selective_macro_f1: Optional[float] = None
    macro_f1: Optional[float] = None
    coverage: Optional[float] = None
    abstention_rate: Optional[float] = None
    operational_failure_rate: Optional[float] = None
    false_certainty_rate: Optional[float] = None
    per_class: list[ClassMetrics] = Field(default_factory=list)
    confusion_matrix: list[list[int]] = Field(default_factory=list)
    confusion_labels: list[str] = Field(default_factory=list)
    accuracy_ci: Optional[tuple[float, float]] = None
    macro_f1_ci: Optional[tuple[float, float]] = None
    n_samples: int = 0
    n_genuine_abstentions: int = 0
    n_operational_failures: int = 0

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()
