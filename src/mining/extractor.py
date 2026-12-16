"""
Module A+B combined: single LLM call extracts arguments AND scores strength.

This version supports two modes:
1. Paper / LegalBench hearsay evaluation with a fixed phi.
   - If a fixed decision_problem is provided, the extractor uses it exactly.
   - The LLM is NOT allowed to replace it with an inferred phi.
2. Generic dashboard mode.
   - If decision_problem is blank or a generic fallback instruction, the extractor
     may adopt the LLM-returned `phi` field.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from src.data.models import (
    Argument,
    ArgumentStrength,
    ClaimNode,
    ClaimRelation,
    ClaimRelationType,
    ExtractionResult,
    Relation,
    RelationType,
    RubricScore,
)
import src.utils.llm_client as _llm

logger = logging.getLogger(__name__)

_GENERIC_COMBINED_PATH = Path("prompts/generic_combined.txt")
_COMBINED_PATH = Path("prompts/combined.txt")
_EXTRACT_PATH = Path("prompts/extraction.txt")

_DEFAULT_DECISION = ""
_GENERIC_FALLBACK_DECISION = "Infer the main yes/no decision from the case."
_GENERIC_FALLBACKS = {
    "",
    "Infer the main yes/no decision from the case.",
    "What is the main yes/no decision in this case?",
    "Infer the main yes/no decision from the case",
    "What is the main yes/no decision in this case",
}

# Generic conceptual rubric weights. These are mapped to the actual RubricScore
# model fields below, whether the model still uses the old FRE/hearsay names or
# the newer generic names.
_WEIGHTS = {
    "relevance": 0.30,
    "factual_grounding": 0.20,
    "specificity": 0.15,
    "logical_coherence": 0.15,
    "applicability": 0.20,
}


def _load_template() -> str:
    """Prefer the generic prompt, but keep old prompts as fallback."""
    for p in (_GENERIC_COMBINED_PATH, _COMBINED_PATH, _EXTRACT_PATH):
        if p.exists():
            return p.read_text(encoding="utf-8")

    return (
        "You are a generic decision-support assistant.\n"
        "Decision question: {decision_problem}\n"
        "If the decision question is provided, use it exactly as phi.\n"
        "Only infer phi if the decision question is blank or explicitly asks you to infer it.\n"
        "Case ID: {case_id}\n"
        "Case text:\n{narrative}\n\n"
        "Extract up to {max_arguments} arguments as one JSON object with fields: "
        "case_id, phi, arguments, relations."
    )


def _render(template: str, case_id: str, narrative: str, max_arguments: int, decision_problem: str) -> str:
    return (
        template
        .replace("{case_id}", case_id)
        .replace("{narrative}", narrative)
        .replace("{max_arguments}", str(max_arguments))
        .replace("{decision_problem}", decision_problem)
    )


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text)
    return text.strip()


def _repair_json(raw: str) -> dict[str, Any] | None:
    cleaned = _strip_fences(raw)

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    try:
        from json_repair import repair_json  # type: ignore
        repaired = repair_json(cleaned, return_objects=True)
        if isinstance(repaired, dict):
            return repaired
        if isinstance(repaired, list) and repaired and isinstance(repaired[0], dict):
            return repaired[0]
    except Exception as e:
        logger.debug(f"json_repair failed on full response: {e}")

    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        snippet = match.group(0)
        try:
            return json.loads(snippet)
        except Exception:
            pass
        try:
            from json_repair import repair_json  # type: ignore
            repaired = repair_json(snippet, return_objects=True)
            if isinstance(repaired, dict):
                return repaired
        except Exception as e:
            logger.debug(f"json_repair failed on JSON-looking snippet: {e}")

    return None


def _normalise_stance(v: str) -> str | None:
    """Normalize stance variants to support/attack/None."""
    value = (v or "").lower().strip()
    if not value:
        return None

    if any(x in value for x in ("support", "yes", "favor", "favour", "pro", "positive", "for the claim")):
        return "support"
    if any(x in value for x in ("attack", "no", "oppose", "against", "con", "negative", "undermine")):
        return "attack"
    if any(x in value for x in ("neutral", "irrelevant", "background")):
        return None
    return None


def _normalise_claim_relation_type(v: str) -> str | None:
    value = (v or "").lower().strip()
    if value in {"support", "supports", "yes", "for", "pro", "+"}:
        return "support"
    if value in {"attack", "attacks", "no", "against", "con", "-"}:
        return "attack"
    if value in {"none", "indirect", "no_direct_relation", "no direct relation"}:
        return "none"
    return None


def _normalise_rel_type(v: str) -> str:
    value = (v or "").lower().strip()
    if "support" in value or value in {"yes", "for", "pro", "+"}:
        return "support"
    if "attack" in value or "oppose" in value or "against" in value or value in {"no", "con", "-"}:
        return "attack"
    return "neutral"


def _model_fields(model_cls) -> set[str]:
    """Pydantic v2/v1 compatible field-name helper."""
    if hasattr(model_cls, "model_fields"):
        return set(model_cls.model_fields.keys())
    if hasattr(model_cls, "__fields__"):
        return set(model_cls.__fields__.keys())
    return set()


def _clean_key(k: str) -> str:
    return k.lower().replace(" ", "").replace("-", "").replace("_", "")


def _generic_rubric_values(rubric_data: dict[str, Any] | None, confidence: float) -> dict[str, float]:
    values = {k: float(confidence) for k in _WEIGHTS}
    if not isinstance(rubric_data, dict):
        return values

    key_map = {
        "relevance": "relevance",
        "legalrelevance": "relevance",
        "domainrelevance": "relevance",
        "factualgrounding": "factual_grounding",
        "grounding": "factual_grounding",
        "specificity": "specificity",
        "logicalcoherence": "logical_coherence",
        "coherence": "logical_coherence",
        "applicability": "applicability",
        "legalapplicability": "applicability",
        "domainapplicability": "applicability",
        "fre801capplicability": "applicability",
        "freapplicability": "applicability",
    }

    for k, v in rubric_data.items():
        target = key_map.get(_clean_key(str(k)))
        if target in values:
            try:
                values[target] = max(0.0, min(1.0, float(v)))
            except Exception:
                pass
    return values


def _make_rubric_score(generic_values: dict[str, float]) -> RubricScore:
    """Create RubricScore for either generic or old hearsay-specific model fields."""
    fields = _model_fields(RubricScore)

    relevance = generic_values.get("relevance", 0.5)
    factual = generic_values.get("factual_grounding", 0.5)
    specificity = generic_values.get("specificity", 0.5)
    coherence = generic_values.get("logical_coherence", 0.5)
    applicability = generic_values.get("applicability", 0.5)

    generic_payload = {
        "relevance": relevance,
        "factual_grounding": factual,
        "specificity": specificity,
        "logical_coherence": coherence,
        "applicability": applicability,
    }
    hearsay_payload = {
        "legal_relevance": relevance,
        "factual_grounding": factual,
        "specificity": specificity,
        "logical_coherence": coherence,
        "fre_801c_applicability": applicability,
    }

    if fields and set(generic_payload).issubset(fields):
        return RubricScore(**generic_payload)
    if fields and set(hearsay_payload).issubset(fields):
        return RubricScore(**hearsay_payload)

    # Last resort: try generic payload first, then hearsay payload.
    try:
        return RubricScore(**generic_payload)
    except Exception:
        return RubricScore(**hearsay_payload)


def _tau_from_generic_rubric(values: dict[str, float]) -> float:
    return sum(values.get(k, 0.5) * w for k, w in _WEIGHTS.items())


def _ensure_argument_schema(raw_arg: dict[str, Any]) -> dict[str, Any]:
    """Map generic LLM fields to the existing Argument model fields."""
    raw_arg = dict(raw_arg)

    if "legal_rule" not in raw_arg:
        for alt in ("principle", "rule", "reasoning_principle", "domain_rule", "applicable_principle"):
            if raw_arg.get(alt):
                raw_arg["legal_rule"] = raw_arg[alt]
                break

    if "legal_rule" not in raw_arg:
        raw_arg["legal_rule"] = "Relevant decision principle"
    if "evidence_span" not in raw_arg:
        raw_arg["evidence_span"] = None
    if "confidence" not in raw_arg:
        raw_arg["confidence"] = 0.8
    if "id" not in raw_arg:
        raw_arg["id"] = "a1"
    if "text" not in raw_arg:
        raw_arg["text"] = "Extracted argument"

    return raw_arg


def _infer_stance_from_text(raw_arg: dict[str, Any], decision_problem: str) -> str | None:
    """
    Conservative fallback for generic cases where the LLM labels real arguments as neutral.
    For fixed hearsay/legal evaluation, we avoid over-aggressive inference and rely mostly on the LLM stance.
    """
    text = " ".join(str(raw_arg.get(k, "")) for k in ("text", "legal_rule", "principle", "justification"))
    t = text.lower()
    dp = decision_problem.lower()

    # Hearsay-specific light fallback.
    if "hearsay" in dp or "fre 801" in dp:
        support_markers = ["out-of-court", "offered for truth", "truth of the matter", "statement offered to prove"]
        attack_markers = ["not offered for truth", "effect on listener", "verbal act", "party opponent", "801(d)", "not hearsay"]
        if any(m in t for m in attack_markers):
            return "attack"
        if any(m in t for m in support_markers):
            return "support"
        return None

    # Generic fallback, useful for dashboard/case-study mode.
    attack_markers = [
        "not liable", "no liability", "no compensation", "does not deserve",
        "did not breach", "properly performed", "no damage", "not caused",
        "defense", "defence", "excuse", "justified delay",
    ]
    support_markers = [
        "deserves compensation", "entitled to compensation", "liable", "breach",
        "failed", "not finish", "late", "damage", "damaged", "leaked", "poor service",
        "did not perform", "paid as agreed", "caused", "loss", "harm", "defective",
    ]
    if any(m in t for m in attack_markers):
        return "attack"
    if any(m in t for m in support_markers):
        return "support"
    if any(m in dp for m in ("compensation", "liable", "liability", "breach", "damages")):
        return "support"
    return None


def _should_adopt_llm_phi(decision_problem: str, llm_phi: str) -> bool:
    """Only adopt LLM phi when caller did not provide a concrete/fixed phi."""
    dp = (decision_problem or "").strip()
    return bool(llm_phi.strip()) and dp in _GENERIC_FALLBACKS


def _parse_combined(
    raw: str,
    case_id: str,
    input_text: str,
    decision_problem: str,
    min_confidence: float,
    include_neutral: bool,
) -> tuple[ExtractionResult, list[ArgumentStrength]]:
    data = _repair_json(raw)
    if data is None:
        logger.warning(f"[{case_id}] JSON repair failed. Snippet: {raw[:300]!r}")
        return (
            ExtractionResult(
                case_id=case_id,
                input_text=input_text,
                claim=ClaimNode(text=decision_problem),
                raw_llm_response=raw,
                parse_error=f"JSON repair failed. Raw: {raw[:400]}",
            ),
            [],
        )

    # Guard against json_repair accepting a severely truncated LLM response.
    # If the model started producing arguments but never reached the relations
    # section required by the schema, treating the partial repair as successful
    # can leave only the first argument in the graph.
    raw_l = raw.lower()
    if isinstance(data, dict) and "arguments" in data and "relations" not in data and '"relations"' not in raw_l:
        logger.warning(f"[{case_id}] LLM output appears truncated before relations; rejecting partial JSON repair.")
        return (
            ExtractionResult(
                case_id=case_id,
                input_text=input_text,
                claim=ClaimNode(text=decision_problem),
                raw_llm_response=raw,
                parse_error="LLM output appears truncated before relations.",
            ),
            [],
        )

    llm_phi = str(data.get("phi", "")).strip()
    if _should_adopt_llm_phi(decision_problem, llm_phi):
        decision_problem = llm_phi
        logger.info(f"[{case_id}] Adopted LLM phi: {decision_problem}")
    else:
        logger.info(f"[{case_id}] Using fixed phi: {decision_problem}")

    args: list[Argument] = []
    strengths: list[ArgumentStrength] = []
    seen: set[str] = set()
    n_raw_arguments = 0
    neutral_ids: set[str] = set()

    malformed_argument_errors: list[str] = []
    for raw_arg_in in data.get("arguments", []):
        try:
            if not isinstance(raw_arg_in, dict):
                continue

            raw_arg = dict(raw_arg_in)
            rubric_data = raw_arg.pop("rubric", None)
            tau_val = raw_arg.pop("tau", None)
            justification = raw_arg.pop("justification", "")
            claim_relation_data = raw_arg.get("claim_relation")
            if not isinstance(claim_relation_data, dict):
                raise ValueError("argument is missing required claim_relation object")
            claim_relation_type = _normalise_claim_relation_type(
                str(claim_relation_data.get("type", ""))
            )
            if claim_relation_type is None:
                raise ValueError("claim_relation.type must be support, attack, or none")
            claim_relation = ClaimRelation(
                type=ClaimRelationType(claim_relation_type),
                confidence=float(claim_relation_data.get("confidence", 0.0)),
                justification=str(claim_relation_data.get("justification", "")).strip(),
            )
            if not claim_relation.justification:
                raise ValueError("claim_relation.justification is required")
            raw_arg["claim_relation"] = claim_relation
            n_raw_arguments += 1

            raw_stance = raw_arg.get("stance_to_claim", "")
            normalised = _normalise_stance(str(raw_stance))
            if normalised is None:
                normalised = _infer_stance_from_text(raw_arg, decision_problem)

            if normalised is None:
                neutral_ids.add(str(raw_arg.get("id", f"arg_{n_raw_arguments}")))
                logger.debug(f"[{case_id}] '{raw_arg.get('id', '?')}' stance='{raw_stance}' is neutral — excluded.")
                continue

            raw_arg["stance_to_claim"] = normalised
            raw_arg = _ensure_argument_schema(raw_arg)

            try:
                conf = float(raw_arg.get("confidence", 1.0))
            except Exception:
                conf = 1.0
                raw_arg["confidence"] = conf

            if conf < min_confidence:
                continue

            arg = Argument(**raw_arg)
            while arg.id in seen:
                arg = arg.model_copy(update={"id": f"{arg.id}_x"})
            seen.add(arg.id)
            args.append(arg)

            generic_rubric = _generic_rubric_values(rubric_data, arg.confidence)
            rubric = _make_rubric_score(generic_rubric)
            if tau_val is None:
                tau_val = _tau_from_generic_rubric(generic_rubric)

            strengths.append(ArgumentStrength(
                argument_id=arg.id,
                tau=max(0.1, min(1.0, float(tau_val))),
                rubric=rubric,
                justification=str(justification),
                model="combined",
            ))
        except Exception as e:
            message = f"argument {n_raw_arguments or '?'}: {e}"
            malformed_argument_errors.append(message)
            logger.debug(f"[{case_id}] Invalid explicit-target argument: {message}")

    if malformed_argument_errors:
        error = (
            "Explicit-target schema validation failed: "
            + "; ".join(malformed_argument_errors[:5])
        )
        logger.warning(f"[{case_id}] {error}")
        return (
            ExtractionResult(
                case_id=case_id,
                input_text=input_text,
                claim=ClaimNode(text=decision_problem),
                raw_llm_response=raw,
                parse_error=error,
                n_raw_arguments=n_raw_arguments,
            ),
            [],
        )
    if neutral_ids:
        logger.info(f"[{case_id}] {len(neutral_ids)}/{n_raw_arguments} argument(s) were neutral and excluded from the graph.")

    valid = {a.id for a in args} | {"phi"}
    rels: list[Relation] = []

    for raw_rel_in in data.get("relations", []):
        try:
            if not isinstance(raw_rel_in, dict):
                continue
            raw_rel = dict(raw_rel_in)
            if isinstance(raw_rel.get("type"), str):
                raw_rel["type"] = _normalise_rel_type(raw_rel["type"])
            rel = Relation(**raw_rel)
            if rel.source not in valid or rel.target not in valid:
                continue
            if rel.type == RelationType.NEUTRAL and not include_neutral:
                continue
            rels.append(rel)
        except Exception as e:
            logger.debug(f"[{case_id}] Skipping malformed relation: {e}")

    # Explicit-target protocol: the relations array stores only
    # argument-to-argument relations. Direct claim semantics live exclusively
    # in each argument's claim_relation and are materialised by the graph builder.
    rels = [relation for relation in rels if relation.target != "phi"]
    for arg in args:
        if arg.claim_relation is None:
            raise ValueError(f"Argument {arg.id} lacks explicit claim_relation")

    try:
        extraction = ExtractionResult(
            case_id=case_id,
            input_text=input_text,
            claim=ClaimNode(text=decision_problem),
            arguments=args,
            relations=rels,
            raw_llm_response=raw,
            n_raw_arguments=n_raw_arguments,
        )
    except Exception as e:
        logger.warning(f"[{case_id}] Extraction validation error: {e}")
        extraction = ExtractionResult(
            case_id=case_id,
            input_text=input_text,
            claim=ClaimNode(text=decision_problem),
            raw_llm_response=raw,
            parse_error=str(e),
            arguments=args,
            n_raw_arguments=n_raw_arguments,
        )

    return extraction, strengths


def _fallback_strength(strengths: list[ArgumentStrength], arg: Argument) -> None:
    tau = max(0.1, min(1.0, arg.confidence))
    generic = {d: tau for d in _WEIGHTS}
    strengths.append(ArgumentStrength(
        argument_id=arg.id,
        tau=tau,
        rubric=_make_rubric_score(generic),
        justification="Fallback: rubric not provided by LLM.",
        model="fallback",
    ))


class ArgumentExtractor:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        mcfg = cfg.get("mining", {})
        self.max_args = mcfg.get("max_arguments", 8)
        self.min_conf = mcfg.get("min_confidence", 0.3)
        self.inc_neutral = mcfg.get("include_neutral_relations", False)
        self.max_retries = mcfg.get("max_retries", 2)
        self._tmpl = _load_template()

    def _prompt(self, case_id: str, narrative: str, decision_problem: str) -> str:
        return _render(self._tmpl, case_id, narrative, self.max_args, decision_problem)

    def extract_combined(
        self,
        case_id: str,
        narrative: str,
        decision_problem: str | None = None,
    ) -> tuple[ExtractionResult, list[ArgumentStrength]]:
        decision_problem = (decision_problem or "").strip()
        if not decision_problem:
            decision_problem = _GENERIC_FALLBACK_DECISION

        logger.info(f"[{case_id}] Extractor decision problem: {decision_problem}")
        prompt = self._prompt(case_id, narrative, decision_problem)
        raw = ""

        for attempt in range(1, self.max_retries + 1):
            try:
                raw = _llm.call_llm(prompt, self.cfg)
                logger.debug(f"[{case_id}] Raw LLM response (first 400): {raw[:400]}")
                extraction, strengths = _parse_combined(
                    raw,
                    case_id,
                    narrative,
                    decision_problem,
                    self.min_conf,
                    self.inc_neutral,
                )
                if extraction.parse_error and attempt < self.max_retries:
                    logger.warning(f"[{case_id}] Parse failed, retrying…")
                    continue
                return extraction, strengths
            except Exception as exc:
                logger.error(f"[{case_id}] LLM error attempt {attempt}: {exc}")
                if attempt == self.max_retries:
                    return (
                        ExtractionResult(
                            case_id=case_id,
                            input_text=narrative,
                            claim=ClaimNode(text=decision_problem),
                            raw_llm_response=raw,
                            parse_error=str(exc),
                        ),
                        [],
                    )

        return (
            ExtractionResult(
                case_id=case_id,
                input_text=narrative,
                claim=ClaimNode(text=decision_problem),
                raw_llm_response=raw,
            ),
            [],
        )
