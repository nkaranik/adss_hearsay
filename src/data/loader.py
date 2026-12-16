"""Dataset loading with task-specific LegalBench normalization and provenance."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.data.models import HearsayExample

logger = logging.getLogger(__name__)

YES_VALUES = {"yes", "true", "entailment", "entailed", "entails", "support", "supported", "1"}
NO_VALUES = {"no", "false", "contradiction", "contradicted", "not_entailment", "not entailment", "neutral", "0"}


def _label_to_yes_no(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, float)) and value in (0, 1):
        return "Yes" if int(value) == 1 else "No"
    low = str(value).strip().lower()
    if low in YES_VALUES or low.startswith("yes"):
        return "Yes"
    if low in NO_VALUES or low.startswith("no"):
        return "No"
    return None


def _first(row: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    return next((row[key] for key in keys if key in row and row[key] not in (None, "")), default)


def _source_id(row: dict[str, Any], idx: int, split: str) -> str:
    return str(_first(row, ["source_id", "id", "case_id", "idx"], f"{split}_{idx:04d}"))


def _normalise_hearsay(row: dict[str, Any], idx: int, split: str, source_task: str) -> HearsayExample:
    text = _first(row, ["text", "question", "prompt", "input", "narrative", "case", "case_text"], "")
    source_id = _source_id(row, idx, split)
    return HearsayExample(
        case_id=f"{source_task}:{source_id}",
        text=str(text),
        decision_question=_first(row, ["decision_question", "decision_problem"], None),
        label=_label_to_yes_no(_first(row, ["label", "answer", "target", "output", "gold", "gold_label"])),
        split=split,
        source_task=source_task,
        source_id=source_id,
        source_index=idx,
    )


def _normalise_contract_nli(row: dict[str, Any], idx: int, split: str, source_task: str) -> HearsayExample:
    contract = _first(row, ["premise", "context", "contract", "contract_text", "document", "text", "input", "passage"], "")
    statement = _first(row, ["hypothesis", "statement", "claim", "target_statement", "query", "question"], "")
    if not statement:
        raise ValueError(
            f"Contract NLI row {idx} has no target statement. "
            "Refusing to create a context-only evaluation example."
        )
    text = (
        "CONTRACT CONTEXT:\n"
        f"{contract}\n\n"
        "TARGET STATEMENT:\n"
        f"{statement}\n\n"
        "DECISION TASK:\n"
        "Determine whether the contract context entails the target statement."
    )
    source_id = _source_id(row, idx, split)
    return HearsayExample(
        case_id=f"{source_task}:{source_id}",
        text=text,
        decision_question=_first(row, ["decision_question", "decision_problem"], None),
        label=_label_to_yes_no(_first(row, ["label", "answer", "target", "output", "gold", "gold_label"])),
        split=split,
        source_task=source_task,
        source_id=source_id,
        source_index=idx,
    )


def _normalise(row: dict[str, Any], idx: int, split: str, source_task: str) -> HearsayExample:
    if "contract_nli" in source_task:
        return _normalise_contract_nli(row, idx, split, source_task)
    return _normalise_hearsay(row, idx, split, source_task)


def _validate_contract_examples(examples: list[HearsayExample]) -> None:
    required = ("CONTRACT CONTEXT:", "TARGET STATEMENT:", "DECISION TASK:")
    invalid = [example.case_id for example in examples if not all(marker in example.text for marker in required)]
    if invalid:
        raise ValueError(f"Invalid Contract NLI formatting for {len(invalid)} case(s): {invalid[:5]}")


def load_examples(config: dict[str, Any], split: str = "test") -> list[HearsayExample]:
    source_task = config.get("hf_config", "unknown_task")
    cache = Path(config.get("local_cache", ""))
    if cache.exists():
        rows = json.loads(cache.read_text(encoding="utf-8"))
    else:
        from datasets import load_dataset
        dataset = load_dataset(config["hf_repo"], source_task, split=config.get(f"{split}_split", split))
        rows = [dict(row) for row in dataset]
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    examples = [_normalise(dict(row), idx, split, source_task) for idx, row in enumerate(rows)]
    maximum = config.get("max_samples")
    if maximum:
        examples = examples[: int(maximum)]
    if "contract_nli" in source_task:
        _validate_contract_examples(examples)
    return examples


def load_hearsay_examples(config: dict[str, Any], split: str = "test") -> list[HearsayExample]:
    return load_examples(config, split)


def load_dataset_examples(config: dict[str, Any], split: str = "test") -> list[HearsayExample]:
    return load_examples(config, split)
