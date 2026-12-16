"""Few-shot manifest generation and leakage checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from src.data.models import CaseExample


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_manifest(
    benchmark: str,
    demonstrations: Sequence[CaseExample],
    *,
    selection_rule: str,
    prompt_template: str,
    decoding_settings: dict[str, Any],
    evaluated_case_ids: set[str],
) -> dict[str, Any]:
    demo_ids = [example.case_id for example in demonstrations]
    overlap = sorted(set(demo_ids) & evaluated_case_ids)
    if overlap:
        raise ValueError(f"Few-shot leakage detected: {overlap}")
    return {
        "benchmark": benchmark,
        "demonstration_count": len(demonstrations),
        "selection_rule": selection_rule,
        "ordering": demo_ids,
        "leakage_check": {"passed": True, "overlap_case_ids": []},
        "prompt_template": prompt_template,
        "prompt_template_sha256": sha256_text(prompt_template),
        "decoding_settings": decoding_settings,
        "demonstrations": [
            {
                "case_id": example.case_id,
                "source_id": example.source_id,
                "source_task": example.source_task,
                "source_split": example.split,
                "source_index": example.source_index,
                "full_text": example.text,
                "label": example.label,
            }
            for example in demonstrations
        ],
    }


def write_manifest(manifest: dict[str, Any], output: str | Path) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
