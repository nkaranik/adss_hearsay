"""Fingerprint-safe stores for resumable per-case, per-system predictions."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, TypeVar

from pydantic import BaseModel
from src.data.models import ADSSPrediction, BaselinePrediction, PolicyOutput

T = TypeVar("T", bound=BaseModel)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def build_run_fingerprint(
    *,
    task: str,
    split: str,
    cfg: dict[str, Any],
    prompt_files: Iterable[str | Path],
    few_shot_manifest: dict[str, Any],
    label_normalization_version: str = "yes-no-v2",
) -> tuple[str, dict[str, Any]]:
    backend = cfg.get("backend", "lmstudio")
    backend_cfg = cfg.get(backend, {})
    qbaf = cfg.get("qbaf", {})
    payload = {
        "schema_version": "explicit-target-run-v1",
        "task": task,
        "split": split,
        "backend": backend,
        "model": backend_cfg.get("model"),
        "temperature": backend_cfg.get("temperature"),
        "max_tokens": backend_cfg.get("max_tokens"),
        "disable_thinking": backend_cfg.get("disable_thinking"),
        "request_timeout": backend_cfg.get("request_timeout"),
        "solver": qbaf.get("solver", "isbp"),
        "max_iterations": qbaf.get("max_iterations"),
        "convergence_eps": qbaf.get("convergence_eps"),
        "decision_threshold": qbaf.get("decision_threshold"),
        "uncertainty_band": qbaf.get("uncertainty_band"),
        "phi_initial_strength": qbaf.get("phi_initial_strength"),
        "graph_policy": qbaf.get("graph_policy"),
        "direct_claim_relation_min_confidence": qbaf.get("direct_claim_relation_min_confidence"),
        "extraction_schema_version": qbaf.get("extraction_schema_version"),
        "legacy_artifact_policy": qbaf.get("legacy_artifact_policy"),
        "mining": cfg.get("mining", {}),
        "baselines": cfg.get("baselines", {}),
        "dataset": cfg.get("datasets", {}).get(task, {}),
        "seed": cfg.get("system", {}).get("seed"),
        "label_normalization_version": label_normalization_version,
        "prompt_hashes": {str(Path(p).as_posix()): file_sha256(p) for p in prompt_files},
        "few_shot_manifest_sha256": sha256_json(few_shot_manifest),
        "git_commit": git_commit(),
        "python": platform.python_version(),
    }
    return sha256_json(payload), payload


def atomic_write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def safe_case_id(case_id: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in case_id)


@dataclass
class ResumeDecision:
    action: str
    reason: str
    prediction: BaseModel | None = None


class RevisedRunStore:
    SYSTEM_MODELS = {
        "full_adss_isbp": ADSSPrediction,
        "direct_strength_aggregation": BaselinePrediction,
        "zero_shot_cot": BaselinePrediction,
        "few_shot_prompting": BaselinePrediction,
    }

    def __init__(self, task_dir: str | Path, fingerprint: str, payload: dict[str, Any]):
        self.task_dir = Path(task_dir)
        self.legacy_case_dir = self.task_dir / "cases"
        self.system_root = self.task_dir / "systems"
        self.attempt_dir = self.task_dir / "attempts"
        self.manifest_path = self.task_dir / "run_fingerprint.json"
        self.fingerprint = fingerprint
        self.payload = payload
        self.legacy_case_dir.mkdir(parents=True, exist_ok=True)
        self.system_root.mkdir(parents=True, exist_ok=True)
        self.attempt_dir.mkdir(parents=True, exist_ok=True)
        for system in self.SYSTEM_MODELS:
            self.system_dir(system).mkdir(parents=True, exist_ok=True)

    def initialise(self, *, allow_existing: bool) -> None:
        if self.manifest_path.exists():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            old_payload = existing.get("configuration", {})
            # v2 -> v3 migration may change only schema version and current git commit.
            comparable_old = {k: v for k, v in old_payload.items() if k not in {"schema_version", "git_commit"}}
            comparable_new = {k: v for k, v in self.payload.items() if k not in {"schema_version", "git_commit"}}
            if existing.get("fingerprint") != self.fingerprint and comparable_old != comparable_new:
                raise RuntimeError(
                    "Existing artifacts use an incompatible run fingerprint. Use a new --out directory."
                )
            if not allow_existing:
                raise RuntimeError("Output already exists. Use --resume, --retry-failures, or a new --out.")
            atomic_write_json(
                self.manifest_path,
                {"fingerprint": self.fingerprint, "migrated_at": utc_now(), "configuration": self.payload},
            )
            return
        atomic_write_json(
            self.manifest_path,
            {"fingerprint": self.fingerprint, "created_at": utc_now(), "configuration": self.payload},
        )

    def system_dir(self, system: str) -> Path:
        if system not in self.SYSTEM_MODELS:
            raise ValueError(f"Unknown system store: {system}")
        return self.system_root / system

    def path(self, system: str, case_id: str) -> Path:
        return self.system_dir(system) / f"{safe_case_id(case_id)}.json"

    def load(self, system: str, case_id: str) -> BaseModel | None:
        path = self.path(system, case_id)
        if not path.exists() and system == "full_adss_isbp":
            legacy = self.legacy_case_dir / f"{safe_case_id(case_id)}.json"
            if legacy.exists():
                value = ADSSPrediction.model_validate_json(legacy.read_text(encoding="utf-8"))
                self.save(system, value)
                return value
        if not path.exists():
            return None
        return self.SYSTEM_MODELS[system].model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, system: str, prediction: BaseModel) -> None:
        atomic_write_json(self.path(system, prediction.case_id), prediction.model_dump())
        if system == "full_adss_isbp":
            atomic_write_json(self.legacy_case_dir / f"{safe_case_id(prediction.case_id)}.json", prediction.model_dump())

    @staticmethod
    def is_success(prediction: BaseModel) -> bool:
        if getattr(prediction, "operational_failure", False):
            return False
        if getattr(prediction, "policy_output", PolicyOutput.ERROR) == PolicyOutput.ERROR:
            return False
        if isinstance(prediction, ADSSPrediction):
            return bool(
                prediction.solver_output
                and prediction.solver_output.converged
                and prediction.sigma_phi is not None
                and prediction.forced_binary_prediction is not None
            )
        return prediction.forced_binary_prediction is not None

    def decide(self, system: str, case_id: str, *, resume: bool, retry_failures: bool, force: bool) -> ResumeDecision:
        existing = self.load(system, case_id)
        if force:
            return ResumeDecision("run", "forced rerun", existing)
        if existing is None:
            return ResumeDecision("run", "no per-case artifact")
        if self.is_success(existing):
            if resume or retry_failures:
                return ResumeDecision("skip", "valid per-case artifact", existing)
            return ResumeDecision("error", "successful artifact exists; use --resume or --force-case", existing)
        if retry_failures:
            return ResumeDecision("run", "retrying prior failure", existing)
        if resume:
            return ResumeDecision("skip", "prior failure preserved; use --retry-failures", existing)
        return ResumeDecision("error", "failed artifact exists; use --retry-failures", existing)

    def migrate_aggregate(self, system: str) -> int:
        """Import any legacy aggregate records not yet stored per case."""
        aggregate = self.task_dir / f"{system}_predictions.json"
        if not aggregate.exists():
            return 0
        model = self.SYSTEM_MODELS[system]
        imported = 0
        for record in json.loads(aggregate.read_text(encoding="utf-8")):
            prediction = model.model_validate(record)
            if not self.path(system, prediction.case_id).exists():
                self.save(system, prediction)
                imported += 1
        return imported

    def all(self, system: str) -> list[BaseModel]:
        model = self.SYSTEM_MODELS[system]
        records = [model.model_validate_json(path.read_text(encoding="utf-8")) for path in self.system_dir(system).glob("*.json")]
        return sorted(records, key=lambda item: item.case_id)

    def rebuild_aggregate(self, system: str) -> list[BaseModel]:
        predictions = self.all(system)
        atomic_write_json(
            self.task_dir / f"{system}_predictions.json",
            [prediction.model_dump() for prediction in predictions],
        )
        return predictions
