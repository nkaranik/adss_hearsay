#!/usr/bin/env python3
"""Chunk-safe ISBP runner with per-system resume and offline finalisation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.loader import load_examples
from src.evaluation.evaluator import evaluate_and_write
from src.evaluation.error_analysis import analyse_errors, write_error_report
from src.evaluation.robustness import run_robustness_suite, write_robustness_report
from src.evaluation.run_state import RevisedRunStore, atomic_write_json, build_run_fingerprint
from src.evaluation.simulations import run_contestability_simulation, write_contestability_report
from src.pipeline.orchestrator import ADSSPipeline, BaselineRunner
from src.utils.helpers import ensure_api_key, load_config, setup_logging

SYSTEMS = ("full_adss_isbp", "direct_strength_aggregation", "zero_shot_cot", "few_shot_prompting")
PROMPTS = [ROOT / "prompts" / name for name in ("combined.txt", "generic_combined.txt", "cot_baseline.txt", "few_shot_manifest.json")]


def args_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["hearsay", "contract_nli", "all_legalbench"], default="hearsay")
    p.add_argument("--split", default="test")
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--max", type=int)
    p.add_argument("--case-id", action="append", default=[])
    p.add_argument("--out", default="artifacts/revision_isbp/evaluation")
    p.add_argument("--backend", choices=["gemini", "lmstudio"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bootstrap-samples", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry-failures", action="store_true")
    p.add_argument("--force-case", action="append", default=[])
    p.add_argument("--phase", choices=["all", "canonical", "baselines", "offline"], default="all")
    p.add_argument("--save-predictions", action="store_true")
    p.add_argument("--skip-baselines", action="store_true")
    p.add_argument("--skip-robustness", action="store_true")
    p.add_argument("--skip-contestability", action="store_true")
    return p.parse_args()


def manifest():
    return json.loads((ROOT / "prompts" / "few_shot_manifest.json").read_text(encoding="utf-8"))


def select(examples, args):
    values = examples[args.start_index:]
    if args.case_id:
        wanted = set(args.case_id)
        values = [e for e in values if e.case_id in wanted]
        missing = wanted - {e.case_id for e in values}
        if missing:
            raise ValueError(f"Missing case ids: {sorted(missing)}")
    return values[:args.max] if args.max else values


def run_prediction(store, system, case_id, producer, args, actions):
    decision = store.decide(
        system, case_id,
        resume=args.resume or args.phase in {"baselines", "offline"},
        retry_failures=args.retry_failures,
        force=case_id in set(args.force_case),
    )
    actions.append({"system": system, "case_id": case_id, "action": decision.action, "reason": decision.reason})
    if decision.action == "error":
        raise RuntimeError(f"{system}/{case_id}: {decision.reason}")
    if decision.action == "skip":
        return decision.prediction
    prediction = producer()
    store.save(system, prediction)
    return prediction


def finalise(task_output, store, pipeline, cfg, args):
    all_systems = {system: store.rebuild_aggregate(system) for system in SYSTEMS}
    for system, predictions in all_systems.items():
        if predictions:
            evaluate_and_write(
                predictions, system, task_output,
                bootstrap_samples=args.bootstrap_samples,
                bootstrap_seed=args.seed,
                confidence=cfg.get("evaluation", {}).get("confidence_level", .95),
            )
    full = all_systems["full_adss_isbp"]
    if not full:
        raise RuntimeError("No Full ADSS predictions are available for offline finalisation.")
    if not args.skip_robustness:
        write_robustness_report(run_robustness_suite(full, pipeline.solver, cfg, seed=args.seed), task_output / "robustness")
    if not args.skip_contestability:
        write_contestability_report(
            [
                run_contestability_simulation(full, pipeline.solver, cfg, "oracle", seed=args.seed),
                run_contestability_simulation(full, pipeline.solver, cfg, "confidence", seed=args.seed),
            ],
            task_output / "contestability",
        )
    errors, proportions = analyse_errors(full)
    write_error_report(errors, proportions, task_output / "error_analysis")


def run_task(task, args, cfg, root):
    task_output = root / task
    dataset_cfg = cfg["datasets"][task].copy()
    all_examples = load_examples(dataset_cfg, args.split)
    selected = select(all_examples, args)
    example_map = {e.case_id: e for e in all_examples}
    demos = manifest()
    fingerprint, payload = build_run_fingerprint(
        task=task, split=args.split, cfg=cfg, prompt_files=PROMPTS, few_shot_manifest=demos
    )
    store = RevisedRunStore(task_output, fingerprint, payload)
    store.initialise(allow_existing=args.resume or args.retry_failures or args.phase in {"baselines", "offline"} or bool(args.force_case))
    for system in SYSTEMS:
        store.migrate_aggregate(system)

    cfg.setdefault("lmstudio", {})["attempt_log_dir"] = str(store.attempt_dir)
    cfg.setdefault("system", {})["artifact_dir"] = str(task_output / "pipeline_artifacts")
    pipeline = ADSSPipeline(cfg)
    runner = BaselineRunner(cfg, demos)
    actions = []
    decision_problem = dataset_cfg["decision_problem"]

    if args.phase in {"all", "canonical"}:
        for example in selected:
            run_prediction(
                store, "full_adss_isbp", example.case_id,
                lambda e=example: pipeline.run_case(e, decision_problem, save_artifacts=args.save_predictions),
                args, actions,
            )

    if args.phase in {"all", "baselines"} and not args.skip_baselines:
        for example in selected:
            full = store.load("full_adss_isbp", example.case_id)
            if full is None:
                raise RuntimeError(f"Missing Full ADSS artifact for baseline case {example.case_id}")
            run_prediction(
                store, "direct_strength_aggregation", example.case_id,
                lambda p=full: runner.run_direct_strength(p), args, actions,
            )
            run_prediction(
                store, "zero_shot_cot", example.case_id,
                lambda e=example: runner.run_cot(e, decision_problem), args, actions,
            )
            run_prediction(
                store, "few_shot_prompting", example.case_id,
                lambda e=example: runner.run_few_shot(e, decision_problem, task), args, actions,
            )

    atomic_write_json(task_output / "resume_actions_latest.json", actions)
    for system in SYSTEMS:
        store.rebuild_aggregate(system)

    if args.phase == "offline":
        finalise(task_output, store, pipeline, cfg, args)

    atomic_write_json(
        task_output / "run_manifest_latest.json",
        {
            "fingerprint": fingerprint,
            "task": task,
            "phase": args.phase,
            "start_index": args.start_index,
            "selected_case_ids": [e.case_id for e in selected],
            "system_counts": {system: len(store.all(system)) for system in SYSTEMS},
        },
    )


def main():
    args = args_parser()
    cfg = load_config()
    if args.backend:
        cfg["backend"] = args.backend
    cfg["qbaf"]["solver"] = "isbp"
    cfg.setdefault("system", {})["seed"] = args.seed
    setup_logging(cfg)
    ensure_api_key(cfg)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    tasks = ["hearsay", "contract_nli"] if args.suite == "all_legalbench" else [args.suite]
    for task in tasks:
        run_task(task, args, cfg, output)


if __name__ == "__main__":
    main()
