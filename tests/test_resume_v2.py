from src.data.models import BaselinePrediction, Decision, PolicyOutput
from src.evaluation.run_state import RevisedRunStore


def baseline(case_id):
    return BaselinePrediction(
        case_id=case_id,
        baseline_name="zero_shot_cot",
        forced_binary_prediction=Decision.YES,
        policy_output=PolicyOutput.YES,
        gold_label="Yes",
    )


def test_system_aggregate_merges_all_cases(tmp_path):
    store = RevisedRunStore(tmp_path, "f", {"schema_version": "isbp-run-v3"})
    store.save("zero_shot_cot", baseline("hearsay:test_0000"))
    store.save("zero_shot_cot", baseline("hearsay:test_0010"))
    values = store.rebuild_aggregate("zero_shot_cot")
    assert [p.case_id for p in values] == ["hearsay:test_0000", "hearsay:test_0010"]


def test_baseline_resume_is_per_case(tmp_path):
    store = RevisedRunStore(tmp_path, "f", {"schema_version": "isbp-run-v3"})
    store.save("zero_shot_cot", baseline("hearsay:test_0000"))
    decision = store.decide(
        "zero_shot_cot", "hearsay:test_0000", resume=True, retry_failures=False, force=False
    )
    assert decision.action == "skip"
