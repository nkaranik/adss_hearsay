from src.data.models import (
    ADSSPrediction,
    ClaimNode,
    Decision,
    ExtractionResult,
    PolicyOutput,
    QBAFGraph,
    QBAFNode,
    SolverOutput,
    SolverStatus,
    SolverType,
)
from src.evaluation.run_state import RevisedRunStore


def valid_prediction(case_id="hearsay:test_0000"):
    graph = QBAFGraph(
        nodes={
            "phi": QBAFNode(
                id="phi",
                text="q",
                tau=0.5,
                sigma=0.6,
                is_claim=True,
            )
        }
    )
    output = SolverOutput(
        case_id=case_id,
        graph=graph,
        sigma_phi=0.6,
        sigma_all={"phi": 0.6},
        iterations=1,
        final_residual=0.0,
        converged=True,
        solver_type=SolverType.ISBP,
        solver_status=SolverStatus.CONVERGED,
        node_count=1,
        edge_count=0,
        is_acyclic=True,
        strongly_connected_component_count=1,
    )
    return ADSSPrediction(
        case_id=case_id,
        input_text="x",
        gold_label="Yes",
        extraction=ExtractionResult(
            case_id=case_id,
            input_text="x",
            claim=ClaimNode(text="q"),
        ),
        solver_output=output,
        sigma_phi=0.6,
        forced_binary_prediction=Decision.YES,
        policy_output=PolicyOutput.YES,
    )


def test_resume_skips_valid_prediction(tmp_path):
    store = RevisedRunStore(
        tmp_path,
        "abc",
        {"schema_version": "isbp-run-v3", "x": 1},
    )
    store.initialise(allow_existing=False)
    prediction = valid_prediction()
    store.save("full_adss_isbp", prediction)

    decision = store.decide(
        "full_adss_isbp",
        prediction.case_id,
        resume=True,
        retry_failures=False,
        force=False,
    )

    assert decision.action == "skip"
    assert decision.prediction.sigma_phi == 0.6


def test_fingerprint_change_is_rejected(tmp_path):
    first = RevisedRunStore(
        tmp_path,
        "abc",
        {"schema_version": "isbp-run-v3", "x": 1},
    )
    first.initialise(allow_existing=False)

    second = RevisedRunStore(
        tmp_path,
        "different",
        {"schema_version": "isbp-run-v3", "x": 2},
    )

    try:
        second.initialise(allow_existing=True)
    except RuntimeError as exc:
        assert "incompatible run fingerprint" in str(exc)
    else:
        raise AssertionError("Expected fingerprint mismatch")


def test_legacy_full_adss_case_is_migrated(tmp_path):
    store = RevisedRunStore(
        tmp_path,
        "abc",
        {"schema_version": "isbp-run-v3"},
    )
    prediction = valid_prediction()

    legacy_path = store.legacy_case_dir / "hearsay_test_0000.json"
    legacy_path.write_text(
        prediction.model_dump_json(indent=2),
        encoding="utf-8",
    )

    loaded = store.load("full_adss_isbp", prediction.case_id)

    assert loaded is not None
    assert loaded.case_id == prediction.case_id
    assert store.path("full_adss_isbp", prediction.case_id).exists()
