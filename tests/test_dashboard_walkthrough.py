from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from src.dashboard.walkthrough import lumbar_walkthrough
from src.pipeline.orchestrator import ADSSPipeline


def test_walkthrough_and_edit():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "src/dashboard/app.py")).run()
    next(b for b in app.button if b.label == "Load lumbar walkthrough").click().run()
    assert not app.exception
    p = app.session_state["pred"]
    assert p.sigma_phi == pytest.approx(0.8850017264)
    assert len(p.solver_output.graph.edges) == 16
    app.selectbox(key="edge_sel").select("C1→A8 [attack]").run()
    next(b for b in app.button if "Delete edge" in b.label).click().run()
    assert not app.exception
    p = app.session_state["pred"]
    assert p.sigma_phi == pytest.approx(0.5422097264)
    assert p.policy_output.value == "UNCERTAIN"
    assert p.forced_binary_prediction.value == "Yes"


def test_live_analysis_forwards_user_question():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "src/dashboard/app.py")).run()
    app.text_input(key="phi_input").input("Is this the selected target?").run()
    with patch.object(ADSSPipeline, "run_case", return_value=lumbar_walkthrough()) as run:
        next(b for b in app.button if "Analyse Case" in b.label).click().run()
    assert not app.exception
    assert run.call_args.args[0].decision_question == "Is this the selected target?"


def test_replay_and_strength_edit():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "src/dashboard/app.py")).run()
    next(b for b in app.button if "Replay Qwen" in b.label).click().run()
    assert not app.exception
    p = app.session_state["pred"]
    assert p.sigma_phi == pytest.approx(0.5523065)
    assert p.policy_output.value == "Yes"
    assert len(p.solver_output.graph.edges) == 9
    app.selectbox(key="tau_sel").select("a5").run()
    next(s for s in app.slider if "New τ" in s.label).set_value(0.70).run()
    next(b for b in app.button if b.label == "Apply τ change").click().run()
    assert not app.exception
    edited = app.session_state["pred"]
    assert edited.sigma_phi == pytest.approx(0.5448065)
    assert edited.policy_output.value == "UNCERTAIN"
    assert edited.forced_binary_prediction.value == "Yes"
