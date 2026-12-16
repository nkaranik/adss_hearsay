from pathlib import Path


def test_baseline_runner_has_no_hardcoded_thinking_marker():
    text = Path("src/pipeline/orchestrator.py").read_text(encoding="utf-8")
    assert "/no_think" not in text
    assert '"/think"' not in text


def test_client_owns_thinking_marker():
    text = Path("src/utils/lmstudio_client.py").read_text(encoding="utf-8")
    assert '"\\n\\n/no_think"' in text
    assert '"\\n\\n/think"' in text
    assert '"enable_thinking": thinking_enabled' in text
