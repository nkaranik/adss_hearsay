from src.data.loader import _normalise


def test_contract_nli_includes_target_statement():
    row = {
        "text": "The Recipient shall keep information confidential.",
        "hypothesis": "The agreement imposes confidentiality.",
        "label": "Yes",
    }
    example = _normalise(row, 0, "test", "contract_nli_confidentiality_of_agreement")
    assert "CONTRACT CONTEXT:" in example.text
    assert "TARGET STATEMENT:" in example.text
    assert "The agreement imposes confidentiality." in example.text
    assert "DECISION TASK:" in example.text


def test_contract_nli_rejects_missing_target():
    row = {"text": "Only contract context", "label": "No"}
    try:
        _normalise(row, 0, "test", "contract_nli_confidentiality_of_agreement")
    except ValueError as exc:
        assert "no target statement" in str(exc).lower()
    else:
        raise AssertionError("Expected ValueError")
