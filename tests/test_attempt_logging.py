import json
from unittest.mock import MagicMock, patch

from src.utils.lmstudio_client import call_lmstudio


def response(text='{"ok": true}'):
    item = MagicMock()
    item.choices = [MagicMock()]
    item.choices[0].message.content = text
    item.choices[0].finish_reason = "stop"
    item.usage.prompt_tokens = 10
    item.usage.completion_tokens = 5
    item.usage.total_tokens = 15
    item.usage.completion_tokens_details.reasoning_tokens = 0
    return item


def test_attempt_log_records_success(tmp_path):
    client = MagicMock()
    client.chat.completions.create.return_value = response()
    prompt = "case_id: hearsay:test_0000\nReturn JSON"
    with patch("src.utils.lmstudio_client.get_client", return_value=client):
        call_lmstudio(prompt, attempt_log_dir=str(tmp_path))
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1
    events = [json.loads(line) for line in files[0].read_text().splitlines()]
    assert [event["event"] for event in events] == ["started", "success"]
    assert events[-1]["case_id"] == "hearsay:test_0000"
