from unittest.mock import MagicMock, patch

from src.utils.lmstudio_client import call_lmstudio, lmstudio_cfg


def test_lmstudio_defaults_include_long_timeout_and_single_attempt():
    settings = lmstudio_cfg({})
    assert settings["request_timeout"] == 1800.0
    assert settings["max_retries"] == 1
    assert settings["disable_thinking"] is True
    assert settings["max_tokens"] == 12000


def test_no_think_and_timeout_reach_client():
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = '{"ok": true}'
    response.choices[0].finish_reason = "stop"
    response.usage.prompt_tokens = 10
    response.usage.completion_tokens = 5
    response.usage.total_tokens = 15
    response.usage.completion_tokens_details.reasoning_tokens = 0

    client = MagicMock()
    client.chat.completions.create.return_value = response

    with patch("src.utils.lmstudio_client.get_client", return_value=client) as get_client:
        result = call_lmstudio(
            "Return JSON",
            request_timeout=1800,
            max_retries=1,
            disable_thinking=True,
        )

    assert result == '{"ok": true}'
    get_client.assert_called_once_with(
        base_url="http://127.0.0.1:1234/v1",
        request_timeout=1800,
    )
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert kwargs["messages"][0]["content"].endswith("/no_think")
