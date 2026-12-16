"""LM Studio client with explicit timeout and per-request attempt logging."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_client_cache: dict[tuple[str, float], Any] = {}


class ContextTooSmallError(RuntimeError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _case_id_from_prompt(prompt: str) -> str:
    patterns = (
        r"(?:case\s*id|case_id)\s*(?:is|:|=)\s*[`\"']?([^`\"'\s,}\]]+)",
        r"\b((?:hearsay|contract_nli[^:\s]*)\:test_\d+)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, prompt, re.IGNORECASE)
        if match:
            return match.group(1)
    return "unknown_case"


def _safe_case_id(case_id: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in case_id)


def _append_attempt_event(attempt_log_dir: str | None, case_id: str, event: dict[str, Any]) -> None:
    if not attempt_log_dir:
        return
    path = Path(attempt_log_dir) / f"{_safe_case_id(case_id)}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def get_client(base_url: str = "http://127.0.0.1:1234/v1", request_timeout: float = 1800.0):
    key = (base_url, float(request_timeout))
    if key not in _client_cache:
        from openai import OpenAI  # type: ignore
        _client_cache[key] = OpenAI(
            base_url=base_url,
            api_key="lm-studio",
            timeout=float(request_timeout),
            max_retries=0,
        )
        logger.info(
            "LM Studio client initialised at %s with timeout=%ss and SDK retries disabled",
            base_url,
            request_timeout,
        )
    return _client_cache[key]


def _failure_type(exc: Exception) -> str:
    text = str(exc).lower()
    if isinstance(exc, ContextTooSmallError):
        return "context_or_completion_exhausted"
    if "timeout" in text or "timed out" in text:
        return "request_timeout"
    if "400" in text and "terminated" in text:
        return "request_terminated"
    if "json" in text or "parse" in text:
        return "parse_error"
    return "request_error"


def call_lmstudio(
    prompt: str,
    model: str = "qwen/qwen3.6-35b-a3b",
    max_tokens: int = 12000,
    temperature: float = 0.0,
    base_url: str = "http://127.0.0.1:1234/v1",
    max_retries: int = 1,
    base_delay: float = 3.0,
    disable_thinking: bool = True,
    request_timeout: float = 1800.0,
    attempt_log_dir: str | None = None,
) -> str:
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")
    if request_timeout <= 0:
        raise ValueError("request_timeout must be positive")

    case_id = _case_id_from_prompt(prompt)
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    if disable_thinking:
        if "/no_think" not in prompt:
            prompt = prompt.rstrip() + "\n\n/no_think"
    elif "/think" not in prompt and "/no_think" not in prompt:
        prompt = prompt.rstrip() + "\n\n/think"

    client = get_client(base_url=base_url, request_timeout=request_timeout)
    thinking_enabled = not disable_thinking
    last_exception: Exception = RuntimeError("No LM Studio attempt was made.")

    for attempt in range(1, max_retries + 1):
        started_at = _utc_now()
        started_monotonic = time.monotonic()
        base_event = {
            "schema_version": "lmstudio-attempt-v1",
            "case_id": case_id,
            "attempt": attempt,
            "max_attempts": max_retries,
            "model": model,
            "base_url": base_url,
            "prompt_sha256": prompt_sha256,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "enable_thinking": thinking_enabled,
            "request_timeout_seconds": request_timeout,
            "started_at": started_at,
        }
        _append_attempt_event(attempt_log_dir, case_id, {**base_event, "event": "started"})
        try:
            logger.info(
                "LM Studio request: case=%s | model=%s | max_tokens=%s | temperature=%s | "
                "enable_thinking=%s | request_timeout=%ss | attempt=%s/%s",
                case_id,
                model,
                max_tokens,
                temperature,
                thinking_enabled,
                request_timeout,
                attempt,
                max_retries,
            )
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                extra_body={"chat_template_kwargs": {"enable_thinking": thinking_enabled}},
            )
            choice = response.choices[0]
            text = (choice.message.content or "").strip()
            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
            completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
            total_tokens = getattr(usage, "total_tokens", 0) if usage else 0
            details = getattr(usage, "completion_tokens_details", None)
            reasoning_tokens = getattr(details, "reasoning_tokens", 0) if details else 0
            answer_tokens = max(0, completion_tokens - reasoning_tokens)
            finish_reason = choice.finish_reason
            duration = time.monotonic() - started_monotonic
            logger.info(
                "Tokens - prompt: %s | reasoning: %s | answer: %s | total: %s | finish: %s",
                prompt_tokens,
                reasoning_tokens,
                answer_tokens,
                total_tokens,
                finish_reason,
            )
            if finish_reason == "length":
                raise ContextTooSmallError(
                    "LM Studio exhausted the context or completion budget. "
                    f"prompt_tokens={prompt_tokens}, reasoning_tokens={reasoning_tokens}, "
                    f"answer_tokens={answer_tokens}, total_tokens={total_tokens}, max_tokens={max_tokens}."
                )
            if not text:
                reasoning_content = getattr(choice.message, "reasoning_content", None)
                raise RuntimeError(
                    "LM Studio returned empty answer content. "
                    f"reasoning_content_length={len(reasoning_content) if reasoning_content else 0}."
                )
            _append_attempt_event(
                attempt_log_dir,
                case_id,
                {
                    **base_event,
                    "event": "success",
                    "finished_at": _utc_now(),
                    "duration_seconds": duration,
                    "finish_reason": finish_reason,
                    "prompt_tokens": prompt_tokens,
                    "reasoning_tokens": reasoning_tokens,
                    "answer_tokens": answer_tokens,
                    "total_tokens": total_tokens,
                    "response_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                },
            )
            return text
        except Exception as exc:
            last_exception = exc
            _append_attempt_event(
                attempt_log_dir,
                case_id,
                {
                    **base_event,
                    "event": "failure",
                    "finished_at": _utc_now(),
                    "duration_seconds": time.monotonic() - started_monotonic,
                    "failure_type": _failure_type(exc),
                    "error_class": type(exc).__name__,
                    "error_message": str(exc),
                },
            )
            if attempt >= max_retries:
                raise
            wait_seconds = base_delay * (2 ** (attempt - 1))
            logger.warning("LM Studio attempt %s/%s failed: %s. Waiting %.0fs.", attempt, max_retries, exc, wait_seconds)
            time.sleep(wait_seconds)
    raise last_exception


def lmstudio_cfg(cfg: dict) -> dict:
    defaults = {
        "model": "qwen/qwen3.6-35b-a3b",
        "base_url": "http://127.0.0.1:1234/v1",
        "max_tokens": 12000,
        "temperature": 0.0,
        "disable_thinking": True,
        "request_timeout": 1800.0,
        "max_retries": 1,
        "attempt_log_dir": None,
    }
    return {**defaults, **cfg.get("lmstudio", {})}
