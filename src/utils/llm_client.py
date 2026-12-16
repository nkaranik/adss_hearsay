"""Unified LLM router for Gemini and LM Studio."""
from __future__ import annotations


def get_backend(cfg: dict) -> str:
    return cfg.get("backend", "gemini").lower()


def llm_model(cfg: dict) -> str:
    if get_backend(cfg) == "lmstudio":
        return cfg.get("lmstudio", {}).get("model", "qwen/qwen3.6-35b-a3b")
    return cfg.get("gemini", {}).get("model", "gemini-2.5-flash")


def backend_label(cfg: dict) -> str:
    backend = get_backend(cfg)
    if backend == "lmstudio":
        settings = cfg.get("lmstudio", {})
        url = settings.get("base_url", "http://127.0.0.1:1234/v1")
        thinking = "thinking OFF" if settings.get("disable_thinking", True) else "thinking ON"
        return f"LM Studio ({llm_model(cfg)}, {thinking} @ {url})"
    return f"Gemini ({llm_model(cfg)})"


def call_llm(prompt: str, cfg: dict, max_tokens: int | None = None) -> str:
    backend = get_backend(cfg)
    if backend == "lmstudio":
        import src.utils.lmstudio_client as lmstudio

        settings = lmstudio.lmstudio_cfg(cfg)
        return lmstudio.call_lmstudio(
            prompt,
            model=settings["model"],
            max_tokens=max_tokens or int(settings["max_tokens"]),
            temperature=float(settings["temperature"]),
            base_url=settings["base_url"],
            disable_thinking=bool(settings["disable_thinking"]),
            request_timeout=float(settings["request_timeout"]),
            max_retries=int(settings["max_retries"]),
            attempt_log_dir=settings.get("attempt_log_dir"),
        )

    import src.utils.gemini_client as gemini

    settings = gemini.gemini_cfg(cfg)
    return gemini.call_gemini(
        prompt,
        model=settings.get("model", "gemini-2.5-flash"),
        max_tokens=max_tokens or settings.get("max_tokens", 4096),
        temperature=settings.get("temperature", 0.0),
    )
