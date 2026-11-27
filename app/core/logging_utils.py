"""Structured INFO-level logging helpers with secret and binary data stripping.

Feature & Use Cases:
- Provides a shared application logger for NammaTicket services and routes.
- Logs function calls and GenAI SDK calls (model, prompt, config, output) at
  INFO level while automatically stripping inline binary/audio/base64 payloads
  and redacting any API keys or secret tokens.
"""

import logging
from typing import Any

SENSITIVE_KEYS = frozenset({"api_key", "gemini_api_key", "authorization", "token", "secret"})
INLINE_DATA_KEYS = frozenset({"data", "inline_data", "audio", "audio_bytes", "bytes"})
MAX_STRING_LOG_LEN = 500


def get_logger(name: str = "nammaticket") -> logging.Logger:
    """Return a configured INFO-level logger for the NammaTicket backend."""
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers and not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def sanitize_for_log(value: Any, secret_values: tuple[str, ...] = ()) -> Any:
    """Recursively strip inline binary/audio data and redact secrets for safe logging."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<binary:{len(value)} bytes>"

    if isinstance(value, str):
        cleaned = value
        for secret in secret_values:
            if secret:
                cleaned = cleaned.replace(secret, "[REDACTED]")
        if len(cleaned) > MAX_STRING_LOG_LEN:
            return f"{cleaned[:MAX_STRING_LOG_LEN]}...<truncated:{len(cleaned)} chars>"
        return cleaned

    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if lowered in SENSITIVE_KEYS:
                sanitized[key] = "[REDACTED]"
            elif lowered in INLINE_DATA_KEYS:
                size = len(item) if hasattr(item, "__len__") else "unknown"
                sanitized[key] = f"<inline_data_stripped:{size}>"
            else:
                sanitized[key] = sanitize_for_log(item, secret_values=secret_values)
        return sanitized

    if isinstance(value, (list, tuple)):
        return [sanitize_for_log(item, secret_values=secret_values) for item in value]

    return value


def log_function_call(
    func_name: str,
    params: dict[str, Any] | None = None,
    secret_values: tuple[str, ...] = (),
) -> None:
    """Log a backend function invocation and sanitized parameters at INFO level."""
    logger = get_logger()
    safe_params = sanitize_for_log(params or {}, secret_values=secret_values)
    logger.info("fn_call | fn=%s | params=%s", func_name, safe_params)


def log_genai_call(
    operation: str,
    model: str,
    params: dict[str, Any] | None = None,
    output: Any = None,
    secret_values: tuple[str, ...] = (),
) -> None:
    """Log a Google GenAI API call with sanitized parameters and output at INFO level."""
    logger = get_logger()
    safe_params = sanitize_for_log(params or {}, secret_values=secret_values)
    safe_output = sanitize_for_log(output, secret_values=secret_values)
    logger.info(
        "genai_call | op=%s | model=%s | params=%s | output=%s",
        operation,
        model,
        safe_params,
        safe_output,
    )
