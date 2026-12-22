"""Process-wide configuration and small filesystem helpers."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

APP_NAME = "tfa"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11435
DEFAULT_MODEL = "auto"
DEFAULT_HORIZON = 12

MODEL_SCHEMA_VERSION = 1


def home() -> Path:
    """Root of the local store (``~/.tfa`` by default)."""
    try:
        return Path(os.environ.get("TFA_HOME", "~/.tfa")).expanduser()
    except (OSError, RuntimeError, ValueError) as exc:
        raise OSError(f"invalid TFA_HOME path: {exc}") from exc


def models_dir() -> Path:
    path = home() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def host_from_env() -> str | None:
    value = os.environ.get("TFA_HOST", "").strip()
    return value or None


def normalize_host(host: str | None) -> str:
    """Turn ``127.0.0.1`` / ``host:port`` / ``http://host:port`` into a base URL."""
    if not host:
        host = f"{DEFAULT_HOST}:{DEFAULT_PORT}"
    host = host.strip().rstrip("/")
    if host.startswith(("http://", "https://")):
        return host
    return f"http://{host}"


def host_port(host: str | None) -> tuple[str, int]:
    host = host or f"{DEFAULT_HOST}:{DEFAULT_PORT}"
    if "://" in host:
        parsed = urlparse(host)
        return parsed.hostname or DEFAULT_HOST, parsed.port or DEFAULT_PORT
    if ":" in host:
        name, _, port = host.rpartition(":")
        return name or DEFAULT_HOST, int(port)
    return host, DEFAULT_PORT


def human_size(num: int | float) -> str:
    value = float(num)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"
