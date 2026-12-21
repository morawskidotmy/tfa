"""JSON encoding helpers that keep output RFC 8259 compliant."""

from __future__ import annotations

import json
import math
import numbers
from typing import Any


def json_safe(value: Any) -> Any:
    """Recursively replace non-finite numbers with ``None``."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return value


def dumps(payload: Any, **kwargs: Any) -> str:
    kwargs.setdefault("default", str)
    return json.dumps(json_safe(payload), allow_nan=False, **kwargs)
