"""Ollama-style Modelfile parsing for forecasting recipes."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path


class ModelfileError(ValueError):
    pass


@dataclass
class Modelfile:
    base: str
    params: dict = field(default_factory=dict)
    target: str | None = None
    horizon: int | None = None
    freq: str | None = None
    train: str | None = None
    fill: str | None = None
    raw: str = ""

    def to_dict(self) -> dict:
        return {
            "from": self.base,
            "params": self.params,
            "target": self.target,
            "horizon": self.horizon,
            "freq": self.freq,
            "train": self.train,
            "fill": self.fill,
        }


DIRECTIVES = {
    "FROM",
    "PARAM",
    "PARAMETER",
    "TARGET",
    "HORIZON",
    "FREQ",
    "TRAIN",
    "DATA",
    "FILL",
}


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        return text[1:-1]
    return text


def _parse_value(text: str):
    text = text.strip()
    if not text:
        raise ModelfileError("missing value")
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        return text[1:-1]
    lowered = text.lower()
    if lowered in {"true", "yes"}:
        return True
    if lowered in {"false", "no"}:
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        return text
    if not math.isfinite(number):
        raise ModelfileError(f"non-finite number {text!r}")
    return number


def _strip_comment(line: str) -> str:
    quote: str | None = None
    for i, char in enumerate(line):
        if quote:
            if char == quote:
                quote = None
        elif char in {'"', "'"}:
            quote = char
        elif char == "#":
            return line[:i]
    return line


def parse(text: str, base_dir: Path | str | None = None) -> Modelfile:
    base_dir = Path(base_dir) if base_dir else Path.cwd()
    raw = text
    model = Modelfile(base="", raw=raw)
    seen_from = False
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw_line).strip()
        if not line:
            continue
        parts = line.split(None, 1)
        directive = parts[0].upper()
        rest = parts[1].strip() if len(parts) > 1 else ""
        if directive not in DIRECTIVES:
            raise ModelfileError(f"line {number}: unknown directive {parts[0]!r}")
        value_text = _unquote(rest)
        if directive == "FROM":
            if not value_text:
                raise ModelfileError(f"line {number}: FROM needs a base model")
            model.base = value_text
            seen_from = True
        elif directive in {"PARAM", "PARAMETER"}:
            pair = re.match(r"^([^\s=]+)\s*=\s*(.*)$", rest)
            if pair:
                key, value = pair.group(1), pair.group(2)
            else:
                chunks = rest.split(None, 1)
                if len(chunks) < 2:
                    raise ModelfileError(f"line {number}: PARAM needs a name and a value")
                key, value = chunks
            key = key.strip()
            if not key:
                raise ModelfileError(f"line {number}: PARAM needs a name")
            model.params[key] = _parse_value(value)
        elif directive == "TARGET":
            model.target = value_text or None
        elif directive == "HORIZON":
            try:
                model.horizon = int(value_text)
            except ValueError:
                raise ModelfileError(f"line {number}: HORIZON must be an integer") from None
            if model.horizon <= 0:
                raise ModelfileError(f"line {number}: HORIZON must be positive")
        elif directive == "FREQ":
            model.freq = value_text or None
        elif directive in {"TRAIN", "DATA"}:
            if not value_text:
                raise ModelfileError(f"line {number}: {directive} needs a path or URL")
            if "://" in value_text:
                model.train = value_text
            else:
                try:
                    path = Path(value_text).expanduser()
                    if not path.is_absolute():
                        path = (Path(base_dir).expanduser() / path).expanduser()
                    model.train = str(path.resolve())
                except (OSError, RuntimeError, ValueError) as exc:
                    raise ModelfileError(
                        f"line {number}: invalid {directive} path {value_text!r}: {exc}"
                    ) from exc
        elif directive == "FILL":
            if value_text not in {"interpolate", "ffill", "drop", "zero", "none"}:
                raise ModelfileError(
                    f"line {number}: FILL must be interpolate|ffill|drop|zero|none"
                )
            model.fill = value_text
    if not seen_from or not model.base:
        raise ModelfileError("Modelfile is missing a FROM directive")
    return model


def parse_file(path: Path | str) -> Modelfile:
    try:
        path = Path(path).expanduser()
        if not path.is_file():
            raise ModelfileError(f"Modelfile not found: {path}")
        return parse(path.read_text(encoding="utf-8"), base_dir=path.parent)
    except (OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, ModelfileError):
            raise
        raise ModelfileError(f"invalid Modelfile path {path!r}: {exc}") from exc
