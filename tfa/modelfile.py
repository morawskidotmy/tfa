"""Ollama-style Modelfile parsing for forecasting recipes."""

from __future__ import annotations

import math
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
        if directive == "FROM":
            if not rest:
                raise ModelfileError(f"line {number}: FROM needs a base model")
            model.base = rest
            seen_from = True
        elif directive in {"PARAM", "PARAMETER"}:
            if "=" in rest:
                key, _, value = rest.partition("=")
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
            model.target = rest or None
        elif directive == "HORIZON":
            try:
                model.horizon = int(rest)
            except ValueError:
                raise ModelfileError(f"line {number}: HORIZON must be an integer") from None
            if model.horizon <= 0:
                raise ModelfileError(f"line {number}: HORIZON must be positive")
        elif directive == "FREQ":
            model.freq = rest or None
        elif directive in {"TRAIN", "DATA"}:
            if not rest:
                raise ModelfileError(f"line {number}: {directive} needs a path or URL")
            if "://" in rest:
                model.train = rest
            else:
                path = Path(rest).expanduser()
                if not path.is_absolute():
                    path = (base_dir / path).expanduser()
                model.train = str(path.resolve())
        elif directive == "FILL":
            if rest not in {"interpolate", "ffill", "drop", "zero", "none"}:
                raise ModelfileError(
                    f"line {number}: FILL must be interpolate|ffill|drop|zero|none"
                )
            model.fill = rest
    if not seen_from or not model.base:
        raise ModelfileError("Modelfile is missing a FROM directive")
    return model


def parse_file(path: Path | str) -> Modelfile:
    path = Path(path).expanduser()
    if not path.is_file():
        raise ModelfileError(f"Modelfile not found: {path}")
    return parse(path.read_text(encoding="utf-8"), base_dir=path.parent)
