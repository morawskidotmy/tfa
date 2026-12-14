#!/usr/bin/env python3
"""Append a synthetic observation to a CSV every few seconds.

Run this in one terminal, then ``tfa live auto --source examples/live.csv``
in another to watch the feedback loop train and re-forecast.
"""

from __future__ import annotations

import argparse
import math
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


def make_history(path: Path, rows: int = 168) -> datetime:
    start = datetime.now().replace(minute=0, second=0, microsecond=0) - timedelta(hours=rows)
    lines = ["timestamp,sales"]
    rng = np.random.default_rng(7)
    for i in range(rows):
        value = 100 + 0.18 * i + 14 * math.sin(2 * math.pi * i / 24) + rng.normal(0, 2.2)
        lines.append(f"{start + timedelta(hours=i):%Y-%m-%d %H:%M:%S},{value:.2f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return start + timedelta(hours=rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="examples/live.csv")
    parser.add_argument("--interval", type=float, default=3.0)
    parser.add_argument("--rows", type=int, default=168)
    parser.add_argument("--steps", type=int, default=0, help="0 = forever")
    args = parser.parse_args()

    path = Path(args.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    next_time = make_history(path, args.rows)
    rng = np.random.default_rng(99)
    step = 0
    print(f"feeding {path} every {args.interval}s (Ctrl-C to stop)")
    try:
        while True:
            value = 100 + 0.18 * (args.rows + step) + 14 * math.sin(
                2 * math.pi * (args.rows + step) / 24
            ) + rng.normal(0, 2.2)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(f"{next_time:%Y-%m-%d %H:%M:%S},{value:.2f}\n")
            print(f"{next_time:%H:%M:%S}  {value:.2f}")
            next_time += timedelta(hours=1)
            step += 1
            if args.steps and step >= args.steps:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
