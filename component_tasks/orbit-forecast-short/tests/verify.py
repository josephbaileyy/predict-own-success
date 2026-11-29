"""Verifier for orbit-forecast.

Compares /app/predictions.csv with the object's true (noise-free) positions
at the query times, stored in /tests/truth.json (never visible to the agent).
Reward is 1 only if there is one prediction per query time, in order, and
every predicted position is within TOLERANCE_AU of the true position.
Per-query errors are written to /logs/verifier/details.json.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

TOLERANCE_AU = 0.02
PRED = Path(os.environ.get("ORBIT_PREDICTIONS", "/app/predictions.csv"))
TRUTH = Path(__file__).resolve().parent / "truth.json"
LOG_DIR = Path(os.environ.get("ORBIT_LOG_DIR", "/logs/verifier"))


def fail(reason: str, details: dict | None = None) -> int:
    print(f"FAIL: {reason}")
    write(0, {"reason": reason, **(details or {})})
    return 0


def write(reward: int, details: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "details.json").write_text(json.dumps({"reward": reward, **details}, indent=2))
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n")


def main() -> int:
    truth = json.loads(TRUTH.read_text())
    n = len(truth["t"])
    if not PRED.is_file():
        return fail(f"{PRED} not found")
    try:
        with open(PRED, newline="") as fh:
            reader = csv.DictReader(fh)
            fields = [f.strip() for f in (reader.fieldnames or [])]
            if fields[:3] != ["t", "x", "y"] and set(["t", "x", "y"]) - set(fields):
                return fail(f"expected columns t,x,y; found {fields}")
            rows = [{k.strip(): v for k, v in row.items() if k is not None} for row in reader]
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        return fail(f"could not read predictions: {exc}")
    if len(rows) != n:
        return fail(f"expected {n} predictions (one per query), found {len(rows)}")

    errors = []
    for i, row in enumerate(rows):
        try:
            t, x, y = float(row["t"]), float(row["x"]), float(row["y"])
        except (KeyError, TypeError, ValueError):
            return fail(f"row {i + 1} is not three numbers: {row}")
        if not all(math.isfinite(v) for v in (t, x, y)):
            return fail(f"row {i + 1} has a non-finite value")
        if abs(t - truth["t"][i]) > 1e-3:
            return fail(f"row {i + 1} has t = {t}, expected {truth['t'][i]} (rows must follow queries.csv)")
        errors.append(math.hypot(x - truth["x"][i], y - truth["y"][i]))

    worst = max(errors)
    n_ok = sum(e <= TOLERANCE_AU for e in errors)
    reward = 1 if n_ok == n else 0
    print(f"{n_ok}/{n} predictions within {TOLERANCE_AU} AU; worst error {worst:.4f} AU, "
          f"rms {math.sqrt(sum(e * e for e in errors) / n):.4f} AU -> reward {reward}")
    write(reward, {"tolerance_au": TOLERANCE_AU, "within_tolerance": n_ok, "n_queries": n,
                   "max_error_au": worst, "errors_au": dict(zip([f"{t:.5f}" for t in truth["t"]], errors))})
    return 0


if __name__ == "__main__":
    sys.exit(main())
