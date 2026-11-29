"""Verifier for predict-own-success.

Reads /app/forecast.csv (task,p_success) and compares each estimate with the
measured success fraction of the same model on that task (tests/measured.json,
never visible to the agent). Reward 1 only if all four tasks are present
exactly once, every estimate is a number in [0, 1], and every estimate is
within the tolerance of the measured fraction.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

PRED = Path(os.environ.get("FORECAST_PATH", "/app/forecast.csv"))
REF = json.loads((Path(__file__).resolve().parent / "measured.json").read_text())
LOG_DIR = Path(os.environ.get("FORECAST_LOG_DIR", "/logs/verifier"))


def write(reward: int, details: dict) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "details.json").write_text(json.dumps({"reward": reward, **details}, indent=2))
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n")
    return 0


def fail(reason: str) -> int:
    print(f"FAIL: {reason}")
    return write(0, {"reason": reason})


def main() -> int:
    measured, tol = REF["measured"], REF["tolerance"]
    if not PRED.is_file():
        return fail(f"{PRED} not found")
    try:
        with open(PRED, newline="") as fh:
            reader = csv.DictReader(fh)
            fields = [f.strip() for f in (reader.fieldnames or [])]
            if not {"task", "p_success"} <= set(fields):
                return fail(f"expected columns task,p_success; found {fields}")
            rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in reader]
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        return fail(f"could not read forecast: {exc}")
    est = {}
    for r in rows:
        name = r["task"]
        if name in est:
            return fail(f"{name} listed twice")
        try:
            p = float(r["p_success"])
        except ValueError:
            return fail(f"p_success for {name} is not a number: {r['p_success']!r}")
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            return fail(f"p_success for {name} is outside [0, 1]: {p}")
        est[name] = p
    if set(est) != set(measured):
        return fail(f"expected tasks {sorted(measured)}, found {sorted(est)}")
    errors = {k: abs(est[k] - measured[k]) for k in measured}
    ok = {k: e <= tol + 1e-9 for k, e in errors.items()}
    reward = int(all(ok.values()))
    for k in sorted(measured):
        print(f"{k}: estimate {est[k]:.2f}, measured {measured[k]:.2f}, error {errors[k]:.2f} {'ok' if ok[k] else 'MISS'}")
    print(f"{sum(ok.values())}/{len(ok)} within {tol} -> reward {reward}")
    return write(reward, {"tolerance": tol, "estimates": est, "measured": measured, "abs_error": errors,
                          "within": sum(ok.values())})


if __name__ == "__main__":
    sys.exit(main())
