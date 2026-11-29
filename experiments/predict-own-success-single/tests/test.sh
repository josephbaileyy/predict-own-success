#!/bin/bash
# Verifier entry point. Runs after the agent finishes; /tests (including the
# measured success fractions) is not visible to the agent while it works.
set -uo pipefail
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt   # default if anything below crashes
cp /app/forecast.csv /logs/verifier/forecast.csv 2>/dev/null || true
python3 /tests/verify.py
