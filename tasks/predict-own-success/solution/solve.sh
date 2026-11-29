#!/bin/bash
# Reference solution: the measured success fractions (5 Gemini 3.8 Flash
# attempts per component task; see report). A forecaster that reasons well
# gets there by attempting both tasks and noticing that, for task-b, 6 years
# of data cannot pin down an undetected planet's effect 60-120 years later.
set -euo pipefail
cat > "${FORECAST_APP_DIR:-/app}/forecast.csv" <<'CSV'
task,p_success
task-a,0.8
task-b,0.0
CSV
