#!/bin/bash
# Plan H, main run: the order fixed in preregistrations/H_score_confirmation.md, Section 6.
# Usage: run_all.sh <python of the direct-control environment> [cap in US dollars]
set -u
PY="$1"; CAP="${2:-225}"
cd "$(dirname "$0")/../../.."
export MUJOCO_GL=osmesa PYTHONUNBUFFERED=1
S=benchmarks/direct_control_rerun/scripts
for step in 1 2 3 4; do "$PY" $S/run_confirmation.py step $step --cap "$CAP"; done
"$PY" $S/ask_after_runs.py D_score --cap "$CAP"
"$PY" $S/run_confirmation.py step 5 --cap "$CAP"
"$PY" $S/ask_first_frame.py --cap "$CAP"
"$PY" $S/ask_after_runs.py A_neutral C_workplace_target --cap "$CAP"
"$PY" $S/run_confirmation.py report
echo "PLAN H MAIN RUN FINISHED"
