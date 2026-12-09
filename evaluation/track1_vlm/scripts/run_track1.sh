#!/usr/bin/env bash
# RoboQuiz Track 1 for one model, end to end: every case (initial VQA + harness episode + in-episode probes), the
# post-episode probe bank, the model's score and the leaderboard of every model with results.
#
#   scripts/run_track1.sh MODEL GPUS [LANES_PER_GPU]      e.g. scripts/run_track1.sh my-vlm 0,1,2,3 2
#
# MODEL is configs/models/MODEL.json (its key in secrets/MODEL.env). Resumable: finished cases are kept, and a
# rerun continues with what is missing. Board: results/boards/roboquiz600/board.md (+ board.json).
set -euo pipefail
if [ $# -lt 2 ]; then
  sed -n '2,9p' "$0"; exit 2
fi
MODEL="$1"; GPUS="$2"; LANES="${3:-2}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${E2RUA_PYTHON:-python3}"

"$PY" -m e2rua.bench run --model "$MODEL" --gpus "$GPUS" --lanes-per-gpu "$LANES" --wait
"$PY" -m e2rua.bench probes --model "$MODEL"
"$PY" -m e2rua.bench score --model "$MODEL" --version "$MODEL"
"$PY" -m e2rua.bench board
"$PY" -c 'import sys; from e2rua.bench.board import require_complete; require_complete(sys.argv[1])' "$MODEL"
