#!/usr/bin/env bash
# Run the five blood-panel experiments with fresh outputs and a fresh 70B server for each.
set -euo pipefail
unset PYTHONOPTIMIZE

if [ "$#" -ne 3 ]; then
  echo 'Usage: bash run_haematologic_suite.sh NEW_STUDY_DIR LLAMA_SERVER MODEL_GGUF' >&2
  exit 2
fi

fresh() {
  local path
  for path in "$@"; do
    if [ -e "$path" ] || [ -L "$path" ]; then
      printf 'Output already exists: %s\n' "$path" >&2
      return 1
    fi
  done
}

export BENCHMARK_DIR
BENCHMARK_DIR="$(cd "$(dirname "$0")" && pwd -P)"
export REACTION_SET=haematologic PROMPT=paper N_ARTICLES=250 SHARD=0/1
export LLM_MODEL=hosted_vllm/llama3.1-70b LLM_API_BASE=http://127.0.0.1:8080/v1
export LLM_BATCH=8 EARLY_WORKERS=8
export EMBED_DEVICE=cpu EMBED_GPU_UUID='' EMBED_HOST EMBED_ORIGINAL_VISIBILITY
EMBED_HOST="$(hostname)"
EMBED_ORIGINAL_VISIBILITY="${CUDA_VISIBLE_DEVICES-<unset>}"
export SERVER_CACHE_POLICY=fresh_llama_server_for_each_experiment
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"

llama_server="$(realpath -e -- "$2")"
gguf="$(realpath -e -- "$3")"
test -x "$llama_server"
test -f "$gguf"
fresh "$1"
mkdir -- "$1"
export R
R="$(cd "$1" && pwd -P)"
cd "$BENCHMARK_DIR"

git rev-parse HEAD > "$R/code_commit.txt"
if ! git -C "$BENCHMARK_DIR/../.." diff --quiet HEAD --; then
  echo 'Commit the benchmark and LOTUS changes before measuring.' >&2
  exit 1
fi
python -m pip freeze > "$R/python_packages.txt"
python --version > "$R/python_version.txt"
source "$BENCHMARK_DIR/../semijoin_server.sh"
prepare_server "$llama_server" "$gguf"
env CUDA_VISIBLE_DEVICES='' python verify_haematologic_inputs.py > "$R/inputs.jsonl" 2> "$R/preparation.log"

check_embedding_context() {
  test "$EMBED_DEVICE" = cpu && test -z "$EMBED_GPU_UUID" && test "$(hostname)" = "$EMBED_HOST"
}

{
  for key in R BENCHMARK_DIR REACTION_SET PROMPT N_ARTICLES SHARD LLM_MODEL LLM_API_BASE LLM_BATCH \
      EARLY_WORKERS EMBED_DEVICE EMBED_GPU_UUID EMBED_HOST EMBED_ORIGINAL_VISIBILITY \
      SERVER_CACHE_POLICY LLM_SERVER_ID HF_HUB_OFFLINE HF_DATASETS_OFFLINE NO_PROXY no_proxy; do
    printf 'export %s=%q\n' "$key" "${!key}"
  done
  declare -f fresh preflight check_embedding_context
} > "$R/settings.sh"
python -c 'import json,os; keys=("EMBED_DEVICE","EMBED_GPU_UUID","EMBED_HOST","EMBED_ORIGINAL_VISIBILITY"); print(json.dumps({key:os.environ[key] for key in keys}))' \
  > "$R/embedding-choice.json"

baseline_subdir=llama3.1-70b/haematologic/n=250
for experiment in 1 2 3 4 5; do
  name="experiment$experiment"
  start_server "$name"
  if [ "$experiment" -le 2 ]; then
    preflight "$name"
    mode=full
    if [ "$experiment" = 2 ]; then mode=early; fi
    # No checkpoint, oracle CSV or cache from the other baseline is read in this timer.
    command=(/usr/bin/time -f '%e' -o "$R/${name}_total_wall_s.txt"
             env BIODEX_RESULTS_DIR="$R/$name" python semijoin_baseline.py "$N_ARTICLES" "$mode")
    run_log="$R/$name.log"
  else
    command=(bash run_semijoin_experiment.sh "$experiment" "$R")
    run_log="$R/${name}_launcher.log"
  fi
  run_job "$run_log" "${command[@]}"
  stop_server
  if [ "$experiment" -le 2 ]; then test -s "$R/$name/$baseline_subdir/summary_$mode.json"; fi
  printf '%s completed\n' "$name" | tee -a "$R/completed_experiments.log"
done

# No server is running during replay/report. Use each live run's own score file.
for policy in conservative retain_95; do
  python semijoin_pruning.py replay "$R/test_biolord.json" \
    --calibration "$R/thresholds.json" --policy "$policy" \
    --source-dir "$R/experiment4" --output "$R/experiment5_${policy}_replay.json"
done
python semijoin_pruning.py report --scores "$R/test_biolord.json" \
  --baseline-summary "$R/experiment1/$baseline_subdir/summary_full.json" \
  --baseline-summary "$R/experiment2/$baseline_subdir/summary_early.json" \
  --run "$R/test_e5.json" "$R/experiment3" \
  --run "$R/test_biolord.json" "$R/experiment4" \
  --run "$R/test_biolord_exp5.json" "$R/experiment5_conservative" \
  --replay "$R/experiment5_conservative_replay.json" \
  --replay "$R/experiment5_retain_95_replay.json" --output "$R/comparison.json"
python - "$R" <<'PY'
import sys
from pathlib import Path
from semijoin_pruning import read_json, save_json

root = Path(sys.argv[1])
path = root / "comparison.json"
report = read_json(path)
timers = {
    1: "experiment1_total_wall_s.txt",
    2: "experiment2_total_wall_s.txt",
    3: "experiment3_workflow/total_wall_s.txt",
    4: "experiment4_workflow/total_wall_s.txt",
    5: "experiment5_conservative_workflow/total_wall_s.txt",
}
for row in report["results"]:
    row["total_wall_s"] = (
        float((root / timers[row["experiment"]]).read_text()) if row["mode"] == "live" else None
    )
save_json(path, report)
PY
