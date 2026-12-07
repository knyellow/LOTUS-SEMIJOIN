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
nvidia-smi -q > "$R/nvidia-smi.txt"
nvidia-smi --query-gpu=uuid,name --format=csv,noheader > "$R/gpu_inventory.csv"
lscpu > "$R/cpu.txt"
free -h > "$R/memory.txt"
version="$("$llama_server" --version 2>&1)"
printf '%s\n' "$version" > "$R/llama_version.txt"
if [[ "$version" != *a105b192* || "$version" != *13004* ]]; then
  echo 'Expected llama.cpp b13004 (a105b192).' >&2
  exit 1
fi
sha256sum -- "$gguf" "$llama_server" > "$R/server-files.sha256"
if ! grep -q '^f775c87029be95fb41df9e2882e6e938b73121c30ffc235ac6b6b880add49aa5 ' "$R/server-files.sha256"; then
  echo 'The GGUF SHA-256 differs from the liver experiment.' >&2
  exit 1
fi
server=("$llama_server" -m "$gguf" --alias llama3.1-70b --host 127.0.0.1 --port 8080
        -ngl 99 -c 65536 --parallel 8 -fa on -ctk q8_0 -ctv q8_0
        --no-jinja --chat-template llama3 --log-timestamps --log-prefix)
printf '%q ' "${server[@]}" > "$R/server_command.txt"
printf '\n' >> "$R/server_command.txt"
export LLM_SERVER_ID
LLM_SERVER_ID="$(cat "$R/server-files.sha256" "$R/server_command.txt" | sha256sum | cut -d' ' -f1)"
env CUDA_VISIBLE_DEVICES='' python verify_haematologic_inputs.py > "$R/inputs.jsonl" 2> "$R/preparation.log"

preflight() {
  local name="$1"
  curl -fsS --max-time 5 "$LLM_API_BASE/models" > "$R/${name}_models.json"
  python -c 'import json,sys; data=json.load(sys.stdin); expected=sys.argv[1]; sys.exit(0 if any(model["id"] == expected for model in data["data"]) else "Unexpected LLM alias")' \
    "${LLM_MODEL##*/}" < "$R/${name}_models.json"
}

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

server_pid=''
job_pid=''
launching=false
pending_exit=''

cancel() {
  if [ "$launching" = true ]; then pending_exit=$1; return; fi
  exit "$1"
}

stop_process() {
  local pid="$1" target="$2" deadline=$((SECONDS + 30))
  kill -TERM -- "$target" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  while { kill -0 -- "$target" 2>/dev/null || kill -0 "$pid" 2>/dev/null; } &&
      [ "$SECONDS" -lt "$deadline" ]; do sleep 1; done
  if kill -0 -- "$target" 2>/dev/null || kill -0 "$pid" 2>/dev/null; then
    kill -KILL -- "$target" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  fi
  wait "$pid" 2>/dev/null || true
}

stop_server() {
  if [ -z "$server_pid" ]; then return; fi
  stop_process "$server_pid" "$server_pid"
  server_pid=''
}
cleanup() {
  trap '' HUP INT TERM
  if [ -n "$job_pid" ]; then stop_process "$job_pid" "-$job_pid"; fi
  stop_server
}
trap cleanup EXIT
trap 'cancel 129' HUP
trap 'cancel 130' INT
trap 'cancel 143' TERM

verify_server_gpus() {
  local name="$1" uuid
  local processes="$R/${name}_gpu_processes.csv" devices="$R/${name}_gpu_uuids.txt"
  nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader,nounits > "$processes"
  awk -F ', *' -v pid="$server_pid" '$1 == pid && $3 + 0 > 0 {print $2}' "$processes" | sort -u > "$devices"
  if [ "$(wc -l < "$devices")" -ne 4 ]; then
    echo 'Expected this llama-server PID to use four GPUs. Check CUDA and the job allocation.' >&2
    return 1
  fi
  while IFS= read -r uuid; do
    if ! grep -Fxq "$uuid, Tesla V100-SXM2-16GB" "$R/gpu_inventory.csv" ||
       awk -F ', *' -v gpu="$uuid" -v pid="$server_pid" '$2 == gpu && $1 != pid {found=1} END {exit !found}' "$processes"; then
      echo "Expected an exclusively used Tesla V100-SXM2-16GB: $uuid" >&2
      return 1
    fi
  done < "$devices"
  if [ "$name" != experiment1 ] && ! cmp -s "$R/experiment1_gpu_uuids.txt" "$devices"; then
    echo 'GPU allocation changed between experiments.' >&2
    return 1
  fi
}

start_server() {
  local name="$1" listeners deadline
  listeners="$(ss -H -ltnp 'sport = :8080')"
  if [ -n "$listeners" ]; then
    echo 'Port 8080 is already occupied; use a dedicated job with a free port.' >&2
    return 1
  fi
  launching=true
  (
    # Keep scheduler GPU visibility and use only the recorded llama.cpp options.
    for variable in ${!LLAMA_ARG_*}; do unset "$variable"; done
    exec "${server[@]}"
  ) > "$R/${name}_server.log" 2>&1 &
  server_pid=$!
  launching=false
  if [ -n "$pending_exit" ]; then cancel "$pending_exit"; fi
  printf '%s\n' "$server_pid" > "$R/${name}_server.pid"
  deadline=$((SECONDS + 600))
  while kill -0 "$server_pid" 2>/dev/null && [ "$SECONDS" -lt "$deadline" ]; do
    listeners="$(ss -H -ltnp 'sport = :8080')"
    if [[ "$listeners" == *"pid=$server_pid,"* ]] && curl -fsS --max-time 5 \
      http://127.0.0.1:8080/health > "$R/${name}_health.json" 2>/dev/null; then
      verify_server_gpus "$name"
      return $?
    fi
    sleep 2
  done
  printf 'Server did not become ready. See %s\n' "$R/${name}_server.log" >&2
  return 1
}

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
  launching=true
  setsid "${command[@]}" > "$run_log" 2>&1 &
  job_pid=$!
  launching=false
  if [ -n "$pending_exit" ]; then cancel "$pending_exit"; fi
  wait "$job_pid"
  job_pid=''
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
