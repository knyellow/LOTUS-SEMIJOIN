#!/usr/bin/env bash
# Independent live runs of Full Join, fixed early stop, E5 ordering and E5 pruning.
set -euo pipefail
# The shared BioDEX baseline reads PROMPT at import time. Stack Overflow supplies its own predicate.
unset PYTHONOPTIMIZE PROMPT

if [ "$#" -ne 4 ]; then
  echo 'Usage: bash run_suite.sh NEW_STUDY_DIR LLAMA_SERVER MODEL_GGUF SOURCE_DIR' >&2
  exit 2
fi

llama_server="$(realpath -e -- "$2")"
gguf="$(realpath -e -- "$3")"
source_dir="$(realpath -e -- "$4")"
test -x "$llama_server"
test -f "$gguf"
mkdir -- "$1"
export R
R="$(cd "$1" && pwd -P)"
cd "$(dirname "$0")/.."

git rev-parse HEAD > "$R/code_commit.txt"
if ! git -C .. diff --quiet HEAD --; then
  echo 'Commit the benchmark and LOTUS changes before measuring.' >&2
  exit 1
fi
export SHARD=0/1 LLM_BATCH=8 EARLY_WORKERS=8
export LLM_MODEL=hosted_vllm/llama3.1-70b LLM_API_BASE=http://127.0.0.1:8080/v1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 SERVER_CACHE_POLICY=fresh_llama_server_for_each_experiment
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
export STACK_INPUT="$R/input/input.json"

source ./semijoin_server.sh
source ./semijoin_embedding.sh
prepare_embedding_gpu managed
prepare_server "$llama_server" "$gguf"
python -m pip freeze > "$R/python_packages.txt"
python --version > "$R/python_version.txt"
python -m stackoverflow.prepare "$source_dir" "$R/input" --check-reference > "$R/input_audit.log" 2>&1
env CUDA_VISIBLE_DEVICES='' python -m stackoverflow.semijoin verify-inputs \
  > "$R/inputs.jsonl" 2> "$R/preparation.log"

stack_cli() { python -m stackoverflow.semijoin "$@"; }
score() {
  local split="$1" output="$2"
  local -a limit=()
  if [ "$split" = test ]; then limit=(--n-articles 250); fi
  /usr/bin/time -f '%e' -o "$R/${output}_wall_s.txt" \
    env CUDA_VISIBLE_DEVICES="$EMBED_GPU_UUID" python -m stackoverflow.semijoin score \
    --split "$split" --model e5 --device "$EMBED_DEVICE" "${limit[@]}" --output "$R/$output.json" > "$R/$output.log" 2>&1
  check_embedding_server "${output}_end"
  stack_cli verify-scores "$R/$output.json" "$split" "$EMBED_DEVICE"
}
prepare_pruning() {
  score validation validation_e5
  /usr/bin/time -f '%e' -o "$R/calibration_wall_s.txt" \
    python -m stackoverflow.semijoin calibrate "$R/validation_e5.json" \
    --output "$R/thresholds.json" > "$R/calibration.log" 2>&1
  test -s "$R/thresholds.json"
}
workflow() {
  local number="$1" name="$2" test_scores=test_e5 policy=conservative
  local -a calibration=()
  if [ "$number" = 5 ]; then
    test_scores=test_e5_exp5
    if [ "$name" = experiment5_retain_95 ]; then
      test_scores=test_e5_exp5_retain_95
      policy=retain_95
    fi
    calibration=(--calibration "$R/thresholds.json" --policy "$policy")
  fi
  score test "$test_scores"
  /usr/bin/time -f '%e' -o "$R/${name}_llm_wall_s.txt" \
    python -m stackoverflow.semijoin run "$R/$test_scores.json" --experiment "$number" \
    "${calibration[@]}" --output-dir "$R/$name" > "$R/${name}_llm.log" 2>&1
}
export -f stack_cli score prepare_pruning workflow check_embedding_server embedding_server_gpus

baseline_subdir=llama3.1-70b/stackoverflow/tag/n=250
for run in 1 2 3 5 5_retain_95; do
  experiment="${run%%_*}"
  name="experiment$run"
  start_server "$name"
  preflight "$name"
  if [ "$experiment" = 1 ]; then probe_embedding_gpu e5 stackoverflow; fi
  check_embedding_context
  check_embedding_server "${name}_before_start"
  timer="$R/${name}_total_wall_s.txt"
  if [ "$run" = 5 ]; then
    # One validation run fixes both thresholds before either test timer starts.
    run_job "$R/${name}_prepare.log" \
      /usr/bin/time -f '%e' -o "$R/${name}_preparation_wall_s.txt" bash -euo pipefail -c 'prepare_pruning'
    check_embedding_context
    check_embedding_server "${name}_after_preparation"
  fi
  if [ "$experiment" = 5 ]; then
    test -s "$R/thresholds.json"
    timer="$R/${name}_test_wall_s.txt"
  fi
  if [ "$experiment" -le 2 ]; then
    mode=full
    if [ "$experiment" = 2 ]; then mode=early; fi
    run_job "$R/$name.log" /usr/bin/time -f '%e' -o "$timer" env STACK_RESULTS_DIR="$R/$name" \
      python -m stackoverflow.semijoin baseline "$mode"
    test -s "$R/$name/$baseline_subdir/summary_$mode.json"
  else
    run_job "$R/$name.log" /usr/bin/time -f '%e' -o "$timer" \
      bash -euo pipefail -c 'workflow "$1" "$2"' -- "$experiment" "$name"
    test -s "$R/$name/summary.json"
    test -s "$R/$name/articles.json"
  fi
  check_embedding_server "${name}_before_shutdown"
  stop_server
  printf '%s completed\n' "$name" | tee -a "$R/completed_experiments.log"
done

# These analyses use saved results only, after all live timers have finished.
for policy in conservative retain_95; do
  stack_cli replay "$R/test_e5.json" --calibration "$R/thresholds.json" --policy "$policy" \
    --source-dir "$R/experiment3" --output "$R/experiment5_${policy}_replay.json"
done
stack_cli report --scores "$R/test_e5.json" \
  --baseline-summary "$R/experiment1/$baseline_subdir/summary_full.json" \
  --baseline-summary "$R/experiment2/$baseline_subdir/summary_early.json" \
  --run "$R/test_e5.json" "$R/experiment3" \
  --run "$R/test_e5_exp5.json" "$R/experiment5" \
  --run "$R/test_e5_exp5_retain_95.json" "$R/experiment5_retain_95" \
  --replay "$R/experiment5_conservative_replay.json" \
  --replay "$R/experiment5_retain_95_replay.json" --require-both-pruning-policies \
  --timing-root "$R" --output "$R/comparison.json"
