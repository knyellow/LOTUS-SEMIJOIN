# Shared lifecycle for isolated 70B benchmark runs. Source in a Bash launcher.

prepare_server() {
  local llama_server="$1" gguf="$2" version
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
  printf '%s\n' "${LLM_GPU_UUIDS:-${CUDA_VISIBLE_DEVICES-<unset>}}" > "$R/server_cuda_visibility.txt"
  export LLM_SERVER_ID
  LLM_SERVER_ID="$(cat "$R/server-files.sha256" "$R/server_command.txt" "$R/server_cuda_visibility.txt" | sha256sum | cut -d' ' -f1)"
}

preflight() {
  local name="$1"
  curl -fsS --max-time 5 "$LLM_API_BASE/models" > "$R/${name}_models.json"
  python -c 'import json,sys; data=json.load(sys.stdin); expected=sys.argv[1]; sys.exit(0 if any(model["id"] == expected for model in data["data"]) else "Unexpected LLM alias")' \
    "${LLM_MODEL##*/}" < "$R/${name}_models.json"
}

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
  if [ -n "${LLM_GPU_UUIDS:-}" ] && ! cmp -s "$devices" <(tr ',' '\n' <<< "$LLM_GPU_UUIDS" | sort); then
    echo 'The running 70B server does not use the approved four GPU UUIDs.' >&2
    return 1
  fi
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
    # Narrow only the server child when the launcher receives four approved GPU UUIDs.
    for variable in ${!LLAMA_ARG_*}; do unset "$variable"; done
    if [ -n "${LLM_GPU_UUIDS:-}" ]; then export CUDA_VISIBLE_DEVICES="$LLM_GPU_UUIDS"; fi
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
      verify_server_gpus "$name" || return 1
      bind_embedding_server "$server_pid" "${name}_server_bound" "$R/${name}_gpu_uuids.txt"
      return $?
    fi
    sleep 2
  done
  printf 'Server did not become ready. See %s\n' "$R/${name}_server.log" >&2
  return 1
}

run_job() {
  local output="$1"
  shift
  launching=true
  setsid "$@" > "$output" 2>&1 &
  job_pid=$!
  launching=false
  if [ -n "$pending_exit" ]; then cancel "$pending_exit"; fi
  # Leave the group tracked on failure so the launcher's EXIT trap can stop its children.
  wait "$job_pid" || return "$?"
  job_pid=''
}
