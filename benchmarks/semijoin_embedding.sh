# Shared device setup for live semantic semi-join scoring.

check_embedding_context() {
  if [[ "$(hostname)" != "$EMBED_HOST" || "${CUDA_VISIBLE_DEVICES-<unset>}" != "$EMBED_ORIGINAL_VISIBILITY" ]]; then
    echo 'The embedding host or original CUDA visibility changed.' >&2
    return 1
  fi
  embedding_allocation check
}

embedding_allocation() {
  python - "$R" "$1" <<'PY'
import json
import os
import re
import sys
from pathlib import Path

keys = ("EMBED_DEVICE", "EMBED_GPU_UUID", "EMBED_HOST", "EMBED_ORIGINAL_VISIBILITY")
choice = {key: os.environ[key] for key in keys}
choice["LLM_GPU_UUIDS"] = os.environ.get("LLM_GPU_UUIDS", "")
mode = sys.argv[2]
uuid = choice["EMBED_GPU_UUID"]
gpu_uuid = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
if not gpu_uuid.fullmatch(uuid):
    raise SystemExit("Set EMBED_GPU_UUID to the complete GPU UUID shown by nvidia-smi.")

import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in the original job allocation.")
visible = []
for index in range(torch.cuda.device_count()):
    value = getattr(torch.cuda.get_device_properties(index), "uuid", None)
    if value is None:
        raise SystemExit("PyTorch cannot identify the physical GPU UUID in this allocation.")
    value = str(value)
    visible.append(value if value.startswith("GPU-") else f"GPU-{value}")
if mode != "check":
    print(f"CUDA allocation: {visible}. Embedding GPU: {uuid}")
if uuid not in visible:
    raise SystemExit("The embedding GPU is outside the original CUDA allocation.")
mask = choice["LLM_GPU_UUIDS"]
if mask:
    llm_uuids = mask.split(",")
    if len(llm_uuids) != 4 or len(set(llm_uuids)) != 4 or any(
        not gpu_uuid.fullmatch(device) or device not in visible for device in llm_uuids
    ):
        raise SystemExit("LLM_GPU_UUIDS must list four distinct full GPU UUIDs from the original allocation.")
elif mode == "managed" and len(visible) != 4:
    raise SystemExit("Use the approved four-GPU LLM allocation. If the job sees more GPUs, set LLM_GPU_UUIDS.")
choice["visible_gpu_uuids"] = visible
path = Path(sys.argv[1]) / "embedding-choice.json"
if mode == "check":
    if json.loads(path.read_text(encoding="utf-8")) != choice:
        raise SystemExit(f"The physical CUDA allocation or saved GPU choice changed. Visible GPUs: {visible}.")
    raise SystemExit(0)
print(f"LLM CUDA override: {mask or '<none>'}")
with path.open("x", encoding="utf-8") as stream:
    json.dump(choice, stream, indent=2)
PY
}

prepare_embedding_gpu() {
  local log="$R/embedding_allocation.log"
  if [[ -e "$R/embedding-choice.json" || -L "$R/embedding-choice.json" ]]; then
    printf 'Embedding GPU choice already exists in %s\n' "$R" >&2
    return 1
  fi
  export EMBED_DEVICE=cuda:0 EMBED_GPU_UUID="${EMBED_GPU_UUID:-}" EMBED_HOST EMBED_ORIGINAL_VISIBILITY
  export LLM_GPU_UUIDS="${LLM_GPU_UUIDS:-}"
  EMBED_HOST="$(hostname)"
  EMBED_ORIGINAL_VISIBILITY="${CUDA_VISIBLE_DEVICES-<unset>}"
  if ! (set -o noclobber; embedding_allocation "${1:-existing}" > "$log" 2>&1); then
    printf 'Embedding GPU setup failed. See %s/embedding_allocation.log\n' "$R" >&2
    return 1
  fi
}

probe_embedding_gpu() {
  local model="$1" panel="${2:-${REACTION_SET:-liver}}" module_dir log
  module_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/biodex" && pwd -P)" || return 1
  log="$R/embedding_probe_gpu_${model}.log"
  if ! (
    set -o noclobber
    exec > "$log" 2>&1 || exit 1
    check_embedding_context || exit 1
    env CUDA_VISIBLE_DEVICES="$EMBED_GPU_UUID" python - "$module_dir" "$model" "$panel" "$EMBED_GPU_UUID" <<'PY'
import sys
from pathlib import Path

import torch

name, panel, expected_uuid = sys.argv[2:]
if torch.cuda.device_count() != 1:
    raise SystemExit("The embedding process must see exactly one allocated GPU.")
properties = torch.cuda.get_device_properties(0)
actual_uuid = str(getattr(properties, "uuid", None)).removeprefix("GPU-")
if actual_uuid != expected_uuid.removeprefix("GPU-"):
    raise SystemExit(f"The embedding CUDA mask selected {actual_uuid}, expected {expected_uuid}.")
print(properties, flush=True)

import numpy as np

sys.path.insert(0, sys.argv[1])
from semijoin_pruning import MODELS, abstract_chunks, load_embedding_model

if panel == "stackoverflow":
    sys.path.insert(0, str(Path(sys.argv[1]).parent))
    from stackoverflow.prepare import TAGS
    labels = TAGS
    sample = "The program returns an unexpected value when I call this function. "
else:
    from semijoin_baseline import HAEMATOLOGIC_REACTIONS, LIVER_REACTIONS
    labels = HAEMATOLOGIC_REACTIONS if panel == "haematologic" else LIVER_REACTIONS
    sample = "The patient developed an adverse reaction after treatment. "

def validate(vectors, count):
    if (
        vectors.ndim != 2
        or vectors.shape[0] != count
        or not np.isfinite(vectors).all()
        or not (np.linalg.norm(vectors, axis=1) > 0).all()
    ):
        raise SystemExit("The embedding GPU probe returned invalid vectors.")

rm = load_embedding_model(MODELS[name], "cuda:0")
chunk = abstract_chunks(sample * 80, {name: rm.transformer.tokenizer})[0]
query_prefix = "query: " if name == "e5" else ""
passage_prefix = "passage: " if name == "e5" else ""
validate(rm([query_prefix + label for label in labels]), len(labels))
validate(rm([passage_prefix + chunk.strip()] * rm.max_batch_size), rm.max_batch_size)
print(f"model={name} device={rm.transformer.device} batch={rm.max_batch_size} "
      f"peak_reserved_bytes={torch.cuda.max_memory_reserved()}")
PY
  ); then
    printf 'Embedding GPU probe failed. See %s\n' "$log" >&2
    return 1
  fi
}

run_embedding_probe() {
  run_job "$R/embedding_probe_gpu_${1}_launcher.log" \
    bash -euo pipefail -c 'source "$1"; shift; probe_embedding_gpu "$@"' -- "${BASH_SOURCE[0]}" "$@"
}

embedding_server_gpus() {
  local stage="$1" log="$R/${1}_llm_gpu_processes.csv" started listeners
  if ! started="$(ps -p "$EMBED_LLM_PID" -o lstart=)" ||
     ! listeners="$(ss -H -4 -ltnp "sport = :$EMBED_LLM_PORT")" ||
     [ "$started" != "$EMBED_LLM_STARTED" ] ||
     ! awk -v owner="pid=$EMBED_LLM_PID," '
       $4 ~ /^(127\.0\.0\.1|0\.0\.0\.0|\*):/ {found=1; if (!index($0, owner)) wrong=1}
       END {exit !found || wrong}
     ' <<< "$listeners"; then
    printf 'The bound local 70B server is unavailable at %s (PID %s).\n' "$stage" "$EMBED_LLM_PID" >&2
    return 1
  fi
  (set -o noclobber; nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory \
    --format=csv,noheader,nounits > "$log" 2>&1) || return 1
  awk -F ', *' -v pid="$EMBED_LLM_PID" '$1 == pid && $3 + 0 > 0 {print $2}' "$log" | sort -u | paste -sd, -
}

bind_embedding_server() {
  local pid="$1" devices
  if [[ ! "$pid" =~ ^[1-9][0-9]*$ ||
        ! "$LLM_API_BASE" =~ ^https?://127\.0\.0\.1:([0-9]+)/v1/?$ ]]; then
    echo 'Identify the local 70B server PID and loopback API endpoint before scoring.' >&2
    return 1
  fi
  export EMBED_LLM_PID="$pid" EMBED_LLM_PORT="${BASH_REMATCH[1]}" EMBED_LLM_STARTED EMBED_LLM_GPUS
  EMBED_LLM_STARTED="$(ps -p "$pid" -o lstart=)" || return 1
  devices="$(embedding_server_gpus "$2")" || return 1
  EMBED_LLM_GPUS="$(paste -sd, -- "$3")" || return 1
  if [ -z "$devices" ] || [ "$devices" != "$EMBED_LLM_GPUS" ]; then
    printf 'The bound 70B server GPU allocation differs from the verified GPU list (PID %s).\n' "$pid" >&2
    return 1
  fi
}

check_embedding_server() {
  local devices
  devices="$(embedding_server_gpus "$1")" || return 1
  if [ "$devices" != "$EMBED_LLM_GPUS" ]; then
    printf 'The 70B server GPU allocation changed at %s.\n' "$1" >&2
    return 1
  fi
}
