# Shared device setup for live semantic semi-join scoring.

check_embedding_context() {
  if [[ "$(hostname)" != "$EMBED_HOST" || "${CUDA_VISIBLE_DEVICES-<unset>}" != "$EMBED_ORIGINAL_VISIBILITY" ]]; then
    echo 'The embedding host or original CUDA visibility changed.' >&2
    return 1
  fi
}

prepare_embedding_gpu() {
  : "${EMBED_GPU_UUID:?Set EMBED_GPU_UUID to a full GPU UUID assigned to this job.}"
  export EMBED_DEVICE=cuda:0 EMBED_GPU_UUID EMBED_HOST EMBED_ORIGINAL_VISIBILITY
  EMBED_HOST="$(hostname)"
  EMBED_ORIGINAL_VISIBILITY="${CUDA_VISIBLE_DEVICES-<unset>}"
  if ! python - "$R" > "$R/embedding_allocation.log" 2>&1 <<'PY'
import json
import os
import re
import sys
from pathlib import Path

import torch

keys = ("EMBED_DEVICE", "EMBED_GPU_UUID", "EMBED_HOST", "EMBED_ORIGINAL_VISIBILITY")
choice = {key: os.environ[key] for key in keys}
uuid = choice["EMBED_GPU_UUID"]
if re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", uuid, re.IGNORECASE) is None:
    raise SystemExit("Set EMBED_GPU_UUID to the complete GPU UUID shown by nvidia-smi.")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in the original job allocation.")
visible = []
for index in range(torch.cuda.device_count()):
    value = getattr(torch.cuda.get_device_properties(index), "uuid", None)
    if value is None:
        raise SystemExit("PyTorch cannot identify the physical GPU UUID in this allocation.")
    value = str(value)
    visible.append(value if value.startswith("GPU-") else f"GPU-{value}")
print(f"CUDA allocation: {visible}. Embedding GPU: {uuid}")
if uuid not in visible:
    raise SystemExit("The embedding GPU is outside the original CUDA allocation.")
with (Path(sys.argv[1]) / "embedding-choice.json").open("x", encoding="utf-8") as stream:
    json.dump(choice, stream, indent=2)
PY
  then
    printf 'Embedding GPU setup failed. See %s/embedding_allocation.log\n' "$R" >&2
    return 1
  fi
}

probe_embedding_gpu() {
  local model="$1" module_dir log
  check_embedding_context || return 1
  module_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/biodex" && pwd -P)" || return 1
  log="$R/embedding_probe_gpu_${model}.log"
  if ! env CUDA_VISIBLE_DEVICES="$EMBED_GPU_UUID" python - "$module_dir" "$model" > "$log" 2>&1 <<'PY'
import sys

import numpy as np
import torch

sys.path.insert(0, sys.argv[1])
from semijoin_pruning import MODELS, abstract_chunks, load_embedding_model

name = sys.argv[2]
if torch.cuda.device_count() != 1:
    raise SystemExit("The embedding process must see exactly one allocated GPU.")
print(torch.cuda.get_device_properties(0), flush=True)
rm = load_embedding_model(MODELS[name], "cuda:0")
chunk = abstract_chunks("The patient developed an adverse reaction after treatment. " * 80,
                        {name: rm.transformer.tokenizer})[0]
labels = ["query: candidate label" if name == "e5" else "candidate label"] * 10
rm(labels)
prefix = "passage: " if name == "e5" else ""
vectors = rm([prefix + chunk.strip()] * rm.max_batch_size)
if (
    vectors.shape[0] != rm.max_batch_size
    or not np.isfinite(vectors).all()
    or not (np.linalg.norm(vectors, axis=1) > 0).all()
):
    raise SystemExit("The embedding GPU probe returned invalid vectors.")
print(f"model={name} device={rm.transformer.device} batch={rm.max_batch_size} "
      f"peak_reserved_bytes={torch.cuda.max_memory_reserved()}")
PY
  then
    printf 'Embedding GPU probe failed. See %s\n' "$log" >&2
    return 1
  fi
}
