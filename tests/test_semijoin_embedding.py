import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

HELPER = Path(__file__).resolve().parents[1] / "benchmarks" / "semijoin_embedding.sh"
UUIDS = [f"GPU-00000000-0000-0000-0000-0000000000{i:02d}" for i in range(1, 7)]
pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("bash"), reason="Requires Bash on POSIX.")


@pytest.fixture
def gpu_shell(tmp_path):
    (tmp_path / "python").symlink_to(sys.executable)
    (tmp_path / "torch.py").write_text(
        """import os
import signal
import time
from pathlib import Path
from types import SimpleNamespace

if os.environ.get("FIXTURE_BLOCK_PROBE") and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-"):
    root = Path(os.environ["R"])

    def stop(*args):
        (root / "probe-stopped").touch()
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, stop)
    (root / "probe-started").touch()
    time.sleep(60)

def visible():
    mask = os.environ["CUDA_VISIBLE_DEVICES"]
    if mask.startswith("GPU-"):
        return [os.environ.get("FIXTURE_WRONG_UUID", mask)]
    return os.environ["FIXTURE_ALLOCATION"].split(",")

cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: len(visible()),
                       get_device_properties=lambda i: SimpleNamespace(uuid=visible()[i].removeprefix("GPU-")))
""",
        encoding="utf-8",
    )
    (tmp_path / "biodex").mkdir()
    helper = tmp_path / HELPER.name
    shutil.copyfile(HELPER, helper)
    shutil.copyfile(HELPER.with_name("semijoin_server.sh"), tmp_path / "semijoin_server.sh")
    for name, stub in {
        "ss": """#!/usr/bin/env bash
set -eu
test "$*" = "-H -4 -ltnp sport = :8080"
printf 'LISTEN 0 4096 %s:8080 0.0.0.0:* users:(("llama-server",pid=%s,fd=3))\n' \
  "${FIXTURE_LISTENER_ADDR:-127.0.0.1}" "$FIXTURE_LISTENER_PID"
if [ -n "${FIXTURE_LOOPBACK_PID:-}" ]; then
  printf 'LISTEN 0 4096 127.0.0.1:8080 0.0.0.0:* users:(("other",pid=%s,fd=3))\n' "$FIXTURE_LOOPBACK_PID"
fi
""",
        "nvidia-smi": """#!/usr/bin/env bash
set -eu
test "$*" = "--query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader,nounits"
printf '%s, %s, 4096\n' "$FIXTURE_GPU_PID" "$FIXTURE_SERVER_GPU"
""",
    }.items():
        command = tmp_path / name
        command.write_text(stub, encoding="utf-8")
        command.chmod(0o755)

    def run(study, commands, *, background=False, **overrides):
        study.mkdir(exist_ok=True)
        env = dict(
            os.environ, R=str(study), EMBED_GPU_UUID=UUIDS[4], LLM_GPU_UUIDS="", CUDA_VISIBLE_DEVICES="0,1,2,3,4",
            FIXTURE_ALLOCATION=",".join(UUIDS[:5]), LLM_API_BASE="http://127.0.0.1:8080/v1", FIXTURE_SERVER_GPU=UUIDS[0],
            PYTHONPATH=os.pathsep.join(filter(None, (str(tmp_path), os.environ.get("PYTHONPATH")))),
            PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        )
        command = ["bash", "-euc", 'source "$1"; ' + commands, "--", helper]
        if background:
            return subprocess.Popen(command, env=env | overrides, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True)
        return subprocess.run(command, env=env | overrides, capture_output=True, text=True, timeout=20)

    return run


def test_managed_gpu_mask_preserves_scheduler_allocation(gpu_shell, tmp_path):
    study = tmp_path / "valid"
    mask = ",".join(UUIDS[:4])
    result = gpu_shell(
        study, 'prepare_embedding_gpu managed; check_embedding_context; test "$CUDA_VISIBLE_DEVICES" = 0,1,2,3,4',
        LLM_GPU_UUIDS=mask,
    )
    assert result.returncode == 0, result.stderr
    choice = json.loads((study / "embedding-choice.json").read_text(encoding="utf-8"))
    assert choice["visible_gpu_uuids"] == UUIDS[:5] and choice["LLM_GPU_UUIDS"] == mask
    assert choice["EMBED_GPU_UUID"] == UUIDS[4]
    invalid_masks = ("", ",".join([UUIDS[0]] * 4), ",".join([*UUIDS[:3], UUIDS[5]]))
    for index, invalid in enumerate(invalid_masks):
        study = tmp_path / f"invalid-{index}"
        assert gpu_shell(study, "prepare_embedding_gpu managed", LLM_GPU_UUIDS=invalid).returncode != 0
        assert not (study / "embedding-choice.json").exists()


def test_physical_reallocation_with_same_cuda_environment_is_rejected(gpu_shell, tmp_path):
    study = tmp_path / "reassigned"
    result = gpu_shell(
        study,
        f"prepare_embedding_gpu; export FIXTURE_ALLOCATION={','.join(UUIDS[1:])}; check_embedding_context",
    )
    assert result.returncode != 0
    assert "physical CUDA allocation" in result.stderr


def test_allocation_and_probe_failure_logs_are_preserved(gpu_shell, tmp_path):
    study = tmp_path / "missing-uuid"
    assert gpu_shell(study, "prepare_embedding_gpu", EMBED_GPU_UUID="").returncode != 0
    log = study / "embedding_allocation.log"
    first = log.read_bytes()
    assert b"Set EMBED_GPU_UUID" in first
    assert gpu_shell(study, "prepare_embedding_gpu").returncode != 0
    assert log.read_bytes() == first
    assert not (study / "embedding-choice.json").exists()

    study = tmp_path / "wrong-probe"
    result = gpu_shell(
        study,
        "prepare_embedding_gpu; ! probe_embedding_gpu e5; ! probe_embedding_gpu e5",
        FIXTURE_WRONG_UUID=UUIDS[0],
    )
    assert result.returncode == 0, result.stderr
    assert "cannot overwrite" in result.stderr
    assert "The embedding CUDA mask selected" in (study / "embedding_probe_gpu_e5.log").read_text(encoding="utf-8")


@pytest.mark.parametrize(("mutation", "reason"), [
    ("", None),
    ("export FIXTURE_LISTENER_PID=1;", "bound local 70B server is unavailable"),
    ("export FIXTURE_LISTENER_ADDR=10.0.0.2 FIXTURE_LOOPBACK_PID=1;", "bound local 70B server is unavailable"),
    (f"export FIXTURE_SERVER_GPU={UUIDS[1]};", "server GPU allocation changed"),
    ('kill "$pid"; wait "$pid" || :;', "bound local 70B server is unavailable"),
])
def test_bound_server_stays_on_same_process_port_and_gpu(gpu_shell, tmp_path, mutation, reason):
    result = gpu_shell(
        tmp_path / "resident",
        """
sleep 30 &
pid=$!
trap 'kill "$pid" 2>/dev/null || :; wait "$pid" 2>/dev/null || :' EXIT
export FIXTURE_LISTENER_PID="$pid" FIXTURE_GPU_PID="$pid"
printf '%s\n' "$FIXTURE_SERVER_GPU" > "$R/verified.txt"
bind_embedding_server "$pid" before "$R/verified.txt"
""" + mutation + " check_embedding_server after",
    )
    if reason is None:
        assert result.returncode == 0, result.stderr
        before = tmp_path / "resident" / "before_llm_gpu_processes.csv"
        after = tmp_path / "resident" / "after_llm_gpu_processes.csv"
        assert before.read_bytes() == after.read_bytes()
    else:
        assert result.returncode != 0
        assert reason in result.stderr


@pytest.mark.parametrize(("commands", "endpoint", "reason"), [
    ('bind_embedding_server "$$" remote "$R/verified.txt"', "http://10.0.0.1:8080/v1", "loopback API endpoint"),
    ('export FIXTURE_LISTENER_PID="$$" FIXTURE_GPU_PID=1; '
     'printf "%s\n" "$FIXTURE_SERVER_GPU" > "$R/verified.txt"; bind_embedding_server "$$" cpu "$R/verified.txt"',
     "http://127.0.0.1:8080/v1", "differs from the verified GPU list"),
])
def test_binding_rejects_remote_endpoint_or_unrelated_gpu_pid(gpu_shell, tmp_path, commands, endpoint, reason):
    result = gpu_shell(tmp_path / "unbound", commands, LLM_API_BASE=endpoint)
    assert result.returncode != 0
    assert reason in result.stderr


def test_binding_checks_the_approved_server_gpu_list(gpu_shell, tmp_path):
    result = gpu_shell(tmp_path / "lost-gpu", """
export FIXTURE_LISTENER_PID="$$" FIXTURE_GPU_PID="$$"
printf '%s\n' ${LLM_GPU_UUIDS//,/ } > "$R/verified.txt"
bind_embedding_server "$$" before "$R/verified.txt"
""", LLM_GPU_UUIDS=",".join(UUIDS[:4]))
    assert result.returncode != 0
    assert "differs from the verified GPU list" in result.stderr


@pytest.mark.skipif(not shutil.which("setsid"), reason="Requires setsid.")
def test_cancelling_probe_terminates_the_probe_and_server(gpu_shell, tmp_path):
    study = tmp_path / "cancelled"
    command = """
source "$(dirname "$1")/semijoin_server.sh"
sleep 60 > "$R/server.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" > "$R/server.pid"
prepare_embedding_gpu
run_embedding_probe e5
"""
    with gpu_shell(study, command, background=True, FIXTURE_BLOCK_PROBE="1") as launcher:
        try:
            deadline = time.monotonic() + 10
            while not (study / "probe-started").is_file() and launcher.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert (study / "probe-started").is_file()
            launcher.terminate()
            _, stderr = launcher.communicate(timeout=35)
            assert launcher.returncode == 143, stderr
            assert (study / "probe-stopped").is_file()
            with pytest.raises(ProcessLookupError):
                os.kill(int((study / "server.pid").read_text(encoding="utf-8")), 0)
        finally:
            if launcher.poll() is None:
                launcher.kill()


@pytest.mark.skipif(not shutil.which("setsid"), reason="Requires setsid.")
def test_failed_job_leader_does_not_leave_the_worker_running(gpu_shell, tmp_path):
    study = tmp_path / "failed-job"
    worker = """
import os
import signal
import time
from pathlib import Path

root = Path(os.environ["R"])

def stop(*args):
    (root / "worker-stopped").touch()
    raise SystemExit(143)

signal.signal(signal.SIGTERM, stop)
(root / "worker-ready").touch()
time.sleep(5)
"""
    result = gpu_shell(study, """
source "$(dirname "$1")/semijoin_server.sh"
run_job "$R/job.log" bash -c '
  python -c "$WORKER" &
  while [ ! -f "$R/worker-ready" ]; do sleep .01; done
  exit 42
'
""", WORKER=worker)
    assert result.returncode == 42, result.stderr
    assert (study / "worker-stopped").is_file()


def test_probe_rejects_nonfinite_panel_label_vectors(gpu_shell, tmp_path):
    (tmp_path / "biodex" / "semijoin_baseline.py").write_text(
        'LIVER_REACTIONS = ["label"]\nHAEMATOLOGIC_REACTIONS = ["label"]\n', encoding="utf-8",
    )
    (tmp_path / "biodex" / "semijoin_pruning.py").write_text(
        """from types import SimpleNamespace

import numpy as np

MODELS = {"e5": "fixture"}

def abstract_chunks(*args):
    return ["document chunk"]

class Encoder:
    transformer = SimpleNamespace(tokenizer=None, device="cuda:0")
    max_batch_size = 64

    def __call__(self, texts):
        value = np.nan if texts[0].startswith("query:") else 1.
        return np.full((len(texts), 2), value)

def load_embedding_model(*args):
    return Encoder()
""",
        encoding="utf-8",
    )
    study = tmp_path / "invalid-label-vectors"
    result = gpu_shell(study, "prepare_embedding_gpu; probe_embedding_gpu e5")
    assert result.returncode != 0
    probe_log = (study / "embedding_probe_gpu_e5.log").read_text(encoding="utf-8")
    assert "The embedding GPU probe returned invalid vectors" in probe_log
