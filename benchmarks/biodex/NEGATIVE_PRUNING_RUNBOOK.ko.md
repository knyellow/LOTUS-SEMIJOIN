# BioDEX 실험 3·4·5 서버 실행 절차

Linux Bash에서 아래 순서로 실행합니다. **같은 노드의 70B GPU 서비스를 유지하며 3번, 4번, 5번을 각각 한 번 실측합니다.** E5·BioLORD 임베딩은 3번 전에 시험을 통과한 GPU 한 장에서 실행합니다. 네 번의 score 계산에 같은 물리 GPU UUID를 사용합니다. 각 실험은 자체 test 점수를 만들며 5번은 validation·임계값 준비와 test 처리를 따로 잽니다. 두 replay는 실측을 마친 뒤 계산합니다.

과거 1·2번은 재실행 없이 기록을 별도로 인용합니다. 2026-12-05 실험의 원본을 확보했다면 품질을 다시 집계할 수 있습니다. 주 시간 비교는 같은 현재 환경에서 실행한 3~5번을 사용합니다. [과거 결과와 출처](HISTORICAL_70B_RESULTS.ko.md) · [실험 설계와 지표](NEGATIVE_PRUNING_GUIDE.ko.md)

[서버 준비](#서버-준비) → [3번 E5](#실험-3-e5-정렬) → [4번 BioLORD](#실험-4-biolord-정렬) → [5번 pruning](#실험-5-pruning) → [품질 집계](#품질-집계) → [시간·순위 확인](#시간과-순위-확인) → [중단 시 재개](#중단-시-재개) · [백업](#결과-백업)

서버 AI에게 작업을 맡길 때는 [실행 요청 문서](SERVER_AI_EXPERIMENT_PROMPT.ko.md)를 먼저 전달합니다. 이 문서는 실제 명령을 제공하며, 실행 요청 문서는 수행 범위와 결과 보고 기준을 정합니다. 두 문서와 실행 코드는 같은 커밋을 사용합니다.

## 서버 준비

먼저 팀에서 사용할 수 있는 70B GPU 서비스와 실행 환경을 확인합니다. 과거 CloudLab 노드의 현재 접속 가능 여부는 미확인입니다. 서비스가 중지돼 있으면 해당 배포의 원래 기동 절차를 사용합니다.

| 항목 | 실행 조건 |
|---|---|
| GPU·모델 | 과거 기준은 V100 16GB 4장, `bartowski/Meta-Llama-3.1-70B-Instruct-GGUF`의 `Q4_K_M`입니다. 현재 서비스의 가중치·GPU·시작 설정을 대조해 차이를 기록합니다. |
| LLM 판정 | `PROMPT=paper`, 온도 0, 출력 최대 256토큰, `LLM_BATCH=8`, `EARLY_WORKERS=8`입니다. 시작 로그에서 슬롯당 context가 본문과 프롬프트·출력을 수용하는지 확인합니다. |
| 데이터 | BioDEX test 앞 250편, 본문 앞 8,000자, 간 라벨 10개를 사용합니다. Validation 전체는 5번의 임계값 보정에 사용합니다. |
| 점수 계산 | 배정된 GPU의 전체 UUID를 `EMBED_GPU_UUID`에 지정합니다. E5 test 1회, BioLORD test 2회·validation 1회 모두 선택한 GPU 한 장에서 `cuda:0`으로 계산합니다. |

**정책은 실행 전에 고정합니다.** Validation 양성 100% 보존(`conservative`)을 주 조건, 최소 95% 보존(`retain_95`)을 보조 조건으로 사용하고 실제 5번은 conservative 한 번만 실행합니다. 수치 threshold는 5번에서 validation만으로 계산하며, 4번 test 결과로 규칙을 바꾸지 않습니다.

팀원이 알려준 V100 8장은 서버에 설치된 수량이며, 과거 기록의 70B 사용 GPU 4장과 구분합니다. 실제 배정·사용 장수와 장당 VRAM을 확인합니다. RAM 48/96GB라는 설명만으로 GPU 여유를 판단하지 않습니다. 임베딩을 위해 70B를 다른 GPU에 재배치하지 않습니다.

### Python 환경 활성화

서버에서 팀의 LOTUS Conda/venv를 활성화한 뒤 저장소 루트에서 시작합니다. 이후 모든 명령은 같은 Bash 세션에서 순서대로 실행합니다.

먼저 `git status --short`에서 실험 코드·문서의 미커밋 변경과 영향을 줄 수 있는 미추적 파일을 확인합니다. 실험에 사용할 커밋의 깨끗한 체크아웃에서 아래 명령을 실행합니다. 기존 작업이 있으면 별도 작업 폴더를 사용합니다.

세 벤치마크에 사용할 실험 커밋 SHA를 미리 고정합니다. 아래에서 `git rev-parse HEAD`로 그 SHA를 확인합니다.

```bash
set -euo pipefail
unset PYTHONOPTIMIZE
git diff --quiet HEAD --
git rev-parse HEAD
python -m pip install --no-deps -e .
python - <<'PY'
import sys, torch, lotus, datasets
if not __debug__:
    raise SystemExit('Python 최적화 모드를 해제해야 입력·장치 검사가 실행됩니다.')
print('python:', sys.version, 'lotus:', lotus.__file__)
print('torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
assert (3, 10) <= sys.version_info[:2] < (3, 13)
PY
cd benchmarks/biodex
```

<details>
<summary>새 Python 환경이 필요한 경우</summary>

저장소 루트에서 Python 3.10~3.12 환경에 `python -m pip install uv`, `uv export --locked --no-emit-project --no-hashes --all-extras -o /tmp/lotus-constraints.txt`, `uv pip install --python "$(command -v python)" -e . datasets --constraint /tmp/lotus-constraints.txt`를 차례로 실행합니다.

</details>

### 모델 ID와 출력 위치 기록

70B 서버와 벤치마크를 같은 GPU 노드에서 실행합니다. 기존 **Llama 3.1 70B Instruct Q4_K_M**, V100 16GB 4장, llama.cpp b13004(`a105b192`), GPU offload 99, context 65,536, 슬롯 8개, Flash Attention, K·V 캐시 q8_0이 유지되는지 배포 설정과 시작 로그에서 확인해 기록합니다. 이를 확인할 수 없으면 실측을 멈추고 사용자에게 확인합니다.

**`LLM_MODEL`에 `hosted_vllm/<실제 모델 ID>`를 지정해 export합니다.** 해당 API 포트를 직접 여는 로컬 70B 서버 PID는 `LLM_SERVER_PID`로 지정합니다. `LLM_API_BASE`의 기본값은 `http://127.0.0.1:8080/v1`입니다. 다른 포트를 사용해도 주소에는 숫자 `127.0.0.1`과 포트, `/v1`을 지정합니다. 인증이 필요하면 기존 `HOSTED_VLLM_API_KEY` 환경값을 사용합니다. 인증 정보는 endpoint나 보존 파일에 넣지 않습니다.

각 live run에 적용할 서버 캐시 절차를 먼저 정합니다. 팀의 표준 초기화 절차를 쓴다면 `SERVER_CACHE_POLICY`에 그 내용을 기록합니다. 실행 중인 서비스를 그대로 쓰면 아래 기본값이 초기 KV 캐시 상태를 통제하지 않았음을 기록합니다. 아래 블록은 **이번 비교에 사용할 새 폴더 `R`을 한 번만** 만듭니다.

`SERVER_CACHE_POLICY`는 기록용 값이며 실행기가 캐시를 초기화하지는 않습니다. 별도 초기화 절차를 적용했다면 실제 수행 여부와 시점을 기록하고, 기존 서비스를 유지했다면 초기 상태 미통제를 결과 해석에 반영합니다.

<details>
<summary>서버 파일과 설정을 추가로 기록할 때</summary>

클라이언트에서 읽을 수 있는 실제 GGUF와 llama-server 경로가 있으면 블록 실행 전에 `MODEL_GGUF`, `LLAMA_SERVER`로 지정합니다. 두 파일이 있으면 SHA를 저장합니다. 확인한 가중치 revision·양자화·서버 버전·시작 명령도 남기려면 아래 `server-config.txt` 생성 블록에 추가합니다. `LLM_SERVER_ID`는 이렇게 기록한 내용의 식별자이며, alias나 식별자만으로 과거와 같은 가중치인지는 확인할 수 없습니다.

</details>

```bash
export N_ARTICLES=250
export REACTION_SET=liver
export PROMPT=paper
: "${LLM_MODEL:?배포에서 확인한 70B 모델을 hosted_vllm/모델ID 형식으로 지정하세요}"
export LLM_MODEL
export LLM_API_BASE="${LLM_API_BASE:-http://127.0.0.1:8080/v1}"
export NO_PROXY="127.0.0.1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
case "$LLM_MODEL" in
  hosted_vllm/llama3.1-8b) printf '70B 서비스의 모델 ID를 지정하세요.\n' >&2; exit 1 ;;
  hosted_vllm/?*) ;;
  *) printf '로컬 경로는 hosted_vllm/<기존 서버 모델 ID>를 사용하세요. 가중치는 변경하지 않습니다.\n' >&2; exit 1 ;;
esac
export LLM_BATCH=8
export EARLY_WORKERS=8
export SERVER_CACHE_POLICY="${SERVER_CACHE_POLICY:-existing_server_initial_kv_uncontrolled}"
export BENCHMARK_DIR="$(pwd)"
export R="$(pwd)/pruning_results/${REACTION_SET}_${PROMPT}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$(dirname "$R")"
mkdir "$R"
printf 'Study directory: %s\n' "$R"
source ../semijoin_embedding.sh
bind_embedding_server "${LLM_SERVER_PID:?실제 로컬 70B 서버 PID를 지정하세요}" liver_server_bound
IFS=, read -r -a liver_llm_gpus <<< "$EMBED_LLM_GPUS"
if [ "${#liver_llm_gpus[@]}" -ne 4 ]; then
  printf '기존 70B의 GPU 4장 사용이 확인되지 않았습니다.\n' >&2
  exit 1
fi
curl_auth=()
if [ -n "${HOSTED_VLLM_API_KEY:-}" ]; then
  curl_auth=(-H "Authorization: Bearer $HOSTED_VLLM_API_KEY")
fi
curl "${curl_auth[@]}" --fail --silent --show-error --max-time 30 \
  "${LLM_API_BASE%/}/models" > "$R/existing_server_models.json"
if [ -f "${MODEL_GGUF:-}" ] && [ -r "${MODEL_GGUF:-}" ] && \
   [ -f "${LLAMA_SERVER:-}" ] && [ -r "${LLAMA_SERVER:-}" ]; then
  sha256sum "$MODEL_GGUF" "$LLAMA_SERVER" > "$R/server-files.sha256"
fi
{
  printf 'source=current_70b_gpu_service\n'
  printf 'model_alias=%s\nendpoint=%s\ncache_policy=%s\n' \
    "$LLM_MODEL" "$LLM_API_BASE" "$SERVER_CACHE_POLICY"
  printf 'pid=%s\nprocess_start=%s\ngpu_uuids=%s\n' "$EMBED_LLM_PID" "$EMBED_LLM_STARTED" "$EMBED_LLM_GPUS"
  if [ -f "$R/server-files.sha256" ]; then
    cat "$R/server-files.sha256"
  else
    printf 'weights/build/launch_details=not_recorded; keep_existing_server_settings\n'
  fi
} > "$R/server-config.txt"
export LLM_SERVER_ID="$(sha256sum "$R/server-config.txt" | cut -d' ' -f1)"
printf 'set -euo pipefail\nunset PYTHONOPTIMIZE\n' > "$R/settings.sh"
for name in R REACTION_SET PROMPT LLM_MODEL LLM_API_BASE LLM_BATCH EARLY_WORKERS \
            N_ARTICLES SERVER_CACHE_POLICY LLM_SERVER_ID BENCHMARK_DIR NO_PROXY no_proxy \
            EMBED_LLM_PID EMBED_LLM_PORT EMBED_LLM_STARTED EMBED_LLM_GPUS; do
  printf 'export %s=%q\n' "$name" "${!name}"
done >> "$R/settings.sh"
git rev-parse HEAD > "$R/code_commit.txt"
python -m pip freeze > "$R/python_packages.txt"
fresh() {
  for path in "$@"; do
    if [ -e "$path" ] || [ -L "$path" ]; then
      printf 'Existing output: %s. Reuse it or choose a new study directory.\n' "$path" >&2
      return 1
    fi
  done
}
```

출력된 `Study directory`를 보관합니다. 결합 함수는 API 포트를 실제로 사용하는 로컬 프로세스와 시작 시각, 그 PID가 메모리를 사용 중인 GPU 목록을 기록합니다. `liver_server_bound_llm_gpu_processes.csv`에서 GPU 배정을 확인하고 아래 장비 정보도 남깁니다.

```bash
nvidia-smi > "$R/llm_gpu_processes.txt"
nvidia-smi -L > "$R/gpu.txt"
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader,nounits \
  > "$R/llm_gpu_compute_apps.csv"
```

### 연결 점검 함수 등록

아래 블록을 한 번 실행합니다. 이후 각 `preflight`가 실제 모델 ID와 LOTUS를 통한 짧은 요청의 응답을 확인합니다. 이 요청은 실험 호출 수와 시간에서 제외합니다. 세 실험에 같은 캐시 절차와 사전 점검을 적용합니다.

짧은 응답 시험은 출력 길이 인자를 포함한 요청의 수락만 확인합니다. 서버가 256토큰 상한을 실제로 적용하는지는 서버 설정·버전·로그로 별도 확인하고 미확인 사항은 기록합니다.

```bash
preflight() {
  local run_name="$1"
  case "$LLM_MODEL" in
    hosted_vllm/?*) ;;
    *) printf '로컬 경로는 hosted_vllm/<기존 서버 모델 ID>가 필요합니다.\n' >&2; return 1 ;;
  esac
  fresh "$R/${run_name}_preflight.log" "$R/${run_name}_models.json"
  if [ -f "$R/server-files.sha256" ]; then
    sha256sum --check --status "$R/server-files.sha256"
  fi
  test "$(sha256sum "$R/server-config.txt" | cut -d' ' -f1)" = "$LLM_SERVER_ID"
  local -a auth=()
  if [ -n "${HOSTED_VLLM_API_KEY:-}" ]; then
    auth=(-H "Authorization: Bearer $HOSTED_VLLM_API_KEY")
  fi
  curl "${auth[@]}" --fail --silent --show-error --max-time 30 \
    "${LLM_API_BASE%/}/models" > "$R/${run_name}_models.json"
  python - "$R/${run_name}_models.json" <<'PY'
import json, os, sys
ids = [entry['id'] for entry in json.load(open(sys.argv[1]))['data']]
expected = os.environ['LLM_MODEL'].split('/', 1)[1]
assert expected in ids, (expected, ids)
print('Server model alias:', expected)
PY
  python - <<'PY' > "$R/${run_name}_preflight.log" 2>&1
import semijoin_baseline as baseline
lm = baseline.configure(with_retriever=False)
out = lm([[{'role': 'user', 'content': 'Reply with exactly True.'}]],
         show_progress_bar=False, timeout=60, num_retries=0)
text = out.outputs[0].strip()
assert text and 'true' in text.lower(), repr(text)
print('LOTUS local LLM route OK:', baseline.LLM_MODEL, repr(text))
PY
}
declare -f fresh preflight >> "$R/settings.sh"
```

### 시간 측정 전 데이터와 모델 파일 준비

본 측정과 같은 사용자·캐시 경로에서 실행합니다. 기존에 검증된 캐시가 있으면 그대로 사용합니다. 새 캐시가 필요하면 네트워크에 접근 가능한 준비 단계에서 아래 명령으로 고정 리비전의 데이터와 가중치·tokenizer를 받습니다. `--profile blood`는 두 BioDEX 패널이 공유하는 데이터를 준비합니다.

```bash
export HF_HOME='/absolute/path/to/new_biodex_hf_cache'
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export SENTENCE_TRANSFORMERS_HOME="$HF_HOME/hub"
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
env -u HF_HUB_OFFLINE -u HF_DATASETS_OFFLINE -u TRANSFORMERS_OFFLINE CUDA_VISIBLE_DEVICES='' \
  python prepare_pinned_cache.py --profile blood
```

이제 오프라인 로딩으로 2026-12-05 기록의 논문·간 패널 정답·모델·tokenizer를 대조합니다. 이 단계의 CPU 모델 로딩은 캐시 확인용이며 임베딩은 계산하지 않습니다. `$R/preparation.log`에 대조한 값을 남깁니다.

```bash
fresh "$R/preparation.log"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
printf 'export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1\n' >> "$R/settings.sh"
python - <<'PY' > "$R/preparation.log" 2>&1
from lotus.models import SentenceTransformersRM
from semijoin_baseline import REACTION_SETS, load_articles
from semijoin_pruning import MODELS, article_digest, digest, tokenizer_digest
from verify_haematologic_inputs import LIVER_GOLD, MODEL_REVISIONS, SPLITS, TOKENIZER_HASHES

labels = REACTION_SETS['liver']
for split, (count, _, input_hash, _) in SPLITS.items():
    data = load_articles(count if split == 'test' else None, split=split, include_abstract=True)
    gold = [[i for i, label in enumerate(labels) if label in row] for row in data['reactions_list']]
    positives, gold_hash = LIVER_GOLD[split]
    assert (len(data), article_digest(data)) == (count, input_hash), split
    assert (sum(bool(row) for row in gold), digest(gold)) == (positives, gold_hash), split
    print(split, count, positives, input_hash, gold_hash)
for name, model in MODELS.items():
    rm = SentenceTransformersRM(model=model, device='cpu', normalize_embeddings=True)
    revision = rm.transformer[0].auto_model.config._commit_hash
    tokenizer_hash = tokenizer_digest(rm.transformer.tokenizer)
    assert (revision, tokenizer_hash) == (MODEL_REVISIONS[name], TOKENIZER_HASHES[name]), name
    print(model, revision, tokenizer_hash, rm.transformer.max_seq_length)
    del rm
PY
```

### 임베딩 GPU 점검

70B가 같은 노드의 GPU에 올라간 상태에서 사전 시험을 합니다. 70B가 쓰는 카드의 여유 메모리나 별도 배정 카드를 사용할 수 있습니다. 작업에 배정된 GPU 한 장의 **전체 UUID**를 고르고 기존 `CUDA_VISIBLE_DEVICES`를 유지합니다. 표준 사전 시험은 E5와 BioLORD를 별도 프로세스에서 실제 간 라벨과 입력 길이에 가까운 본문 조각 64개로 실행하며, 실제 CUDA 장치와 메모리 기록을 남깁니다.

```bash
# benchmarks/biodex에서 실행합니다.
export EMBED_GPU_UUID='GPU-...'  # 작업에 배정된 실제 전체 UUID
prepare_embedding_gpu
check_embedding_server liver_before_embedding_probe
probe_embedding_gpu e5
check_embedding_server liver_after_e5_probe
probe_embedding_gpu biolord
check_embedding_server liver_after_embedding_probe

for name in EMBED_DEVICE EMBED_GPU_UUID EMBED_HOST EMBED_ORIGINAL_VISIBILITY LLM_GPU_UUIDS; do
  printf 'export %s=%q\n' "$name" "${!name}"
done >> "$R/settings.sh"
```

`cuda:0`은 선택한 물리 GPU 한 장만 보이는 **점수 생성 자식 프로세스의 번호**입니다. 실행기는 호스트와 현재 작업의 물리 GPU 배정을 재확인합니다. 70B 서버는 기존 GPU에 올라 있고, 점수 생성이 끝난 뒤 LLM 판정을 받습니다. GPU 할당 변경, 시험 실패, CUDA 메모리 부족 또는 70B 종료가 확인되면 다음 단계 전에 중단합니다. `embedding_allocation.log`, `embedding_probe_gpu_*.log`, `*_llm_gpu_processes.csv`와 부분 결과를 보관하세요. 같은 출력의 초기화·시험 로그는 덮어쓰지 않습니다. 재실행과 GPU 설정 변경은 사용자 결정을 받은 뒤 진행합니다.

## 실험별 실행과 시간

[run_semijoin_experiment.sh](run_semijoin_experiment.sh)가 아래 명령을 차례로 실행합니다. **70B 서버가 GPU에 올라 있고, 데이터·가중치를 받아 둔 상태**에서 각 구간의 계산·프로세스 시작·입출력·내부 검증을 외부 타이머로 잽니다. 각 실험은 자체 점수 파일을 사용합니다.

| 실험 | 구간별 작업 |
|---|---|
| 3 | E5 test 점수 생성 → 기존 조기 종료 LLM 평가 |
| 4 | BioLORD test 점수 생성 → 기존 조기 종료 LLM 평가 |
| 5 준비 | BioLORD validation 점수 생성 → 두 임계값 확정 |
| 5 test | **새 BioLORD test 점수 생성** → conservative pruning·LLM 평가 → 결과 저장 |

실행기는 Linux의 Bash·GNU `/usr/bin/time`·`setsid`·`ps`·`ss`·`nvidia-smi`를 사용합니다. 먼저 출력 충돌을 확인하고 전용 workflow 폴더를 만듭니다. 물리 GPU 할당 재검사와 실행 시작·구간 전환·종료 시 70B 상태 확인은 타이머 밖에서 합니다. 점수 생성 직후의 70B 상태 확인은 해당 준비 또는 test 구간에 포함되며 개별 score 명령 타이머는 먼저 종료합니다. 상태가 `complete`, 종료 코드가 0이며 모든 단계가 새로 완료된 경우의 측정값을 사용합니다.

### 실험 3 E5 정렬

```bash
bash run_semijoin_experiment.sh 3 "$R"
cat "$R/experiment3_workflow/status.json"
```

`test_e5.json`을 만들고 3번을 실행합니다. `experiment3/summary.json`·`articles.json`이 생성돼야 합니다. 실행기는 각 점수의 2026-12-05 입력·초록 조각·간 라벨·논문별 정답 지문과 모델 리비전·tokenizer·장치를 대조합니다. 5번의 validation도 임계값을 계산하기 전에 같은 방식으로 확인합니다.

### 실험 4 BioLORD 정렬

```bash
bash run_semijoin_experiment.sh 4 "$R"
cat "$R/experiment4_workflow/status.json"
```

**4번은 BioLORD test 점수 생성과 LLM 평가만 수행합니다.** Validation 임베딩과 threshold 계산은 하지 않습니다. `test_biolord.json`과 `experiment4/` 결과를 보존합니다.

### 실험 5 pruning

```bash
bash run_semijoin_experiment.sh 5 "$R"
cat "$R/experiment5_conservative_workflow/status.json"
```

5번은 `validation_biolord.json`과 `thresholds.json`을 먼저 생성한 뒤 test를 시작합니다. Test 구간은 자체 `test_biolord_exp5.json`을 만들어 고정한 보수적 임계값을 적용하고 `experiment5_conservative/`에 판정 결과를 저장합니다. 두 구간은 같은 초록·128토큰 조각·BioLORD 모델·정밀도·GPU 설정을 쓰며, 70B 서버는 두 구간 모두 GPU에 올라 있습니다. 5번의 준비 및 test 외부 시간을 각각 기록합니다.

5번 live는 conservative 한 번입니다. 보조 retain_95의 실제 시간은 미측정이며 아래 replay로 품질·논리 호출 수만 확인합니다. 모두 pruning이면 `articles.json`·`summary.json`은 생성되지만 `progress.jsonl`은 없어도 정상입니다.

| score 파일 | 생성 단계 | null 점수 요약 로그 |
|---|---|---|
| `test_e5.json` | 3번 | `test_e5_score.log` |
| `test_biolord.json` | 4번 | `test_biolord_score.log` |
| `validation_biolord.json` | 5번 | `validation_biolord.log` |
| `test_biolord_exp5.json` | 5번 | `test_biolord_exp5_score.log` |

각 로그의 `null_scores=`에서 null 총개수·영향 논문 수·행 번호를 읽습니다. 빈 초록의 null도 포함하고 0개여도 0/0/[]를 출력합니다. 원래 순서 평가·조기 종료·pruning 규칙은 바꾸지 않습니다.

## 실측 후 두 정책 replay

`calibrate`·`replay` CLI의 기존 출력 보호는 아직 보완하지 않았습니다. 현재 입력이 아닌 다른 기존 파일은 덮어쓸 수 있으므로 아래 `fresh`와 고정 출력 파일명을 유지합니다. 수동으로 경로를 바꾸면 **변경한 실제 출력 경로**가 없는지도 먼저 확인합니다.

**다음은 모든 실측 타이머 밖에서 수행하는 분석입니다.** 4번의 원본 점수·완료 판정에 5번에서 만든 두 threshold를 적용합니다. 추가 LLM 호출은 없으며 replay의 `lm_calls`는 정책을 적용했을 때의 예상 논리 호출 수입니다.

```bash
fresh "$R/experiment5_conservative_replay.json" "$R/experiment5_retain95_replay.json"
python semijoin_pruning.py replay "$R/test_biolord.json" \
  --calibration "$R/thresholds.json" --policy conservative \
  --source-dir "$R/experiment4" --output "$R/experiment5_conservative_replay.json"
python semijoin_pruning.py replay "$R/test_biolord.json" \
  --calibration "$R/thresholds.json" --policy retain_95 \
  --source-dir "$R/experiment4" --output "$R/experiment5_retain95_replay.json"
```

## 품질 집계

실측마다 **그 실행이 만든 원본 점수 파일**을 짝지어 줍니다. 5번에는 `test_biolord_exp5.json`, 4번과 그 replay에는 `test_biolord.json`을 사용합니다. 집계 중 LLM 호출은 없습니다.

```bash
fresh "$R/comparison.json"
python semijoin_pruning.py report --scores "$R/test_biolord.json" \
  --run "$R/test_e5.json" "$R/experiment3" \
  --run "$R/test_biolord.json" "$R/experiment4" \
  --run "$R/test_biolord_exp5.json" "$R/experiment5_conservative" \
  --replay "$R/experiment5_conservative_replay.json" \
  --replay "$R/experiment5_retain95_replay.json" \
  --timing-root "$R" \
  --output "$R/comparison.json"
```

위 예시의 보고서는 3 live·2 replay 행을 만들고, `missing_experiments=[1,2]`, `vs_join_full=null`을 표시합니다. **과거 1·2번 보관본을 추가하거나 중단 후 복구한 판정을 집계할 때는 `--timing-root "$R"`를 빼고 별도 출력 경로에 품질 보고서를 만듭니다.** 1·2번의 `summary_full.json`·`summary_early.json`을 `--baseline-summary`로 추가하고, 요약 파일 옆에 `join_full_join.csv`·`early_stop_join.csv`를 둡니다. 선택 CSV도 있으면 ID를 대조합니다. 논문 단위 TP·FP·FN·precision·recall·F1은 `results[].vs_labels`에서 읽습니다.

**수락 라벨의 RP·P·R·F1@5·10·20**은 `results[].panel_label_topk`에 있습니다. 예를 들어 `panel_label_topk["5"].f1`은 라벨 F1@5입니다. 기존 `panel_label_rank_precision`에서도 같은 RP 값을 읽을 수 있습니다.

패널 정답이 있는 문서마다 상위 K개의 수락 라벨 중 정답을 맞힌 수를 셉니다. Precision은 K, recall은 패널 정답 라벨 수, RP는 두 분모 중 작은 값으로 나눕니다. F1은 **문서마다** precision과 recall의 조화평균을 구한 뒤 평균합니다. 1번은 수락 라벨을 고정 후보 순서로 놓고, 조기 종료 실험은 첫 수락 라벨 하나를 사용합니다. 수락이 없거나 pruning으로 생략된 양성은 0점입니다. 1·2번의 라벨별 CSV가 없거나 패널 양성이 없으면 `null`입니다.

후보가 10개라 @10과 @20에서 보는 라벨은 같습니다. RP와 recall은 같고, precision과 F1은 분모가 커져 낮아질 수 있습니다. 전체 문서의 선택 품질과 오탐은 `vs_labels`에서 확인합니다. [LOTUS BioDEX 다중 라벨 실험](https://www.vldb.org/pvldb/vol18/p4171-patel.pdf#page=9)

각 live/replay는 자기 원본 점수 **전체 해시**를 검증합니다. 4·5번 간 비교에서는 독립 재계산으로 달라지는 `embedding_time_s`만 제외하고 입력·모델·조각·라벨·장치·실제 점수·gold가 같아야 합니다. 실제 점수가 미세하게라도 다르면 보고서가 거부합니다. 두 결과를 보존해 원인과 정렬·두 threshold의 gate 결정을 확인하세요. 허용 오차를 임의로 넣거나 5번 파일을 4번 파일로 바꿔 통과시키지 않습니다.

## 시간과 순위 확인

주 비교는 **test 처리 시간 `test_wall_s`**입니다. 보정이 처음 필요한 경우를 보여주기 위해 5번의 **준비 시간 `preparation_wall_s`**와 **최초 사용 비용 `first_use_wall_s`**도 따로 보고합니다. `total_wall_s`는 `first_use_wall_s`와 같습니다. Replay 시간 필드는 모두 `null`입니다.

| 실험 | Test 처리 시간 원본 | 임계값 준비 시간 원본 |
|---|---|---|
| 3·4 | `experiment3_workflow/total_wall_s.txt`, `experiment4_workflow/total_wall_s.txt` | 별도 준비 없음 (`0`) |
| 5 | `experiment5_conservative_workflow/test_wall_s.txt` | `experiment5_conservative_workflow/preparation_wall_s.txt` |

최초 사용 비용은 **두 외부 구간 타이머의 합**입니다. Score·calibrate·run별 내부 단계 타이머는 상세 분석에 사용합니다.

```bash
python - <<'PY'
import json, math, os
from pathlib import Path
from semijoin_pruning import digest, load_scores
root = Path(os.environ['R'])
read = lambda path: json.loads(path.read_text(encoding='utf-8'))
names = ['experiment3', 'experiment4', 'experiment5_conservative']
phases = [
    ['test_e5_score', 'experiment3'],
    ['test_biolord_score', 'experiment4'],
    ['validation_biolord', 'calibration', 'test_biolord_exp5_score', 'experiment5_conservative'],
]
completed = []
for number, name, stages in zip([3, 4, 5], names, phases):
    workflow = root / f'{name}_workflow'
    status = read(workflow / 'status.json') if (workflow / 'status.json').exists() else {}
    summary_path = root / name / 'summary.json'
    if status.get('status') != 'complete' or status.get('exit_code') != 0 or not summary_path.exists():
        print(name, 'timing unavailable (failed, interrupted, or no completed workflow)')
        continue
    summary = read(summary_path)
    if summary['resumed']:
        print(name, 'timing unavailable (resumed)')
        continue
    assert status['experiment'] == number
    try:
        test_timer = 'test_wall_s.txt' if number == 5 else 'total_wall_s.txt'
        test_seconds = float((workflow / test_timer).read_text())
        preparation_seconds = float((workflow / 'preparation_wall_s.txt').read_text()) if number == 5 else 0.0
        stage_times = {p: float((root / f'{p}_wall_s.txt').read_text().strip()) for p in stages}
    except (OSError, ValueError):
        print(name, 'timing unavailable (missing or invalid timer)')
        continue
    assert all(math.isfinite(t) and t >= 0 for t in [test_seconds, preparation_seconds, *stage_times.values()])
    test_stages = stages[2:] if number == 5 else stages
    assert test_seconds + 0.1 >= sum(stage_times[p] for p in test_stages)
    if number == 5:
        assert preparation_seconds + 0.1 >= sum(stage_times[p] for p in stages[:2])
    assert stage_times[name] + 0.1 >= summary['invocation_time_s']
    rows = read(root / name / 'articles.json')
    assert [r['_qid'] for r in rows if r['gold_positive']] == [29, 119, 134, 143, 148, 153, 158, 167, 198, 223]
    ranks = [r['first_gold_witness_rank'] for r in rows if r['gold_positive']]
    print(name, 'calls', summary['lm_calls'], 'F1', summary['f1'], 'recall', summary['recall'])
    print('mean first gold witness rank', sum(ranks) / len(ranks) if ranks else None)
    print('test seconds', test_seconds, 'preparation seconds', preparation_seconds,
          'first-use seconds', round(preparation_seconds + test_seconds, 2), 'stage seconds', stage_times)
    completed.append(name)
if completed == names:
    ms = [read(root / name / 'manifest.json') for name in names]
    assert all(m['model'] == os.environ['LLM_MODEL'] and m['workers'] == 8 and m['llm_batch'] == 8 for m in ms)
    assert all(m['max_tokens'] == 256 and m['temperature'] == 0 for m in ms)
    for key in ['model', 'instruction', 'max_tokens', 'temperature', 'workers', 'llm_batch', 'endpoint_sha256', 'llm_server_id']:
        assert len({json.dumps(m[key], sort_keys=True) for m in ms}) == 1, key
    scores = [load_scores(root / p) for p in ['test_e5.json', 'test_biolord.json', 'test_biolord_exp5.json']]
    validation = load_scores(root / 'validation_biolord.json')
    choice = read(root / 'embedding-choice.json')
    for key in ['EMBED_DEVICE', 'EMBED_GPU_UUID', 'EMBED_HOST', 'EMBED_ORIGINAL_VISIBILITY']:
        assert choice[key] == os.environ[key], key
    assert all(s['embedding_device'] == os.environ['EMBED_DEVICE'] for s in [*scores, validation])
    for key in ['input_sha256', 'chunks_sha256', 'reactions']:
        assert len({digest(s[key]) for s in scores}) == 1, key
    assert len({digest(s['scorer']['chunking']) for s in scores}) == 1
    assert {k: v for k, v in scores[1].items() if k != 'embedding_time_s'} == {k: v for k, v in scores[2].items() if k != 'embedding_time_s'}
    calibration = read(root / 'thresholds.json')
    assert validation['scorer'] == scores[2]['scorer'] == calibration['scorer']
    assert validation['reactions'] == scores[2]['reactions'] == calibration['reactions']
    assert validation['input_sha256'] == calibration['validation_input_sha256']
    print('Cross-experiment settings and score checks passed.')
else:
    print('Cross-experiment check: unavailable until all three fresh workflows complete.')
PY
```

5번 test 시간은 준비된 임계값을 사용하는 조건에서 새 test 임베딩과 LLM 평가·저장까지 직접 잰 값입니다. 최초 사용 비용에는 validation 전체의 임베딩·보정·저장도 포함됩니다. 과거에 준비와 test를 한 번에 잰 5번 기록은 당시 범위의 전체 시간으로만 표시합니다.

최초 파일 다운로드·70B 서버 기동·GPU 시험·사전 연결 점검·실측 후 replay와 공통 보고서는 주 시간 밖입니다. 모든 방법은 검증된 오프라인 캐시를 사용합니다. 과거 1·2번의 외부 시간은 출처를 밝혀 별도로 인용하고, 같은 환경의 현재 3~5번을 주 시간 비교로 사용합니다.

## 중단 시 재개

실행기가 실패하거나 중단되면 **집계 전에** 원본 workflow 상태·타이머·점수·진행 기록과 GPU·서버 로그를 지속 저장소에 복사합니다. 일부 단계에서 재개하면 시간은 부분 기록입니다. GPU 오류가 난 경우 조건 변경과 재실행은 사용자 결정을 받은 뒤 진행합니다. 처음부터 다시 실측할 때는 새 출력 위치를 사용합니다.

실행기에 HUP·INT·TERM이 전달되면 해당 측정 작업 그룹에도 종료를 전달하고 실패 상태를 기록합니다. 공유 70B 서버는 종료 대상이 아닙니다. SIGKILL·노드 종료는 상태를 기록할 수 없어 `running`이 남을 수 있으며 성공으로 해석하지 않습니다. 다시 제출하기 전에 기존 작업이 종료됐는지 확인합니다.

사용자와 합의한 **LLM 평가만 복구**할 때는 기존 환경과 인증을 활성화하고 `source /실제/기존/R/settings.sh`, `cd "$BENCHMARK_DIR"` 후 아래와 같이 실행합니다. 처음 확인한 70B 프로세스와 GPU가 유지된 상황에 적용하는 명령입니다. Workflow는 기존 중단 상태를 유지하고 구간 시간은 미측정으로 둡니다. 복구한 판정의 공통 보고서는 `--timing-root` 없이 별도 품질 파일로 생성합니다.

```bash
source ../semijoin_embedding.sh
check_embedding_context
check_embedding_server experiment3_resume1
preflight experiment3_resume1
fresh "$R/experiment3_resume1_wall_s.txt" "$R/experiment3_resume1.log"
/usr/bin/time -f '%e' -o "$R/experiment3_resume1_wall_s.txt" \
  python semijoin_pruning.py run "$R/test_e5.json" --experiment 3 \
  --output-dir "$R/experiment3" > "$R/experiment3_resume1.log" 2>&1
```

4번은 원래 `test_biolord.json`, 5번은 **`test_biolord_exp5.json`과 원래 `thresholds.json`·conservative 정책**을 사용합니다. 같은 설정만 재개하며 점수·최초 타이머를 덮지 않습니다. 점수를 다시 만들어야 하면 원래 호스트·GPU 할당을 재확인합니다. 완료된 workflow를 재호출하면 기존 파일을 보호하기 위해 거부합니다.

## 결과 백업

예약 종료 전에 **이번 `R` 전체**를 지속 저장소에 보관하고 파일 목록·크기·SHA-256으로 일치를 확인합니다. 네 점수 JSON, 임계값, live 세 폴더, replay 두 파일, comparison, 단계 타이머·로그와 각 workflow의 상태·타이머·로그를 포함합니다. 5번 workflow의 `preparation_wall_s.txt`·`preparation.log`와 `test_wall_s.txt`·`execution.log`, `embedding-choice.json`, GPU 시험 로그와 `*_llm_gpu_processes.csv`도 확인합니다. 인증 정보와 모델 가중치 파일 자체는 결과 백업에 넣지 않습니다.
