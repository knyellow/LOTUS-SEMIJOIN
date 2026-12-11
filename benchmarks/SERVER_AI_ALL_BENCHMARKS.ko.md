# 서버 AI 통합 실행 요청 · 간 → 혈액 → Stack Overflow

PR #9~#12를 병합한 저장소의 `main` 커밋을 한 번 고정해 아래 전체 작업을 진행해주세요. **간 6회 → 혈액 6회 → Stack Overflow 5회, 총 17회 실측**입니다. 각 벤치마크의 실행·집계·현재 관리 서버로의 백업이 성공한 뒤 다음 벤치마크를 시작해주세요.

## 실행할 실험

| 순서 | 벤치마크 | 실측 순서 | 패널별 문서 |
|---|---|---|---|
| 1 | BioDEX 간 | 1 → 2 → 3 → 4 → 5(100%) → 5(95%) | [실행 절차](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/main/benchmarks/biodex/NEGATIVE_PRUNING_RUNBOOK.ko.md) · [패널 프롬프트](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/main/benchmarks/biodex/SERVER_AI_EXPERIMENT_PROMPT.ko.md) |
| 2 | BioDEX 혈액 | 1 → 2 → 3 → 4 → 5(100%) → 5(95%) | [실행 절차](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/main/benchmarks/biodex/HAEMATOLOGIC_RUNBOOK.ko.md) · [패널 프롬프트](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/main/benchmarks/biodex/HAEMATOLOGIC_SERVER_AI_PROMPT.ko.md) |
| 3 | Stack Overflow | 1 → 2 → 3 → 5(100%) → 5(95%) | [실행 절차](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/main/benchmarks/stackoverflow/README.ko.md) · [패널 프롬프트](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/main/benchmarks/stackoverflow/SERVER_AI_PROMPT.ko.md) |

Stack Overflow에는 4번 BioLORD 조건이 없습니다. 두 5번은 모두 새 70B 판정을 수행합니다. 각 묶음의 실측이 끝나면 런처가 보조 replay 두 개도 생성합니다. 전체 결과는 **실측 17행과 보조 replay 6행**입니다.

[GitHub 원본](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/main/benchmarks/SERVER_AI_ALL_BENCHMARKS.ko.md)을 함께 제공합니다. 링크는 문서를 찾는 용도이며, 실행할 때는 아래에서 고정한 `$CHECKOUT/benchmarks/`의 같은 파일을 읽어주세요. 로컬 사본이나 복사한 요청에서도 코드 경로의 기준은 해당 체크아웃입니다.

## 0. GPU 노드 접속과 현재 서버의 백업 준비

**Claude를 실행하는 현재 서버를 관리·수신 서버로 유지**하고, 아래 SSH로 배정된 GPU 노드에 접속해주세요. 모델 설치·준비·실측은 GPU 노드에서 수행하고, 결과는 현재 관리 서버로 가져옵니다.

```bash
ssh Nayun@c4130-110133.wisc.cloudlab.us
```

GPU 노드에서 새 루트와 공통 로그 경로를 먼저 만드세요.

```bash
set -euo pipefail
RUN_ROOT='/absolute/path/on/gpu/new-run-root'
test ! -e "$RUN_ROOT" && test ! -L "$RUN_ROOT" || exit 1
mkdir -p -- "$(dirname "$RUN_ROOT")"
mkdir -- "$RUN_ROOT"
mkdir -- "$RUN_ROOT/common"
```

- GPU 노드에서 본인 계정으로 읽고 쓸 수 있는 새 `RUN_ROOT`와 `RUN_ROOT/common/`을 준비해주세요. 각 suite의 하위 폴더는 런처가 생성하므로 미리 만들지 마세요.
- **clone·패키지 설치·모델 준비 전에** 관리 서버의 새 전용 수신 경로를 정하고 첫 동기화를 확인해주세요. 관리 서버와 GPU 노드 모두 rsync를 사용할 수 있어야 하며, 예약 종료 뒤에도 수신 경로에 접근할 수 있어야 합니다.
- 관리 서버의 `GPU_HOST`는 `Nayun@c4130-110133.wisc.cloudlab.us`, `RUN_DIR`는 GPU 노드의 `RUN_ROOT` 절대경로, `RECEIVE_DIR`는 관리 서버의 수신 절대경로입니다. 접속 계정·파일 읽기·수신 쓰기를 작은 확인 파일의 전송과 해시 대조로 확인해주세요.
- 관리 서버에서 GPU 노드의 폴더를 **pull**하는 별도 감시 작업을 실행해주세요. 10분마다 전체를 복사하고, 하위 `completed_experiments.log`에 새 완료행이 생기거나 작업이 실패·중단되면 즉시 추가 전송합니다. 완료 감시는 10분 주기와 별도로 유지하며 전송끼리는 겹치지 않게 직렬화해주세요.
- 설치·환경 준비와 SSH·각 런처의 stdout/stderr, 시작·종료 시각, 종료 코드와 중단 상황을 `RUN_ROOT/common/` 또는 관리 서버의 세션 로그에 남겨주세요. `set -e`로 실행 셸이 종료돼도 관리 서버의 감시가 실패를 기록하고 부분 파일을 복사하도록 구성해주세요.

아래는 **관리 서버에서 최초 한 번** 수행하는 수신 경로 생성과 복사입니다. 해당 실행의 실제 절대경로를 지정해주세요. 이후 전송은 같은 수신 경로로 반복합니다. 전송·관리 세션 기록은 수신 사본 폴더 밖의 전용 로그 폴더에 저장하고, 최종 아카이브에 함께 담아주세요.

```bash
set -euo pipefail
GPU_HOST='Nayun@c4130-110133.wisc.cloudlab.us'
RUN_DIR='/absolute/path/on/gpu/new-run-root'
RECEIVE_DIR='/absolute/path/on/management/received-run-root'
MANAGEMENT_LOG_DIR='/absolute/path/on/management/management-logs'
test ! -e "$RECEIVE_DIR" && test ! -L "$RECEIVE_DIR" || exit 1
test ! -e "$MANAGEMENT_LOG_DIR" && test ! -L "$MANAGEMENT_LOG_DIR" || exit 1
mkdir -p -- "$(dirname "$RECEIVE_DIR")" "$(dirname "$MANAGEMENT_LOG_DIR")"
mkdir -- "$RECEIVE_DIR"
mkdir -- "$MANAGEMENT_LOG_DIR"
rsync -a -s --no-owner --no-group -- "$GPU_HOST:$RUN_DIR/" "$RECEIVE_DIR/"
```

## 1. 병합된 main 코드와 환경 고정

- 관리 서버에서 GPU 노드 접속, 예약 종료 시각, GPU 노드 밖에 있는 수신 서버의 저장 공간과 접근을 먼저 확인해주세요. 실행 중인 서비스가 있으면 소유자와 포트·GPU 반환을 조율해주세요.
- PR #9~#12의 병합 완료를 확인하고 `origin/main`을 한 번 받아 전체 SHA를 고정합니다. 세 벤치마크가 같은 커밋을 사용합니다. 깨끗한 새 체크아웃에서 준비해주세요.
- 이 커밋의 코드·문서·editable 설치를 세 벤치마크가 모두 사용합니다. 실험 도중 pull, checkout, 코드 수정, 환경·모델·배치 변경을 하지 마세요. 변경이 필요하면 로그를 보존하고 사용자 결정을 기다려주세요.

```bash
# GPU 노드에서 준비합니다. 새 체크아웃 경로로 실제 절대경로를 지정하세요.
set -euo pipefail
unset PYTHONOPTIMIZE
RUN_ROOT='/absolute/path/on/gpu/new-run-root'  # 0절에서 만든 실제 경로
test -d "$RUN_ROOT/common"
CHECKOUT='/absolute/path/to/new-main-checkout'
git clone --no-checkout https://github.com/knyellow/LOTUS-SEMIJOIN.git "$CHECKOUT"
cd "$CHECKOUT"
git fetch origin main
export EXPERIMENT_SHA
EXPERIMENT_SHA="$(git rev-parse FETCH_HEAD)"
git switch --detach "$EXPERIMENT_SHA"
test -z "$(git status --porcelain)"
printf 'Experiment commit=%s\n' "$EXPERIMENT_SHA"
printf '%s\n' "$EXPERIMENT_SHA" > "$RUN_ROOT/experiment_commit.txt"
```

[공통 환경과 고정 캐시 준비](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/main/benchmarks/biodex/HAEMATOLOGIC_RUNBOOK.ko.md#실행-전-확인)에 맞춘 Python 환경을 활성화하고 저장소 루트에서 `python -m pip install --no-deps -e .`로 설치해주세요. 같은 사용자·가상환경·캐시를 계속 사용해주세요. BioDEX test·validation, E5·BioLORD 가중치와 tokenizer, Stack Overflow 원자료 CSV 5개를 사전 준비하고 입력 검증을 마쳐주세요. 다운로드·캐시 준비는 test 타이머 밖입니다.

70B 가중치는 `Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf`, SHA-256은 `f775c87029be95fb41df9e2882e6e938b73121c30ffc235ac6b6b880add49aa5`입니다. llama.cpp b13004(`a105b192`) 실행 파일을 사용합니다. 런처가 모델 해시·빌드·환경·입력과 GPU 배정을 검증합니다. 실제 경로를 찾아 사용하고 설정을 바꿔 우회하지 마세요.

## 2. GPU 필수 조건

**같은 GPU 노드에서 70B가 GPU에 올라 있는 동안 E5·BioLORD 인코더도 GPU에서 계산해야 합니다.** 70B를 내리고 임베딩만 계산한 뒤 그 시간을 대입하는 방식은 이번 본 실측 절차에 포함되지 않습니다.

- 70B는 승인된 V100-SXM2-16GB 네 장을 사용합니다. 임베딩에는 배정된 GPU 한 장의 전체 UUID를 `EMBED_GPU_UUID`로 지정하고 세 벤치마크의 test·validation에 동일하게 적용해주세요.
- 네 장만 배정됐으면 그 네 장 중 한 장을 임베딩과 공유할 수 있습니다. 다섯 번째 카드가 필수인 것은 아닙니다. 다섯 장 이상 보이면 70B에 승인된 네 장을 `LLM_GPU_UUIDS`에 쉼표로 연결해주세요. 할당받은 별도 카드도 임베딩에 사용할 수 있습니다.
- 부모 `CUDA_VISIBLE_DEVICES`를 유지해주세요. 런처가 자식별로 70B 네 장과 임베딩 한 장의 가시성을 설정합니다. `EMBED_DEVICE=cuda:0`은 런처가 고정합니다.
- 각 suite의 첫 70B가 기동되면 타이머 밖에서 실제 GPU 임베딩 사전 시험을 합니다. BioDEX는 E5·BioLORD, Stack Overflow는 E5를 시험합니다. 시험 통과 후 점수 프로세스가 GPU 인코딩을 마치고 종료하면 같은 70B 프로세스로 판정합니다. 두 모델의 계산 요청을 동시에 발생시킨다는 뜻은 아닙니다.
- 간 패널의 첫 1번 전에는 런처가 **70B 적재 → E5 GPU 시험 → BioLORD GPU 시험**을 진행하며 두 시험을 모두 통과해야 실측이 시작됩니다. 관리 서버에서 `embedding_probe_gpu_e5.log`·`embedding_probe_gpu_biolord.log`와 각 시험 직후의 `*_end_llm_gpu_processes.csv`를 감시해 확인 즉시 GPU UUID·70B PID·인코더 성공·메모리 기록을 보고해주세요. 런처는 시험 성공 후 자동 진행하므로 보고 도착이 실측 시작보다 앞선다고 보장하지는 않습니다.
- 토큰화·조각 분할과 NumPy 점수 집계는 CPU에서 수행합니다. 1·2번은 정렬용 점수를 계산하지 않으며 기존 실행기의 CPU E5 초기화 시간이 포함됩니다. GPU 필수 조건은 3번 이후와 5번 validation의 인코더 계산에 적용됩니다.
- GPU 시험 실패, OOM, 장치 이탈, 70B 종료, 입력·점수 불일치, 집계 실패가 있으면 후속 실험과 다음 벤치마크를 중단해주세요. 부분 결과와 오류·GPU 로그를 수신 서버로 복사하고 사용자에게 보고해주세요. CPU 전환, 배치 축소, 다른 모델·노드로 변경, 재실행은 사용자 결정을 받은 뒤 진행해주세요.

`--device cuda:0`, 점수 JSON의 `embedding_device=cuda:0`, `embedding-choice.json`, 서버 PID와 구간별 GPU 프로세스 증거를 함께 확인해주세요. 70B의 CUDA 실행 오류, 또는 3번 이후 test·5번 validation 인코더의 CPU 대체나 GPU 증거 불일치가 있으면 성공으로 처리하지 마세요. 위에서 설명한 CPU 전처리와 baseline 초기화는 예정된 경로입니다.

## 3. 순차 실행과 독립 비용

아래 세 명령을 저장소 루트에서 순서대로 실행해주세요. `RUN_ROOT`는 세 suite의 새 결과 폴더를 담을 부모 경로입니다. `STACK_SOURCE`에는 고정 CSV 5개가 있어야 합니다. 각 suite 결과 폴더 자체는 미리 만들지 마세요. 실행을 유지할 세션에서 로그와 종료 코드를 남겨주세요.

```bash
set -euo pipefail
unset PYTHONOPTIMIZE
test "$(git rev-parse HEAD)" = "$EXPERIMENT_SHA"
test -z "$(git status --porcelain)"

export EMBED_GPU_UUID='GPU-...'  # 배정된 한 장의 실제 전체 UUID
# 다섯 장 이상이 보이면 승인된 네 장의 실제 전체 UUID를 지정합니다.
# export LLM_GPU_UUIDS='GPU-...,GPU-...,GPU-...,GPU-...'

test -d "$RUN_ROOT/common"  # 설치·준비 전부터 백업 중인 같은 경로
LLAMA_SERVER='/absolute/path/to/llama-server'
MODEL_GGUF='/absolute/path/to/Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf'
STACK_SOURCE='/absolute/path/to/stack-source'

run_logged() {
  local name="$1" code=0
  shift
  date -u '+%Y-%m-%dT%H:%M:%SZ' > "$RUN_ROOT/common/${name}_started_utc.txt"
  "$@" > "$RUN_ROOT/common/${name}_launcher.log" 2>&1 || code=$?
  printf '%s\n' "$code" > "$RUN_ROOT/common/${name}_exit_code.txt"
  date -u '+%Y-%m-%dT%H:%M:%SZ' > "$RUN_ROOT/common/${name}_ended_utc.txt"
  return "$code"
}
```

아래 간 명령부터 실행하고 완료 검증과 백업 확인을 마쳐주세요.

```bash
run_logged liver bash benchmarks/biodex/run_biodex_suite.sh liver \
  "$RUN_ROOT/liver" "$LLAMA_SERVER" "$MODEL_GGUF"
```

간 실행과 다음 절의 완료 검증·수신 사본 검증이 성공하면 혈액을 실행해주세요.

```bash
run_logged haematologic bash benchmarks/biodex/run_haematologic_suite.sh \
  "$RUN_ROOT/haematologic" "$LLAMA_SERVER" "$MODEL_GGUF"
```

혈액도 같은 확인을 마친 뒤 Stack Overflow를 실행해주세요.

```bash
run_logged stackoverflow bash benchmarks/stackoverflow/run_suite.sh \
  "$RUN_ROOT/stackoverflow" "$LLAMA_SERVER" "$MODEL_GGUF" "$STACK_SOURCE"
```

세 명령을 한 번에 무조건 제출하지 마세요. **각 명령 종료 → 완료 결과 검증 → 즉시 백업·사본 검증 → 포트 8080과 GPU 반환 확인 → 다음 명령** 순서를 지켜주세요. 실패 뒤 다음 줄이 실행되지 않도록 실패를 전파하는 작업 세션을 사용해주세요. 백업 감시는 실험 프로세스와 별도로 유지해주세요.

각 실측은 같은 설정의 새 70B 서버·Python 프로세스·독립 출력과 체크포인트를 사용합니다. 3번·4번과 두 5번은 자기 test 점수도 새로 계산합니다. 파일·모델 다운로드 캐시는 사전 준비해 공유하며, OS 파일 캐시까지 초기화하는 측정은 아닙니다.

5번은 validation 점수를 한 번 생성해 양성 100%를 남기는 `conservative`와 최소 95%를 남기는 `retain_95`를 `thresholds.json`에 함께 고정합니다. 두 정책은 같은 보정 파일을 사용하고, 각자 새 test 점수와 새 70B 판정으로 독립 실측합니다. Test 결과를 보고 임계값을 다시 고르지 마세요.

주 시간 비교는 **`test_wall_s`**입니다. 5번 validation·임계값 준비는 두 test 타이머 밖의 `preparation_wall_s`로 한 번 기록합니다. 70B 서버 기동·사전 시험·다운로드·종료·replay·최종 집계는 test 타이머 밖입니다. Test 점수 생성 명령의 모델 로딩·인코딩·점수 계산·저장, 그 명령 직후의 입력·장치·점수 검증과 70B 상태 확인, 이어지는 LLM 판정·결과 저장을 포함합니다. 점수 명령 자체의 외부 타이머보다 전체 test 타이머의 범위가 넓습니다. [BioDEX 시간 파일](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/main/benchmarks/biodex/NEGATIVE_PRUNING_RUNBOOK.ko.md#한-번에-실행) · [Stack Overflow 실행과 시간](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/main/benchmarks/stackoverflow/README.ko.md#서버-실행)

## 4. 각 suite 완료 검증

다음 항목을 확인한 뒤 그 suite의 결과를 백업해주세요.

| 확인 항목 | 간 / 혈액 | Stack Overflow |
|---|---|---|
| `comparison.json` 실측 / replay 행 수 | 6 / 2 | 5 / 2 |
| 누락 | `missing_experiments=[]`, `missing_pruning_policies=[]` | 동일하며 `not_applicable_experiments=[4]` |
| 두 5번 실측의 `threshold_source.policy` | `conservative`, `retain_95` 각각 1행 | 동일 |
| 완료 기록 | `experiment1..5`와 `experiment5_retain_95` | `experiment1,2,3,5,5_retain_95` |
| 점수 JSON의 장치 | test 4개 + validation 1개 모두 `cuda:0` | test 3개 + validation 1개 모두 `cuda:0` |

`results[].mode=live`와 `mode=replay`를 구분해주세요. 모든 live 행의 `test_wall_s`가 유효하고 두 replay의 시간은 `null`인지 확인해주세요. `code_commit.txt`는 세 suite 모두 `EXPERIMENT_SHA`와 같아야 합니다. 두 5번은 같은 validation·보정 출처를 사용해야 합니다.

Replay는 **BioDEX 4번 또는 Stack Overflow 3번**의 저장 판정·호출 수에 문서 생략만 적용한 사후 계산입니다. 새 LLM 호출은 0회이며 실제 두 5번의 비용·품질·시간을 대신하지 않습니다. 원본 score·정렬·생략 결정이 달라져 공식 집계가 실패하면 값을 바꾸거나 검사 옵션을 제거하지 말고 원본과 로그를 보존해주세요.

## 5. 백업과 전달

수신 서버는 **Claude를 실행하는 현재 관리 서버**입니다. GPU 노드와 다른 이 서버의 지속 저장 경로를 사용해주세요. [전체 동기화·아카이브·체크섬 절차](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/main/benchmarks/biodex/HAEMATOLOGIC_RUNBOOK.ko.md#결과-백업)를 사용합니다.

- 감시·동기화 대상은 세 suite와 공통 기록을 담은 **`RUN_ROOT` 전체**입니다. 실행 중 **10분마다** 복사하고, 각 `completed_experiments.log`에 실측 완료가 추가될 때와 실패·중단 직후에도 즉시 복사해주세요. 백업 성공·실패 시각을 관리 서버에 남기고 실패한 전송은 재시도해주세요.
- 각 suite가 끝나면 replay와 `comparison.json`까지 최종 동기화하고 원본과 수신 사본을 체크섬 기준으로 대조해주세요. 완료 파일 몇 개만 복사하지 마세요. 백업 확인 후 다음 suite를 시작해주세요.
- 완료된 각 suite는 관리 서버의 사본에서 별도 `.tar.gz`와 `.tar.gz.sha256`도 만들어주세요. `tar -tzf`와 `sha256sum -c`로 확인하고 **다음 suite를 시작하기 전에** 관리 서버 호스트·두 절대경로·크기·SHA-256·다운로드 방법을 알려주세요. 원본 전체의 대조는 suite 종료 후 쓰기가 멈춘 상태에서 수행합니다. 다음 실측이 진행 중인 중간 동기화는 그 시점의 부분 사본으로 표시합니다.
- 세 suite 전체와 공통 환경·고정 커밋 기록, 진행·실패 로그, 원자료 검증 기록을 보존해주세요. 실험별 서버 명령·가중치 해시·GPU 증거·점수 JSON·보정 파일·모든 요약·라벨별 CSV·선택 CSV·articles·진행 JSONL·타이머·두 replay·comparison이 필요합니다. Stack Overflow는 `input/` 전체도 포함해주세요.
- 종합 결과표와 실행 경과 보고서를 GPU 노드의 `RUN_ROOT`에 파일로 저장한 뒤 마지막 동기화를 수행해주세요. `experiment_commit.txt`와 공통 로그까지 원본·수신 사본을 대조한 다음 백업 감시를 종료해주세요. 관리 서버에만 있는 전송·SSH·감시·실패 기록은 `MANAGEMENT_LOG_DIR`에 모아주세요. 이 기록을 수신 사본에만 추가하면 원본 대조에서 차이가 생기므로 두 폴더를 구분합니다.
- 수신 서버의 최종 사본에서 **`RUN_ROOT` 전체와 `MANAGEMENT_LOG_DIR`를 한 아카이브**로 압축하고 파일 목록과 SHA-256을 검증해주세요. 세 벤치마크 하위 폴더와 공통 기록이 모두 들어 있어야 합니다. 가중치 파일과 인증 값은 결과 압축에 넣지 마세요. 현재 절차에는 70B 없는 GPU 단독 시간 측정을 추가하지 않습니다.
- 최종 전달은 **전체 아카이브와 체크섬 파일**, 접근 가능한 호스트·절대경로·크기·SHA-256·다운로드 방법입니다. 예약 종료 뒤에도 접근 가능한지 먼저 확인해주세요.
- 실패·중단 때도 관리 서버에 남은 전체 사본과 `MANAGEMENT_LOG_DIR`를 시각이 붙은 부분 아카이브로 보관하고 `.sha256`을 검증해주세요. 완료 실측·진행 중 실측·빠진 파일을 보고해주세요. 수신 로그와 아카이브는 동기화 대상 사본 바깥에 두어 체크섬 비교를 방해하지 않게 해주세요.

관리 서버에서 최종 전체 아카이브를 만드는 예시입니다. `RECEIVE_DIR`와 `MANAGEMENT_LOG_DIR`는 위에서 정한 두 폴더입니다. 관리 로그는 쓰기를 마치거나 고정 스냅샷을 만든 뒤 그 경로를 지정하고, 압축 명령의 출력은 해당 폴더 밖에 기록해주세요. 아래 아카이브는 두 폴더 바깥의 새 경로로 지정합니다.

```bash
(
  set -euo pipefail
  ARCHIVE='/absolute/path/on/management/archives/complete-run.tar.gz'
  test ! -e "$ARCHIVE" && test ! -L "$ARCHIVE" || exit 1
  test ! -e "$ARCHIVE.sha256" && test ! -L "$ARCHIVE.sha256" || exit 1
  test "$(basename "$RECEIVE_DIR")" != "$(basename "$MANAGEMENT_LOG_DIR")"
  mkdir -p -- "$(dirname "$ARCHIVE")"
  tar -czf "$ARCHIVE" \
    -C "$(dirname "$RECEIVE_DIR")" "./$(basename "$RECEIVE_DIR")" \
    -C "$(dirname "$MANAGEMENT_LOG_DIR")" "./$(basename "$MANAGEMENT_LOG_DIR")"
  tar -tzf "$ARCHIVE"
  (cd "$(dirname "$ARCHIVE")" && sha256sum -- "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256")
  (cd "$(dirname "$ARCHIVE")" && sha256sum -c -- "$(basename "$ARCHIVE").sha256")
)
```

보고에는 실측 17행의 호출 수, 문서 TP/FP/FN·precision/recall/F1, `vs_join_full`, RP/P/R/F1@5·10·20, 첫 True 순위와 그 분모, `test_wall_s`를 정리해주세요. 두 5번의 생략 정답·정렬 기준 대비 추가 누락과 공통 준비 시간, 점수별 `null_scores`, 파싱 실패·잘림·GPU 오류·재개 여부도 함께 적어주세요. 보조 replay 6행은 기준 실험을 명시하고 별도 표에 넣어주세요. 중단·복구 기록의 시간을 완료 실측에 합치지 마세요.
