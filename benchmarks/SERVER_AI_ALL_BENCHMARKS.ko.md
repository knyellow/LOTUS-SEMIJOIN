# 서버 AI 통합 실행 요청 · 간 → 혈액 → Stack Overflow

[PR #9](https://github.com/knyellow/LOTUS-SEMIJOIN/pull/9)의 코드를 고정해 아래 전체 작업을 진행해주세요. **간 6회 → 혈액 6회 → Stack Overflow 5회, 총 17회 실측**입니다. 각 벤치마크의 실행·집계·GPU 노드 밖 백업이 성공한 뒤 다음 벤치마크를 시작해주세요.

## 실행할 실험

| 순서 | 벤치마크 | 실측 순서 | 패널별 문서 |
|---|---|---|---|
| 1 | BioDEX 간 | 1 → 2 → 3 → 4 → 5(100%) → 5(95%) | [실행 절차](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/feat/gpu-semijoin-embedding/benchmarks/biodex/NEGATIVE_PRUNING_RUNBOOK.ko.md) · [패널 프롬프트](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/feat/gpu-semijoin-embedding/benchmarks/biodex/SERVER_AI_EXPERIMENT_PROMPT.ko.md) |
| 2 | BioDEX 혈액 | 1 → 2 → 3 → 4 → 5(100%) → 5(95%) | [실행 절차](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/feat/gpu-semijoin-embedding/benchmarks/biodex/HAEMATOLOGIC_RUNBOOK.ko.md) · [패널 프롬프트](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/feat/gpu-semijoin-embedding/benchmarks/biodex/HAEMATOLOGIC_SERVER_AI_PROMPT.ko.md) |
| 3 | Stack Overflow | 1 → 2 → 3 → 5(100%) → 5(95%) | [실행 절차](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/feat/gpu-semijoin-embedding/benchmarks/stackoverflow/README.ko.md) · [패널 프롬프트](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/feat/gpu-semijoin-embedding/benchmarks/stackoverflow/SERVER_AI_PROMPT.ko.md) |

Stack Overflow에는 4번 BioLORD 조건이 없습니다. 두 5번은 모두 새 70B 판정을 수행합니다. 각 묶음의 실측이 끝나면 런처가 보조 replay 두 개도 생성합니다. 전체 결과는 **실측 17행과 보조 replay 6행**입니다.

[GitHub 원본](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/feat/gpu-semijoin-embedding/benchmarks/SERVER_AI_ALL_BENCHMARKS.ko.md)을 함께 제공합니다. 링크는 문서를 찾는 용도이며, 실행할 때는 아래에서 고정한 `$CHECKOUT/benchmarks/`의 같은 파일을 읽어주세요. 로컬 사본이나 복사한 요청에서도 코드 경로의 기준은 해당 체크아웃입니다.

## 1. PR 코드와 환경 고정

- 관리 서버에서 GPU 노드 접속, 예약 종료 시각, GPU 노드 밖에 있는 수신 서버의 저장 공간과 접근을 먼저 확인해주세요. 실행 중인 서비스가 있으면 소유자와 포트·GPU 반환을 조율해주세요.
- 실험에는 PR #9의 현재 HEAD를 한 번 확인해 고정합니다. 기본 main을 사용하면 PR #9 변경이 빠질 수 있습니다. 깨끗한 별도 체크아웃에서 아래와 같이 PR ref를 받고 전체 SHA를 기록해주세요.
- 이 커밋의 코드·문서·editable 설치를 세 벤치마크가 모두 사용합니다. 실험 도중 pull, checkout, 코드 수정, 환경·모델·배치 변경을 하지 마세요. 변경이 필요하면 로그를 보존하고 사용자 결정을 기다려주세요.

```bash
# GPU 노드에서 준비합니다. 새 체크아웃 경로로 실제 절대경로를 지정하세요.
set -euo pipefail
unset PYTHONOPTIMIZE
CHECKOUT='/absolute/path/to/new-pr9-checkout'
git clone --no-checkout https://github.com/knyellow/LOTUS-SEMIJOIN.git "$CHECKOUT"
cd "$CHECKOUT"
git fetch origin refs/pull/9/head
export EXPERIMENT_SHA
EXPERIMENT_SHA="$(git rev-parse FETCH_HEAD)"
git switch --detach "$EXPERIMENT_SHA"
test -z "$(git status --porcelain)"
printf 'Experiment commit=%s\n' "$EXPERIMENT_SHA"
```

[공통 환경과 고정 캐시 준비](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/feat/gpu-semijoin-embedding/benchmarks/biodex/HAEMATOLOGIC_RUNBOOK.ko.md#실행-전-확인)에 맞춘 Python 환경을 활성화하고 저장소 루트에서 `python -m pip install --no-deps -e .`로 설치해주세요. 같은 사용자·가상환경·캐시를 계속 사용해주세요. BioDEX test·validation, E5·BioLORD 가중치와 tokenizer, Stack Overflow 원자료 CSV 5개를 사전 준비하고 입력 검증을 마쳐주세요. 다운로드·캐시 준비는 test 타이머 밖입니다.

70B 가중치는 `Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf`, SHA-256은 `f775c87029be95fb41df9e2882e6e938b73121c30ffc235ac6b6b880add49aa5`입니다. llama.cpp b13004(`a105b192`) 실행 파일을 사용합니다. 런처가 모델 해시·빌드·환경·입력과 GPU 배정을 검증합니다. 실제 경로를 찾아 사용하고 설정을 바꿔 우회하지 마세요.

## 2. GPU 필수 조건

**같은 GPU 노드에서 70B가 GPU에 올라 있는 동안 E5·BioLORD 인코더도 GPU에서 계산해야 합니다.** 70B를 내리고 임베딩만 계산한 뒤 그 시간을 대입하는 방식은 이번 본 실측 절차에 포함되지 않습니다.

- 70B는 승인된 V100-SXM2-16GB 네 장을 사용합니다. 임베딩에는 배정된 GPU 한 장의 전체 UUID를 `EMBED_GPU_UUID`로 지정하고 세 벤치마크의 test·validation에 동일하게 적용해주세요.
- 네 장만 배정됐으면 그 네 장 중 한 장을 임베딩과 공유할 수 있습니다. 다섯 번째 카드가 필수인 것은 아닙니다. 다섯 장 이상 보이면 70B에 승인된 네 장을 `LLM_GPU_UUIDS`에 쉼표로 연결해주세요. 할당받은 별도 카드도 임베딩에 사용할 수 있습니다.
- 부모 `CUDA_VISIBLE_DEVICES`를 유지해주세요. 런처가 자식별로 70B 네 장과 임베딩 한 장의 가시성을 설정합니다. `EMBED_DEVICE=cuda:0`은 런처가 고정합니다.
- 각 suite의 첫 70B가 기동되면 타이머 밖에서 실제 GPU 임베딩 사전 시험을 합니다. BioDEX는 E5·BioLORD, Stack Overflow는 E5를 시험합니다. 시험 통과 후 점수 프로세스가 GPU 인코딩을 마치고 종료하면 같은 70B 프로세스로 판정합니다. 두 모델의 계산 요청을 동시에 발생시킨다는 뜻은 아닙니다.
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

RUN_ROOT='/absolute/path/to/new-results-parent'
LLAMA_SERVER='/absolute/path/to/llama-server'
MODEL_GGUF='/absolute/path/to/Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf'
STACK_SOURCE='/absolute/path/to/stack-source'

test ! -e "$RUN_ROOT" && test ! -L "$RUN_ROOT"
mkdir -p -- "$(dirname "$RUN_ROOT")"
mkdir -- "$RUN_ROOT"
printf '%s\n' "$EXPERIMENT_SHA" > "$RUN_ROOT/experiment_commit.txt"
```

아래 간 명령부터 실행하고 완료 검증과 백업 확인을 마쳐주세요.

```bash
bash benchmarks/biodex/run_biodex_suite.sh liver \
  "$RUN_ROOT/liver" "$LLAMA_SERVER" "$MODEL_GGUF"
```

간 실행과 다음 절의 완료 검증·수신 사본 검증이 성공하면 혈액을 실행해주세요.

```bash
bash benchmarks/biodex/run_haematologic_suite.sh \
  "$RUN_ROOT/haematologic" "$LLAMA_SERVER" "$MODEL_GGUF"
```

혈액도 같은 확인을 마친 뒤 Stack Overflow를 실행해주세요.

```bash
bash benchmarks/stackoverflow/run_suite.sh \
  "$RUN_ROOT/stackoverflow" "$LLAMA_SERVER" "$MODEL_GGUF" "$STACK_SOURCE"
```

세 명령을 한 번에 무조건 제출하지 마세요. **각 명령 종료 → 완료 결과 검증 → 즉시 백업·사본 검증 → 포트 8080과 GPU 반환 확인 → 다음 명령** 순서를 지켜주세요. 실패 뒤 다음 줄이 실행되지 않도록 실패를 전파하는 작업 세션을 사용해주세요. 백업 감시는 실험 프로세스와 별도로 유지해주세요.

각 실측은 같은 설정의 새 70B 서버·Python 프로세스·독립 출력과 체크포인트를 사용합니다. 3번·4번과 두 5번은 자기 test 점수도 새로 계산합니다. 파일·모델 다운로드 캐시는 사전 준비해 공유하며, OS 파일 캐시까지 초기화하는 측정은 아닙니다.

5번은 validation 점수를 한 번 생성해 양성 100%를 남기는 `conservative`와 최소 95%를 남기는 `retain_95`를 `thresholds.json`에 함께 고정합니다. 두 정책은 같은 보정 파일을 사용하고, 각자 새 test 점수와 새 70B 판정으로 독립 실측합니다. Test 결과를 보고 임계값을 다시 고르지 마세요.

주 시간 비교는 **`test_wall_s`**입니다. 5번 validation·임계값 준비는 두 test 타이머 밖의 `preparation_wall_s`로 한 번 기록합니다. 70B 서버 기동·사전 시험·다운로드·종료·replay·최종 집계는 test 타이머 밖입니다. Test 점수 생성 명령의 모델 로딩·인코딩·점수 계산·저장, 그 명령 직후의 입력·장치·점수 검증과 70B 상태 확인, 이어지는 LLM 판정·결과 저장을 포함합니다. 점수 명령 자체의 외부 타이머보다 전체 test 타이머의 범위가 넓습니다. [BioDEX 시간 파일](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/feat/gpu-semijoin-embedding/benchmarks/biodex/NEGATIVE_PRUNING_RUNBOOK.ko.md#한-번에-실행) · [Stack Overflow 실행과 시간](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/feat/gpu-semijoin-embedding/benchmarks/stackoverflow/README.ko.md#서버-실행)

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

실행 전에 관리 서버에서 GPU 노드와 **다른 수신 서버**의 지속 저장 경로를 확보해주세요. [전체 동기화·아카이브·체크섬 절차](https://github.com/knyellow/LOTUS-SEMIJOIN/blob/feat/gpu-semijoin-embedding/benchmarks/biodex/HAEMATOLOGIC_RUNBOOK.ko.md#결과-백업)를 사용합니다.

- 감시·동기화 대상은 세 suite와 공통 기록을 담은 **`RUN_ROOT` 전체**입니다. 실행 중 **10분마다** 복사하고, 각 `completed_experiments.log`에 실측 완료가 추가될 때와 실패·중단 직후에도 즉시 복사해주세요. 백업 성공·실패 시각을 관리 서버에 남기고 실패한 전송은 재시도해주세요.
- 각 suite가 끝나면 replay와 `comparison.json`까지 최종 동기화하고 원본과 수신 사본을 체크섬 기준으로 대조해주세요. 완료 파일 몇 개만 복사하지 마세요. 백업 확인 후 다음 suite를 시작해주세요.
- 세 suite 전체와 공통 환경·고정 커밋 기록, 진행·실패 로그, 원자료 검증 기록을 보존해주세요. 실험별 서버 명령·가중치 해시·GPU 증거·점수 JSON·보정 파일·모든 요약·라벨별 CSV·선택 CSV·articles·진행 JSONL·타이머·두 replay·comparison이 필요합니다. Stack Overflow는 `input/` 전체도 포함해주세요.
- 종합 결과표와 실행 경과 보고서를 `RUN_ROOT`에 파일로 저장한 뒤 마지막 동기화를 수행해주세요. `experiment_commit.txt`와 공통 로그까지 원본·수신 사본을 대조한 다음 백업 감시를 종료해주세요.
- 수신 서버의 최종 사본에서 **`RUN_ROOT` 전체를 한 아카이브**로 압축하고 파일 목록과 SHA-256을 검증해주세요. 세 벤치마크 하위 폴더와 공통 기록이 모두 들어 있어야 합니다. 가중치 파일과 인증 값은 결과 압축에 넣지 마세요. 현재 절차에는 70B 없는 GPU 단독 시간 측정을 추가하지 않습니다.
- 최종 전달은 **전체 아카이브와 체크섬 파일**, 접근 가능한 호스트·절대경로·크기·SHA-256·다운로드 방법입니다. 예약 종료 뒤에도 접근 가능한지 먼저 확인해주세요.

보고에는 실측 17행의 호출 수, 문서 TP/FP/FN·precision/recall/F1, `vs_join_full`, RP/P/R/F1@5·10·20, 첫 True 순위와 그 분모, `test_wall_s`를 정리해주세요. 두 5번의 생략 정답·정렬 기준 대비 추가 누락과 공통 준비 시간, 점수별 `null_scores`, 파싱 실패·잘림·GPU 오류·재개 여부도 함께 적어주세요. 보조 replay 6행은 기준 실험을 명시하고 별도 표에 넣어주세요. 중단·복구 기록의 시간을 완료 실측에 합치지 마세요.
