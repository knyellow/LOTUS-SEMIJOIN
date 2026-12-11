# BioDEX 혈액 패널 실험 1~5 실행

세 벤치마크 전체의 실행은 [통합 서버 AI 요청](../SERVER_AI_ALL_BENCHMARKS.ko.md)에서 시작합니다. 병합된 main의 SHA를 한 번 고정하고 간 → 혈액 → Stack Overflow를 순서대로 실행합니다. 각 묶음의 실측·집계와 GPU 노드 밖 백업을 검증한 뒤 다음 묶음으로 넘어갑니다. 아래는 이 패널의 세부 절차입니다. 통합 실행의 백업은 RUN_ROOT 전체를 대상으로 하며, 패널이 끝나도 감시를 유지하고 최종 종합표·보고서까지 검증한 뒤 종료합니다.

간 패널 실측과 같은 논문·질문·모델을 사용하고, 대상 라벨만 BioDEX 혈액 관련 반응 10개로 바꿉니다. 실행 순서는 **1→2→3→4→5(100%)→5(95%), 총 6회 실측**입니다. 각 실측 전에 같은 설정으로 새 70B 프로세스를 띄우고, 해당 실측이 끝나면 종료합니다.

서버에 연결된 AI에게 작업을 맡길 때는 [실행 프롬프트](HAEMATOLOGIC_SERVER_AI_PROMPT.ko.md)를 전달합니다.

## 실행 전 확인

| 항목 | 고정 조건 |
| --- | --- |
| 논문 | BioDEX test 앞 250편을 1~5번에 사용합니다. 5번 임계값은 전체 validation 2,886편에서 정합니다. 혈액 패널 정답 양성은 각각 32편과 343편입니다. |
| 질문과 출력 | 기존 `paper` 질문, `fulltext_processed[:8000]`, temperature 0, max output 256. LLM 배치와 조기 종료 워커는 각각 8, Full Join은 논문 10편씩 단일 shard로 처리합니다. |
| LLM | 같은 노드의 **Llama 3.1 70B Instruct Q4_K_M**, llama.cpp b13004(`a105b192`), GPU offload 99, 총 context 65,536, 슬롯 8개, Flash Attention, K·V 캐시 q8_0. 런처가 모델 SHA와 빌드 버전을 검사합니다. |
| Proxy | 실험 3의 E5와 4·5의 BioLORD 임베딩은 `EMBED_GPU_UUID`로 고정한 GPU 한 장에서 계산합니다. 이전과 같은 tokenizer와 겹치지 않는 공통 최대 128토큰 초록 조각을 사용하며, 라벨마다 조각 cosine의 최댓값을 사용합니다. |
| Pruning | 혈액 패널 validation에서 양성 100%를 남기는 `conservative`와 최소 95%를 남기는 `retain_95`를 함께 확정합니다. 두 임계값을 같은 test에서 각각 실측합니다. |

기존 실측 환경은 Python 3.11.18, PyTorch 2.9.1+cu128, sentence-transformers 3.4.1, transformers 4.57.1, tokenizers 0.22.1, datasets 5.0.1, huggingface-hub 0.36.0, pyarrow 21.0.0, numpy 1.26.4, pandas 2.3.3, litellm 1.80.0입니다. 이 환경을 활성화하고 저장소 루트에서 `python -m pip install --no-deps -e .`를 실행합니다. 런처가 설치된 버전과 실제 LOTUS import 경로를 확인합니다.

70B용 V100-SXM2 16GB 4장을 전용으로 할당합니다. 전체 작업에 보이는 GPU가 4장보다 많으면 **기존 70B에 승인된 4장의 전체 UUID를 쉼표로 연결해 `LLM_GPU_UUIDS`에 지정합니다.** 런처는 이 목록을 70B 자식 프로세스에만 적용합니다. 상위 작업의 `CUDA_VISIBLE_DEVICES`는 유지하고 임베딩 GPU는 `EMBED_GPU_UUID`로 독립 지정합니다. 상위 작업에 4장만 보이고 기존 서버가 그 4장을 사용한다면 별도 70B 마스크 없이 실행할 수 있습니다.

런처는 기동 직후 70B PID가 같은 4장에서 GPU 메모리를 쓰는지 확인하고, 구간 전환과 점수 생성 직후에도 같은 로컬 PID·리스너·GPU 목록을 대조합니다. 첫 70B가 GPU에 올라가면 선택한 카드에서 두 임베딩 모델의 대상 라벨과 최대 배치의 본문을 타이머 밖에서 시험합니다. 시험에 통과하면 70B가 쓰는 카드의 여유 메모리나 별도 배정 카드를 사용할 수 있습니다. 시험 실패·OOM·서버 종료·할당 변경이 감지되면 후속 실험을 중단합니다. 결과와 로그를 먼저 보존하고, GPU 설정 변경·재실행 전 사용자 결정을 받습니다.

실험에 사용할 커밋을 깨끗한 별도 체크아웃에 둡니다. BioDEX와 두 임베딩 모델은 실측과 같은 사용자·캐시 경로에 준비합니다. E5는 `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`, BioLORD는 `167aab527b238a50ca65224e6319215d2ff4fc9f`입니다. 런처는 다운로드를 막고 실제 데이터 지문을 확인합니다. 각 점수 생성 후에는 지정된 장치·입력·초록 조각·모델 revision·tokenizer를 검사합니다.

검증을 통과한 기존 캐시를 사용할 수 있습니다. 새로 준비할 때는 가상환경에서 저장소를 설치한 뒤 새 전용 캐시를 지정하고 아래 명령을 실행합니다. 원자료와 모델을 고정 revision에서 준비합니다. 세 벤치마크의 실험에 같은 캐시 변수를 유지합니다. 캐시 준비는 실측 시간 밖입니다. 세 벤치마크가 같은 로컬 포트와 GPU를 사용하므로 전용 노드에서 간 → 혈액 → Stack Overflow 순서로 실행합니다. 실측 도중 동일 가상환경의 editable 설치를 다른 체크아웃으로 바꾸면 안 됩니다.

```bash
export HF_HOME='/absolute/path/to/new_blood_hf_cache'
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export SENTENCE_TRANSFORMERS_HOME="$HF_HOME/hub"
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
env -u HF_HUB_OFFLINE -u HF_DATASETS_OFFLINE -u TRANSFORMERS_OFFLINE CUDA_VISIBLE_DEVICES='' \
  python benchmarks/biodex/prepare_pinned_cache.py --profile blood
```

## 한 번에 실행

Linux에서 변경사항이 커밋된 체크아웃으로 실행합니다. Bash, GNU time, `setsid`, `ss`, `curl`, `nvidia-smi`가 필요합니다. 새 출력 폴더의 부모만 미리 만들고 TCP 포트 8080을 비워 둡니다. 경로 두 개에는 기존 설치된 실행 파일과 실제 GGUF 파일을 지정합니다.

같은 노드에서는 간 패널 suite가 끝나 포트와 GPU를 반환한 뒤 시작합니다. 다른 서비스가 사용 중이면 관리자가 반환하도록 요청하거나 승인된 별도 작업에서 실행합니다. 아래 혈액 패널 명령은 [간 패널과 같은 런처](run_biodex_suite.sh)에 혈액 패널을 지정합니다.

```bash
export EMBED_GPU_UUID='GPU-...'  # 작업에 배정된 실제 전체 UUID
# 작업에 GPU가 5장 이상 보이면 아래 줄도 승인된 실제 UUID 4장으로 설정합니다.
# export LLM_GPU_UUIDS='GPU-...,GPU-...,GPU-...,GPU-...'
bash benchmarks/biodex/run_haematologic_suite.sh \
  /path/to/results/haematologic_run_01 \
  /path/to/llama-server \
  /path/to/Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf
```

| 실험 | 각 타이머 안에서 하는 일 | 외부 시간 파일 |
| --- | --- | --- |
| 1. Full Join + Projection | 250편 × 10라벨 평가, 투영, 체크포인트와 결과 저장 | `experiment1_total_wall_s.txt` |
| 2. 고정 순서 + 조기 종료 | 자기 폴더에서 새 판정·저장. 1번의 체크포인트와 판정을 읽지 않습니다. | `experiment2_total_wall_s.txt` |
| 3. E5 정렬 + 조기 종료 | E5 test 점수 생성 → 새 LLM 판정·저장 | `experiment3_workflow/total_wall_s.txt` |
| 4. BioLORD 정렬 + 조기 종료 | BioLORD test 점수 생성 → 새 LLM 판정·저장 | `experiment4_workflow/total_wall_s.txt` |
| 5번 공통 준비 | BioLORD validation 점수 생성·검증과 두 임계값 저장 | `experiment5_conservative_workflow/preparation_wall_s.txt` |
| 5. BioLORD + 100% pruning | 새 `test_biolord_exp5.json` → 100% 정책 적용·새 LLM 판정·저장 | `experiment5_conservative_workflow/test_wall_s.txt` |
| 5. BioLORD + 95% pruning | 새 `test_biolord_exp5_retain_95.json` → 95% 정책 적용·새 LLM 판정·저장 | `experiment5_retain_95_workflow/test_wall_s.txt` |

**여섯 실측의 `test_wall_s`를 비교합니다.** 5번은 validation에서 두 임계값을 `thresholds.json`에 한 번 저장한 뒤 같은 BioLORD와 같은 GPU에서 정책별 test 점수를 새로 계산합니다. 3~5번의 test 시간에는 점수 검증과 점수 생성 직후 70B 상태 확인도 들어갑니다. 5번 공통 준비, 서버 기동·구간 전환·종료 확인, 최초 다운로드, 실행 전 입력 확인, 사후 replay·집계는 두 test 타이머 밖입니다. 중단되면 집계 전에 결과 폴더를 보존합니다.

각 실행은 별도 프로세스·체크포인트·점수 파일을 사용합니다. 이전 70B의 요청 KV 캐시는 실험 간 공유하지 않습니다. 미리 준비한 모델·데이터와 OS 파일 캐시는 공유됩니다. 새 간 패널도 같은 절차로 측정합니다. 패널별 개선율은 각 패널 안에서 비교합니다. 패널 간 절대 시간에는 반응 라벨과 판정 결과 차이도 반영됩니다. [간 패널의 이전 측정](HISTORICAL_70B_RESULTS.ko.md)

`comparison.json`에서 실측 6개와 보조 replay 2개, `missing_experiments=[]`, `missing_pruning_policies=[]`를 확인합니다. `completed_experiments.log`에는 `experiment5 completed`와 `experiment5_retain_95 completed`가 모두 있어야 합니다. 실측은 `lm_calls`, `vs_labels`, `vs_join_full`, `test_wall_s`를 보고, 5번은 `threshold_source.policy`로 두 행을 구분합니다. `preparation_wall_s`는 공통 준비를 한 번 잰 값입니다. 두 행에 같은 값이 있어도 한 번만 셉니다. 정책별 생략 양성은 `experiment5_conservative/summary.json`과 `experiment5_retain_95/summary.json`의 `n_positive_pruned`에서 확인합니다. 실행 로그에서 실패, LLM 로그에서 입력 잘림, 점수 로그에서 `null_scores`를 확인합니다.

Replay는 4번의 저장 판정을 고정한 채 두 임계값을 적용해 생략 효과만 비교합니다. 호출 수는 저장 기록에 근거한 모의 비용이고 시간 필드는 `null`입니다. 실제 정책별 품질과 처리시간은 각각 새로 호출한 두 5번 실측에서 확인합니다.

같은 파일의 `results[].panel_label_topk`에서 후보 라벨 RP·P·R·F1@5·10·20을 읽습니다. 1·2번의 라벨별 `*_join.csv`와 3~5번의 `articles.json`·test 점수 JSON을 보관하면 타이머 밖에서 다시 계산할 수 있습니다. [공통 계산 기준](NEGATIVE_PRUNING_RUNBOOK.ko.md#품질-집계)

## 과거 CPU 실측용 부록 · GPU 단독 점수 시간

현재 통합 실행의 17회 실측에는 이 부록을 추가하지 않습니다. 과거 CPU 결과 분석을 별도로 요청받았을 때만 사용합니다.

이 절은 **기존 CPU 실측의 점수 생성 시간과 비교할 때** 사용합니다. 현재 GPU 본 실험의 점수 생성 시간은 본 실험 타이머에 기록됩니다. 보조 측정은 70B 서버가 모두 내려간 상태에서, 같은 작업에 할당된 빈 GPU 한 장으로 진행합니다. 네 점수 계산에 같은 UUID를 사용합니다.

같은 체크아웃, Python 환경, BioDEX 입력, 혈액 라벨, 모델 캐시를 사용합니다. GPU에서 test 점수도 4번용과 5번용을 따로 계산합니다. 아래 명령은 점수만 생성하며, 70B를 다시 띄우거나 LLM 판정을 호출하지 않습니다.

```bash
export GPU_UUID='GPU-...'                         # 작업에 할당된 빈 GPU UUID
export GPU_RESULTS='/absolute/path/to/new_gpu_score_run'
(
  set -euo pipefail
  cd benchmarks/biodex  # 저장소 루트에서 시작, 종료 후 원래 위치 유지
  export REACTION_SET=haematologic PROMPT=paper HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
  mkdir -- "$GPU_RESULTS"
  nvidia-smi --id="$GPU_UUID" \
    --query-gpu=uuid,name,driver_version,memory.total,memory.free --format=csv > "$GPU_RESULTS/gpu.csv"
  nvidia-smi > "$GPU_RESULTS/nvidia-smi.txt"
  gpu_processes="$(nvidia-smi --id="$GPU_UUID" --query-compute-apps=pid --format=csv,noheader,nounits)"
  if [[ -n "$gpu_processes" ]]; then
    printf '선택한 GPU를 사용하는 프로세스가 있습니다.\n' >&2
    exit 1
  fi
  env CUDA_VISIBLE_DEVICES="$GPU_UUID" python -c \
    'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))' \
    > "$GPU_RESULTS/cuda_check.log" 2>&1

  score_gpu() {
    local model="$1" split="$2" name="$3"
    shift 3
    /usr/bin/time -f '%e' -o "$GPU_RESULTS/${name}_wall_s.txt" \
      env CUDA_VISIBLE_DEVICES="$GPU_UUID" python semijoin_pruning.py score \
      --model "$model" --split "$split" --device cuda:0 "$@" \
      --output "$GPU_RESULTS/$name.json" > "$GPU_RESULTS/$name.log" 2>&1
  }
  score_gpu e5 test test_e5 --n-articles 250
  score_gpu biolord test test_biolord --n-articles 250
  score_gpu biolord validation validation_biolord
  python semijoin_pruning.py calibrate "$GPU_RESULTS/validation_biolord.json" \
    --output "$GPU_RESULTS/thresholds.json" > "$GPU_RESULTS/calibration.log" 2>&1
  score_gpu biolord test test_biolord_exp5 --n-articles 250
)
```

| 점수 생성 단계 | CPU 본 실험 파일 | GPU 별도 측정 파일 |
| --- | --- | --- |
| 3번 E5 test 250편 | `test_e5_score_wall_s.txt` | `test_e5_wall_s.txt` |
| 4번 BioLORD test 250편 | `test_biolord_score_wall_s.txt` | `test_biolord_wall_s.txt` |
| 5번 BioLORD validation 2,886편 | `validation_biolord_wall_s.txt` | `validation_biolord_wall_s.txt` |
| 5번 BioLORD test 250편 | `test_biolord_exp5_score_wall_s.txt` | `test_biolord_exp5_wall_s.txt` |

주 비교 지표는 각 `score` 명령의 **외부 경과시간**입니다. 데이터 읽기, 모델 로딩, 초록 분할, 임베딩, 유사도 계산, JSON 저장을 포함합니다. JSON의 `embedding_time_s`도 따로 남기되, CPU 외부 타이머와 GPU 내부 타이머를 섞지 않습니다. GPU 데이터로 다시 계산하는 임계값은 아래 점검에 사용하고, 보정은 GPU 점수 생성 시간과 분리합니다.

1. 대응하는 CPU·GPU 점수 JSON에서 입력·조각 해시, 라벨, 모델·tokenizer, 논문별 ID·gold가 일치하는지 확인합니다. `null_scores`와 유효 점수의 최대 절대 차이도 기록합니다.
2. 기존 `ordering()`으로 test 논문별 평가 순서가 달라진 수를 기록합니다. 5번은 각 장치의 validation에서 정한 임계값을 적용하고, 각 정책에서 생략 논문 ID와 생략된 정답 양성 수를 비교합니다.
3. 순서와 생략 결정이 같으면 대응하는 CPU test 점수 시간을 GPU test 점수 시간으로 바꾼 값을 **추정치**로 표시할 수 있습니다. 5번의 오래된 전체 시간에서 validation 점수 생성과 임계값 보정을 빼고 대입합니다. GPU 보조 시간은 70B가 없는 상태의 점수 생성 시간입니다. 순서나 생략 결정이 달라졌다면 점수 생성 시간과 달라진 건수를 보고합니다. 장치 자체의 속도 차이가 주 결론이라면 70B를 내린 같은 환경에서 CPU 점수 생성도 짝지어 잽니다.

GPU UUID·장치 로그·네 점수 JSON·타이머·보정 파일·비교 결과를 본 실험 폴더와 함께 백업합니다.

## 결과 백업

세 벤치마크에 공통으로 적용합니다. 실행 전에 GPU 노드와 **다른 수신 서버**에 예약 종료 후에도 읽을 수 있는 경로를 확보합니다. 백업은 서버 AI가 런처 밖에서 관리합니다.

**세 벤치마크 통합 실행에서는** 아래 `RUN_DIR`를 전체 `RUN_ROOT`로 지정하고 수신 경로 하나에 세 패널과 공통 기록을 함께 복사합니다. 각 suite 완료 후에도 감시를 유지하며, 마지막 종합표·보고서까지 저장·동기화하고 사본을 검증한 뒤 감시를 종료합니다. 최종 아카이브에도 `RUN_ROOT` 전체를 담습니다. 아래의 패널별 목적지와 종료 시점은 해당 패널을 단독으로 실행할 때의 예시입니다.

1. 결과 폴더가 생기면 동기화를 시작하고, 실행 중 **10분마다 폴더 전체**를 복사합니다. `completed_experiments.log`에 실측 완료가 추가되거나 런처가 실패·중단되면 다음 주기를 기다리지 않고 즉시 복사합니다.
2. 수신 서버에 각 전송의 시각·성공 여부를 기록합니다. 실패한 전송은 재시도하고 해결되지 않으면 사용자에게 알립니다. 아래는 수신 서버에서 실행하는 한 번의 복사 예시입니다. 각 벤치마크에는 별도 목적지를 씁니다.
3. 정상 종료 시에는 두 replay와 `comparison.json`까지 생성된 뒤 마지막으로 동기화합니다. 중단 시에는 남아 있는 상태·점수·서버 로그까지 복사합니다. 마지막 전송을 확인한 후 주기적 복사를 종료합니다.

```bash
# 수신 서버에서 실행. 원본·목적지는 해당 실행 전용 폴더의 절대경로로 지정합니다.
: "${GPU_HOST:?GPU 노드 SSH 접속 이름}" "${RUN_DIR:?GPU 노드 결과 폴더}" "${RECEIVE_DIR:?수신 서버 백업 폴더}"
mkdir -p -- "$RECEIVE_DIR"
rsync -a -s --no-owner --no-group -- "$GPU_HOST:$RUN_DIR/" "$RECEIVE_DIR/"
```

원본 쓰기가 끝나면 아래 **모의 비교**를 실행합니다. 원본의 파일 내용이 다르거나 수신 쪽에만 임시 파일이 남아 있으면 목록에 나타납니다. 종료 코드가 0이고 목록이 비어 있어야 최종 사본으로 사용합니다. 차이가 남으면 새 빈 수신 폴더에 전체를 복사하고 다시 대조합니다.

```bash
rsync -acis --no-owner --no-group --dry-run --delete -- "$GPU_HOST:$RUN_DIR/" "$RECEIVE_DIR/"
```

전체 GPU 할당과 임베딩 UUID는 `embedding-choice.json`, 70B 마스크는 `server_cuda_visibility.txt`, 구간별 70B 프로세스 기록은 `*_llm_gpu_processes.csv`에 남습니다. GPU 오류로 중단되면 이 파일과 실패 로그·부분 결과를 집계 전에 복사하고 체크섬을 확인합니다.

최종 동기화한 **수신 서버의 사본**에서 아래 명령으로 아카이브와 체크섬을 만들고 검증합니다. 아카이브는 복사한 결과 폴더 바깥에 저장합니다. 과거 CPU 실측을 위한 GPU 보조 측정 폴더가 별도로 있다면 따로 보관합니다. 가중치 파일이나 인증 정보는 아카이브에 추가하지 않습니다.

완료본에는 1·2번의 라벨별 `*_join.csv`, 각 proxy 실측의 `articles.json`과 test 점수 JSON, 두 5번 결과 폴더, 공통 validation 점수와 `thresholds.json`, replay·비교 결과, 서버·실험 로그와 타이머가 있어야 합니다. 다운로드에 사용할 호스트에서 아카이브와 체크섬 파일을 읽을 수 있는지 예약 종료 전에 확인합니다. 전달할 때는 접근 가능한 호스트와 두 파일의 절대경로, 파일 크기·SHA-256, 실제 다운로드 방법을 함께 적습니다.

```bash
(
  set -euo pipefail
  RUN_DIR='/absolute/path/to/received_result_folder'
  BACKUP_DIR='/absolute/path/to/persistent_backup'
  archive="$(basename "$RUN_DIR").tar.gz"
  cd "$BACKUP_DIR"
  test ! -e "$archive" && test ! -L "$archive" &&
    test ! -e "$archive.sha256" && test ! -L "$archive.sha256" || exit 1
  tar -czf "$archive" -C "$(dirname "$RUN_DIR")" -- "$(basename "$RUN_DIR")"
  tar -tzf "$archive"
  sha256sum -- "$archive" > "$archive.sha256"
  sha256sum -c -- "$archive.sha256"
)
```

## 초록 포함 여부 재현

고정된 BioDEX 리비전 `01a5dacdabd144a120af04931a11a99febd48432`의 각 parquet SHA를 검증했습니다. 초록 원문이 `fulltext_processed[:8000]`의 연속 부분 문자열인지 검사했습니다. 공백·대소문자 정규화 없이 검사했고 빈 초록은 세 split 모두 0편입니다.

| 범위 | 초록 전체 포함 | 가장 늦게 끝난 초록 위치 |
| --- | ---: | ---: |
| Test 전체 | 4,249 / 4,249 | 4,339자 |
| Validation 전체 | 2,886 / 2,886 | 5,270자 |
| Train 전체 | 11,543 / 11,543 | 4,746자 |

Test 앞 250편도 250/250편입니다. Proxy에 넣은 초록은 실험 논문의 LLM 본문에도 들어 있습니다. 약물 부작용 판정에 필요한 모든 근거가 앞 8,000자 안에 있는지까지는 별도 확인이 필요합니다. Train은 포함 여부 확인용이며 실험 1~5는 사용하지 않습니다.

```bash
(
  set -e
  for split in test validation train; do
    python benchmarks/biodex/audit_abstract_containment.py --split "$split" \
      --output-dir "/path/to/audit/$split" --check-reference
  done
)
```

세 분할 모두 요약과 논문별 CSV의 SHA를 비교하며 test는 기존 PR의 CSV 행도 직접 비교합니다. 미리 받은 parquet를 사용하려면 `--parquet PATH`를 지정합니다. Train은 파일명 순서대로 두 번 지정합니다. [검증 기록](evidence/abstract_containment/)
