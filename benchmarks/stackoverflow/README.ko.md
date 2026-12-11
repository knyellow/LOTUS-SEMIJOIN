# Stack Overflow 질문 태그 semi-join

세 벤치마크 전체의 실행은 [통합 서버 AI 요청](../SERVER_AI_ALL_BENCHMARKS.ko.md)에서 시작합니다. 병합된 main의 SHA를 한 번 고정하고 간 → 혈액 → Stack Overflow를 순서대로 실행합니다. 각 묶음의 실측·집계와 GPU 노드 밖 백업을 검증한 뒤 다음 묶음으로 넘어갑니다. 아래는 이 패널의 세부 절차입니다. 통합 실행의 백업은 RUN_ROOT 전체를 대상으로 하며, 패널이 끝나도 감시를 유지하고 최종 종합표·보고서까지 검증한 뒤 종료합니다.

서버에 연결된 AI에게 맡길 때는 [실행 프롬프트](SERVER_AI_PROMPT.ko.md)를 전달합니다.

질문의 실제 태그 중 대상 10개가 하나라도 있으면 정답 양성입니다. 모든 실측에서 같은 질문·후보 태그에 “이 태그가 질문의 핵심 기술이나 주제를 정확히 설명하는가?”라고 묻습니다. 결과는 게시물에 저장된 태그와의 일치도로 해석합니다. 적절한 태그가 게시물에 빠져 있을 수 있습니다.

## 비교 조건

| 번호 | 실험 | 각 타이머에 들어가는 주요 작업 |
| --- | --- | --- |
| 1 | Full Join + Projection | 250질문 × 10태그 판정, 질문 ID 투영, 저장 |
| 2 | 고정 순서 조기 종료 | 원래 태그 순서에서 첫 True까지 판정, 저장 |
| 3 | E5 정렬 + 조기 종료 | 독립 test 점수 생성, 정렬·판정, 저장 |
| 5 (100%) | E5 정렬 + 보수적 pruning | 새 `test_e5_exp5.json` → 100% 임계값 적용·새 LLM 판정·저장 |
| 5 (95%) | E5 정렬 + 95% pruning | 새 `test_e5_exp5_retain_95.json` → 95% 임계값 적용·새 LLM 판정·저장 |

4번은 BioDEX의 BioLORD 조건입니다. Stack Overflow에서는 **1→2→3→5(100%)→5(95%), 총 5회 실측**합니다. 첫 5번 test 전에 validation 점수를 한 번 생성하고, 양성 100%를 남기는 `conservative`와 최소 95%를 남기는 `retain_95`를 `thresholds.json`에 함께 확정합니다. 100%와 95%는 validation 기준이며 test의 양성 보존율과 최종 recall은 실행 결과에서 확인합니다.

**Replay는 두 실측 뒤에 읽는 보조 분석입니다.** 3번의 점수와 판정을 고정한 뒤 임계값별로 질문을 생략합니다. 이로써 생략 규칙만 바꿨을 때의 선택 결과와 모의 호출 수를 비교할 수 있습니다. 새 LLM 요청은 0회이고 실제 실행시간은 미측정입니다. 과거 자료에는 5번 보수적 실측만 있으며, 새 실행에서는 두 정책을 각각 실제로 판정하고 시간을 잽니다.

## 실제 입력과 정답

**제목 → 빈 줄 → 가시 본문과 코드** 순으로 결합합니다. HTML 태그·속성·script/style 내용은 제거하고, 코드 블록 내부의 들여쓰기와 화면에 표시되는 텍스트를 보존합니다. 결합한 문자열의 앞 8,000자를 LLM과 E5에 공통으로 줍니다. 답변·댓글·기존 태그 목록은 입력에서 제외하며, 후보 태그 한 개만 LLM 질문에 붙습니다. E5는 질문을 겹치지 않는 최대 128토큰 조각으로 분할하고 태그별 조각 cosine의 최댓값을 사용합니다. 128토큰 한도를 판정할 때는 E5 tokenizer와 `passage:` 접두어를 포함합니다.

SemJoin 공개 자료의 고정 리비전에서 원본 질문·태그를 읽습니다. 공개 표본 250개는 모두 양성이므로 재현 확인에 사용하고, 실측 표본을 뽑을 때는 사례 검토 질문과 함께 제외합니다. 동일한 정규화 질문은 한 번만 남깁니다. 명시된 seed와 질문 ID의 SHA-256으로 정렬한 첫 500개가 validation, 다음 250개가 test입니다. 두 분할에 공통 질문 ID와 동일 정규화 문자열은 각각 0개입니다. [SemJoin 논문](https://vldb.org/2026/Workshops/VLDB-Workshops-2026/NOVAS/NOVAS26_18.pdf) · [고정 리비전 원자료](https://github.com/Kronk12/CS-541-Semantic-Join-Exploration/tree/d16b468846326baf2b325ffca735dd0d0f37bde3/data)

| 범위 | 양성 / 전체 | 제목·본문 전체가 8,000자 안에 포함 | 최대 길이 |
| --- | ---: | ---: | ---: |
| 원자료 | 1,785 / 5,000 | 4,956 / 5,000 | 26,543자 |
| Validation | 159 / 500 | 495 / 500 | 26,005자 |
| Test | 91 / 250 | 250 / 250 | 7,171자 |

Validation에서 잘린 5개도 양쪽 입력 범위는 같습니다. Test에 `multithreading` 골드 사례가 0개라 태그별 성능보다 질문 단위 결과를 비교합니다. 원자료·실험 입력·질문별 검증 CSV의 SHA를 기록합니다. 원문 텍스트는 저장소 밖에 둡니다. 질문을 외부에 인용할 때는 질문 ID로 출처 페이지와 적용 라이선스를 확인합니다. [검증 요약](input_evidence.json) · [Stack Overflow 기여 라이선스](https://stackoverflow.com/help/licensing)

## 서버 실행

간 패널 실측과 같은 **Llama 3.1 70B Instruct Q4_K_M**, llama.cpp b13004, V100-SXM2 16GB 4장, 8개 슬롯, 65,536 전체 context를 사용합니다. LLM temperature 0, 최대 출력 256토큰, 배치·조기 종료 워커 8, 단일 shard, Full Join 10질문 청크를 유지합니다. 실험 3·5의 E5는 기존 revision·tokenizer를 사용해 `EMBED_GPU_UUID`로 고정한 GPU 한 장에서 계산합니다. 기존 1·2번과 같이 baseline 실행기의 CPU E5 초기화 비용도 외부 시간에 포함됩니다. 전체 [환경 목록](../biodex/HAEMATOLOGIC_RUNBOOK.ko.md#실행-전-확인)에 맞춘 가상환경에서 저장소를 editable로 설치하고 E5를 캐시에 준비합니다. Stack Overflow 점수는 E5 캐시만 사용합니다.

실험에 사용할 커밋을 깨끗한 별도 체크아웃에 둡니다. 동일 노드에서는 혈액 패널이 완료되고 포트 8080과 GPU가 비어 있을 때 시작합니다. 다른 팀 서비스가 아직 사용 중이면 관리자가 자원을 반환할 때까지 기다리거나 승인된 별도 작업을 사용합니다. 실측 도중에는 같은 체크아웃의 editable 설치를 유지합니다.

전체 작업에 GPU가 4장보다 많이 보이면 **기존 70B에 승인된 4장의 전체 UUID를 쉼표로 연결해 `LLM_GPU_UUIDS`에 지정합니다.** 런처는 이 목록을 70B 자식 프로세스에만 적용합니다. 상위 작업의 `CUDA_VISIBLE_DEVICES`를 유지하고, 임베딩은 별도 할당 카드나 70B가 사용하는 카드 중 하나를 `EMBED_GPU_UUID`로 지정합니다. 상위 작업에 4장만 보이고 기존 서버가 그 4장을 사용한다면 별도 70B 마스크 없이 실행할 수 있습니다.

첫 70B 서버가 GPU에 올라가면 본 타이머 밖에서 고정 태그와 최대 배치의 본문으로 E5 임베딩을 시험합니다. 구간 전환과 점수 생성 직후에는 같은 로컬 PID·리스너·GPU를 대조합니다. 시험 실패·OOM·서버 종료·할당 변경이 감지되면 후속 실험을 중단합니다. 부분 결과와 로그를 먼저 보존하고, GPU 설정 변경·재실행 전 사용자 결정을 받습니다.

```bash
python -m pip install --no-deps -e .
# E5 캐시가 없을 때만, 네트워크에 접근 가능한 준비 단계에서 실행합니다.
export HF_HOME='/absolute/path/to/new_stack_hf_cache'
export HF_HUB_CACHE="$HF_HOME/hub" SENTENCE_TRANSFORMERS_HOME="$HF_HOME/hub"
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE CUDA_VISIBLE_DEVICES='' \
  python benchmarks/biodex/prepare_pinned_cache.py --profile stack
```

고정 E5 리비전과 같은 캐시 변수를 본 실험에도 사용합니다. 이미 검증된 서버 캐시를 쓰는 경우에는 설치 명령만 실행합니다.

저장소 루트에서 공개 자료를 받은 뒤, 깨끗한 커밋을 사용해 실행합니다. 이미 고정 CSV 5개가 있으면 `--download`를 생략할 수 있습니다. 감사와 실험의 출력 폴더는 각각 새로운 경로를 지정합니다.

```bash
python benchmarks/stackoverflow/prepare.py /path/to/stack-source /path/to/input-audit \
  --download --check-reference

export EMBED_GPU_UUID='GPU-...'  # 작업에 배정된 실제 전체 UUID
# 작업에 GPU가 5장 이상 보이면 아래 줄도 승인된 실제 UUID 4장으로 설정합니다.
# export LLM_GPU_UUIDS='GPU-...,GPU-...,GPU-...,GPU-...'
bash benchmarks/stackoverflow/run_suite.sh \
  /path/to/new-stack-results /path/to/llama-server /path/to/model.gguf /path/to/stack-source
```

각 실측은 새 70B 서버, Python 프로세스, 결과 폴더를 씁니다. 1번 체크포인트와 세 test 점수 파일은 각각 자기 실측에만 사용합니다. **주 비교는 `test_wall_s`입니다.** 5번의 공통 validation 준비를 마친 뒤 각 조건의 test 점수 생성부터 생략·LLM 판정·저장까지 따로 잽니다. 3·5번의 외부 시간에는 점수 파일·입력·정답 대조와 각 점수 생성 직후의 70B 상태 확인이 포함됩니다. 공통 준비, 서버 기동·구간 전환·종료 확인, 다운로드·실행 전 원자료 감사, 사후 집계는 test 시간 밖입니다. 같은 서버의 OS 파일 캐시와 부하 변동은 남습니다. 새 BioDEX 두 패널에도 같은 측정 범위를 적용합니다. 개선율은 각 벤치마크의 baseline과 비교합니다.

## 과거 CPU 실측용 부록 · GPU 단독 점수 시간

현재 통합 실행의 17회 실측에는 이 부록을 추가하지 않습니다. 과거 CPU 결과 분석을 별도로 요청받았을 때만 사용합니다.

이 절은 **기존 CPU 실측의 점수 생성 시간과 비교할 때** 사용합니다. 현재 GPU 본 실험의 점수 생성 시간은 본 실험 타이머에 기록됩니다. 보조 측정은 70B 서버가 모두 내려간 상태에서 같은 실험의 `input/input.json`과 고정 E5 캐시로 진행합니다. 할당된 빈 GPU 한 장에서 test 점수를 3번용과 5번용으로 각각 계산하고, 5번의 validation 전체도 계산합니다. 이 단계는 점수 생성과 임계값 보정만 수행합니다.

```bash
export STACK_RESULTS='/absolute/path/to/stack_results'
export GPU_UUID='GPU-...'                         # 작업에 할당된 빈 GPU UUID
export GPU_RESULTS='/absolute/path/to/new_stack_gpu_score_run'
(
  set -euo pipefail
  cd benchmarks  # 저장소 루트에서 시작
  unset PYTHONOPTIMIZE PROMPT
  export STACK_INPUT="$STACK_RESULTS/input/input.json"
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
  test -s "$STACK_INPUT"
  mkdir -- "$GPU_RESULTS"
  nvidia-smi --id="$GPU_UUID" \
    --query-gpu=uuid,name,driver_version,memory.total,memory.free --format=csv > "$GPU_RESULTS/gpu.csv"
  gpu_processes="$(nvidia-smi --id="$GPU_UUID" --query-compute-apps=pid --format=csv,noheader,nounits)"
  if [[ -n "$gpu_processes" ]]; then
    printf '선택한 GPU를 사용하는 프로세스가 있습니다.\n' >&2
    exit 1
  fi
  env CUDA_VISIBLE_DEVICES="$GPU_UUID" python -c \
    'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))' \
    > "$GPU_RESULTS/cuda_check.log" 2>&1

  score_gpu() {
    local split="$1" name="$2"
    shift 2
    /usr/bin/time -f '%e' -o "$GPU_RESULTS/${name}_wall_s.txt" \
      env CUDA_VISIBLE_DEVICES="$GPU_UUID" python -m stackoverflow.semijoin score \
      --model e5 --split "$split" --device cuda:0 "$@" \
      --output "$GPU_RESULTS/$name.json" > "$GPU_RESULTS/$name.log" 2>&1
  }

  score_gpu test test_e5 --n-articles 250
  score_gpu validation validation_e5
  python -m stackoverflow.semijoin calibrate "$GPU_RESULTS/validation_e5.json" \
    --output "$GPU_RESULTS/thresholds.json" > "$GPU_RESULTS/calibration.log" 2>&1
  score_gpu test test_e5_exp5 --n-articles 250
)
```

CPU 본 실험과 GPU 보조 폴더에서 이름이 같은 `test_e5_wall_s.txt`, `validation_e5_wall_s.txt`, `test_e5_exp5_wall_s.txt`를 비교합니다. 이 값은 점수 생성 명령의 시작부터 JSON 저장과 종료까지 잰 시간입니다. JSON의 내부 `embedding_time_s`는 별도로 기록하며, GPU 임계값 보정도 점수 생성 타이머 밖에서 수행합니다.

대응하는 CPU·GPU JSON의 입력·조각 해시, E5 revision·tokenizer, 태그, 질문 ID와 정답을 대조합니다. GPU 파일의 `embedding_device`는 `cuda:0`이어야 합니다. `null_scores`와 최대 점수 차이, `ordering()` 기준으로 태그 순서가 바뀐 질문 수, 두 장치의 보수적 임계값으로 생략한 질문 ID를 기록합니다. 순서와 생략 결과가 같으면 대응하는 test 점수 생성 시간을 대입한 결과를 **추정치**로 표시합니다. 과거 5번의 전체 시간에서 validation 점수 생성과 임계값 보정 시간을 뺀 뒤 test 점수 시간만 교체합니다. 비교 결과와 GPU 폴더를 본 실험 결과와 함께 보관합니다. 빈 GPU나 CUDA를 사용할 수 없으면 사유와 로그를 보존합니다.

## 결과 확인과 백업

- `completed_experiments.log`에 1→2→3→5→`experiment5_retain_95`가 순서대로 있습니다. `comparison.json`에서 실측 5행과 보조 replay 2행, `missing_experiments=[]`, `missing_pruning_policies=[]`, `not_applicable_experiments=[4]`를 확인합니다. 두 replay의 시간 필드는 `null`입니다.
- `embedding-choice.json`의 전체 GPU 할당과 임베딩 UUID, `server_cuda_visibility.txt`의 70B 마스크, `*_llm_gpu_processes.csv`의 구간별 GPU 기록을 함께 보관합니다.
- `results[].panel_label_topk`은 실제 수락 태그의 RP·P·R·F1@5·10·20입니다. 1·2번의 태그별 `*_join.csv`와 3·5번의 `articles.json`·test 점수 JSON을 보관하면 다시 집계할 수 있습니다. [공통 계산 기준](../biodex/NEGATIVE_PRUNING_RUNBOOK.ko.md#품질-집계)
- 실측의 `test_wall_s`, `lm_calls`, `vs_labels`, `vs_join_full`을 비교합니다. 두 5번은 `threshold_source.policy`로 구분합니다. `preparation_wall_s`는 두 행에 같은 값이 있어도 한 번 잰 공통 준비 시간입니다.
- 1·2·3번 시간은 `experiment{1,2,3}_total_wall_s.txt`, 두 5번 test 시간은 `experiment5_test_wall_s.txt`·`experiment5_retain_95_test_wall_s.txt`에 있습니다. 공통 준비는 `experiment5_preparation_wall_s.txt`에 기록합니다. 실패한 구간의 타이머는 부분 실행 기록으로 보존합니다.
- 5번에서 생략한 정답 양성 수는 `experiment5/summary.json`·`experiment5_retain_95/summary.json`의 `n_positive_pruned`, 정책별 validation 보존율은 `thresholds.json`에서 확인합니다. 생략 규칙으로만 잃은 양성은 3번과 해당 정책의 replay가 선택한 양성 ID를 대조합니다.
- `experiment*_server.log`에서 요청 오류·입력 잘림을, 점수 로그에서 `null_scores`를 확인합니다. 완료 표시가 없거나 실패하면 해당 단계의 로그와 지금까지 나온 결과를 보존합니다. 새로 실측할 때는 새 출력 폴더를 사용합니다.
- 실행 전 GPU 노드와 다른 수신 서버의 백업 경로를 확인합니다. 서버 AI가 런처 밖에서 10분마다 `input/`을 포함한 결과 폴더 전체를 동기화하고, 각 실측 완료·실패·중단 직후에도 즉시 복사합니다. 두 replay와 `comparison.json`까지 최종 동기화한 뒤 백업 작업을 종료합니다. 수신 서버에서 아카이브와 체크섬을 검증해 호스트·절대경로·파일 크기·SHA-256을 전달합니다. 모델 파일·인증 정보는 백업에서 제외합니다. [공통 동기화·검증 절차](../biodex/HAEMATOLOGIC_RUNBOOK.ko.md#결과-백업)
