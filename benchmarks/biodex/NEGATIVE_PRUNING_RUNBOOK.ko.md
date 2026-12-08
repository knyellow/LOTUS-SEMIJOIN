# BioDEX 간 패널 실험 1~5 실행

**1→2→3→4→5를 한 번씩 새로 측정합니다.** 간·혈액 패널은 같은 [BioDEX 실행기](run_biodex_suite.sh)를 사용합니다. 각 실험은 새 70B 프로세스와 독립적인 결과 폴더에서 시작합니다. 주 시간 비교에는 이번 실행의 `test_wall_s`를 사용합니다. [이전 간 패널 실측](HISTORICAL_70B_RESULTS.ko.md)은 출처와 측정 범위를 밝혀 별도로 인용합니다.

서버 AI에게 맡길 때는 같은 커밋의 [실행 프롬프트](SERVER_AI_EXPERIMENT_PROMPT.ko.md)를 전달합니다.

## 실행 전 확인

| 항목 | 고정 조건 |
|---|---|
| BioDEX | test 앞 250편, 간 라벨 10개, 정답 양성 10편. 5번 임계값은 validation 전체 2,886편·정답 양성 136편에서 계산 |
| LLM 입력 | 기존 `paper` 질문, 본문 앞 8,000자, temperature 0, 출력 최대 256토큰, 배치·조기 종료 워커 8. Full Join은 문서 10편씩 단일 shard |
| 70B | 기존 Llama 3.1 70B Instruct Q4_K_M, llama.cpp b13004(`a105b192`), V100-SXM2 16GB 4장. GPU offload 99, 총 context 65,536, 슬롯 8개, Flash Attention, K·V 캐시 q8_0 |
| 점수 | E5·BioLORD의 고정 가중치와 tokenizer. 초록을 공통 최대 128토큰으로 나누고, 각 라벨 점수는 조각 cosine의 최댓값으로 계산 |
| 임계값 | Validation 양성을 모두 남기는 `conservative`를 live로 1회 측정. 양성을 최소 95% 남기는 `retain_95`는 사후 replay로 비교. Test의 실제 양성 보존율은 별도 집계 |

[혈액 패널과 공통인 Python·패키지 버전과 고정 캐시 준비 명령](HAEMATOLOGIC_RUNBOOK.ko.md#실행-전-확인)을 따릅니다. `prepare_pinned_cache.py --profile blood`는 두 BioDEX 패널의 공통 데이터·모델 캐시를 준비합니다. 실측 때와 같은 사용자·캐시를 사용합니다. 깨끗한 체크아웃의 커밋을 고정하고 저장소 루트에서 `python -m pip install --no-deps -e .`로 설치합니다. 런처가 import 경로, 패키지 버전, 원문·논문별 gold 지문, 고정 모델·tokenizer, 70B 가중치 SHA와 빌드 버전을 확인합니다.

런처가 70B를 직접 시작합니다. 작업에 할당된 포트 8080과 GPU를 확보합니다. 기존 서비스가 사용 중이면 관리자에게 반환을 요청하거나 승인된 별도 작업에서 실행합니다. 같은 노드에서 간 → 혈액 → Stack Overflow 순서로 실행하는 경우 각 suite의 종료를 확인합니다.

## 임베딩 GPU 점검

부모 작업의 `CUDA_VISIBLE_DEVICES`를 유지하고 `EMBED_GPU_UUID`에 해당 작업에 배정된 GPU 한 장의 **전체 UUID**를 지정합니다. GPU가 5장 이상 보이면 70B에 승인된 네 장의 전체 UUID를 `LLM_GPU_UUIDS`에 쉼표로 연결해 지정합니다. 마스크는 각 자식 프로세스에만 적용합니다.

첫 70B가 올라가면 런처가 E5와 BioLORD를 각각 실제 간 라벨과 예시 텍스트 조각 64개 분량으로 시험합니다. 배정된 별도 카드나 70B가 사용 중인 카드의 여유 메모리를 이용할 수 있습니다. 시험은 1번 타이머 전에 종료됩니다. 1·2번에서는 후보 점수를 생성하지 않습니다. 3·4·5번은 **70B가 GPU에 상주한 상태에서** 각자 새 GPU 점수를 계산하고, 점수 프로세스가 끝나면 같은 70B가 판정합니다. 5번 validation도 같은 장치로 계산합니다.

장치·할당 점검 실패, CUDA OOM, 70B 종료 또는 GPU 배정 변경 시 후속 실험을 중단합니다. 부분 결과와 로그를 먼저 복사합니다. GPU 설정 변경·재실행 전에는 사용자 결정을 받습니다. CPU 임베딩으로 전환하지 않습니다.

## 한 번에 실행

Linux에서 Bash·GNU time·`setsid`·`ss`·`curl`·`nvidia-smi`가 있는 환경에서 실행합니다. 결과 폴더의 부모만 먼저 만들고, 결과 폴더 자체는 런처가 만듭니다. 기존 70B가 사용한 실행 파일과 GGUF의 실제 경로를 전달합니다.

```bash
export EMBED_GPU_UUID='GPU-...'
# 작업에 GPU가 5장 이상 보이면 승인된 70B UUID 네 장을 지정합니다.
# export LLM_GPU_UUIDS='GPU-...,GPU-...,GPU-...,GPU-...'

R=/absolute/path/to/results/liver_run_01
bash benchmarks/biodex/run_biodex_suite.sh liver "$R" \
  /absolute/path/to/llama-server \
  /absolute/path/to/Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf
```

| 실험 | 타이머 안에서 하는 일 | 외부 시간 원본 |
|---|---|---|
| 1 Full Join + Projection | 250 × 10쌍을 모두 판정, 투영·체크포인트·결과 저장 | `experiment1_total_wall_s.txt` |
| 2 고정 순서 + 조기 종료 | 후보를 기존 순서대로 판정하고 첫 수락에서 멈춤. 새 진행 기록과 결과 저장 | `experiment2_total_wall_s.txt` |
| 3 E5 정렬 + 조기 종료 | 새 `test_e5.json` → 정렬·LLM 판정·저장 | `experiment3_workflow/total_wall_s.txt` |
| 4 BioLORD 정렬 + 조기 종료 | 새 `test_biolord.json` → 정렬·LLM 판정·저장 | `experiment4_workflow/total_wall_s.txt` |
| 5 BioLORD + pruning | 준비는 `validation_biolord.json`과 두 threshold 저장. Test는 새 `test_biolord_exp5.json` → 보수적 pruning·LLM 판정·저장 | `experiment5_conservative_workflow/preparation_wall_s.txt` · `test_wall_s.txt` |

새 2번은 1번의 체크포인트·판정·KV 캐시를 읽지 않습니다. 1·2번 타이머에는 기존 baseline의 CPU E5 초기화가 포함됩니다. 초기화된 E5로 점수를 계산하는 단계는 없습니다. 3~5번 타이머에는 필요한 점수 생성·입력과 장치 검증·점수 생성 직후의 70B 확인이 들어갑니다. 서버 기동·GPU 시험·사전 연결 점검·구간 경계 검사·다운로드·사후 replay와 집계는 타이머 밖입니다. 파일 캐시가 공유되므로 디스크 캐시나 온도까지 초기화하는 측정은 아닙니다.

## 품질 집계

1·2번 요약은 `experiment1/llama3.1-70b/n=250/summary_full.json`과 `experiment2/llama3.1-70b/n=250/summary_early.json`입니다. 각 요약 옆의 `*_join.csv`에는 수락한 라벨, `*_semi.csv`에는 선택한 논문 ID가 있습니다. 실행기는 서버를 모두 종료한 뒤 새 4번 판정을 이용해 두 정책을 replay하고, **5 live + 2 replay**를 `comparison.json`에 집계합니다. 각 live에는 자기 원본 점수를 연결하며 두 replay는 `test_biolord.json`과 4번 판정을 사용합니다. 새 보고서는 `missing_experiments=[]`로 끝나야 합니다.

| 지표 | 읽을 위치·기준 |
|---|---|
| 문서 선택 | `results[].n_selected`, `results[].vs_labels`의 TP·FP·FN·precision·recall·F1. 논문에 패널 정답 라벨이 하나라도 있으면 양성 |
| Full Join 일치도 | `results[].vs_join_full`. 새 1번의 선택 논문 집합과 비교 |
| LLM 호출 | `results[].lm_calls`. 논문–라벨 논리적 판정 수. Replay는 저장한 판정을 재생한 모의 비용 |
| 라벨 RP·P·R·F1@5·10·20 | `results[].panel_label_topk`. 패널 양성별 상위 K 수락 라벨의 정답 수로 계산. Precision 분모는 K, recall 분모는 해당 문서의 패널 정답 수, RP 분모는 둘 중 작은 값. 문서별 F1을 평균함 |
| Pruning | 5번 `summary.json`의 생략 수·`n_positive_pruned`·`positive_retention`. 4번이 선택했지만 5번이 놓친 정답 ID도 비교. 5번이 새로 찾은 정답은 별도로 기록 |

1번의 수락 라벨은 고정 후보 순서로 놓습니다. 2~5번은 첫 수락 라벨 하나를 사용합니다. 수락 없는 양성은 라벨 지표에서 0점입니다. 후보는 10개이므로 @10·@20의 RP와 recall은 같지만 precision과 F1은 달라질 수 있습니다. [LOTUS BioDEX 다중 라벨 실험](https://www.vldb.org/pvldb/vol18/p4171-patel.pdf#page=9)

4·5번의 점수는 독립적으로 계산합니다. 집계는 `embedding_time_s`를 제외한 두 값이 동일한지 확인합니다. 다르면 원본을 보관하고 점수 차이·정렬·gate 결정을 확인합니다. 허용 오차를 임의로 추가하거나 5번 파일을 4번 파일로 바꾸지 않습니다.

과거 보관본은 요약·라벨 CSV·선택 CSV를 함께 보존합니다. 별도 품질 집계에서 기존 `report`의 `--baseline-summary`에 요약을 전달하고 `--timing-root`를 생략합니다. 새 실측과 과거의 1·2번을 한 타이밍 보고서에 넣지 않습니다. [집계 코드](semijoin_pruning.py) · [과거 실행 기록](HISTORICAL_70B_RESULTS.ko.md)

## 시간과 순위 확인

- **주 시간은 `test_wall_s`**입니다. 새 1~5번의 동일 실행 묶음에서 비교합니다. 5번 `preparation_wall_s`와 test 시간의 합이 `first_use_wall_s`이며 `total_wall_s`와 같습니다. Replay 시간은 `null`입니다.
- `completed_experiments.log`의 1→2→3→4→5와 3~5번 workflow의 `status.json`이 모두 완료인지 확인합니다. 하위 score·calibrate·run 시간과 내부 `embedding_time_s`는 세부 분석용입니다.
- **첫 수락 순위**는 2번의 `early_stop_progress.jsonl`, 3~5번의 `articles.json`에서 `matched`가 있는 문서의 `lm_calls`를 사용합니다. 순서끼리 비교할 때 같은 문서 ID와 표본 수를 사용합니다. 1번의 고정 순서 첫 수락 위치는 수락 라벨 CSV에서 계산한 가상 순위입니다. `first_gold_witness_rank`는 정답 라벨의 순위입니다.
- 70B 프로세스와 GPU 증거, 네 점수 로그의 `null_scores=`, 각 실행 로그의 `defaulting to True`·`was truncated by the max_tokens limit` 건수를 확인합니다. 읽을 수 있는 전체 로그에 해당 문구가 없으면 0건, 빠진 구간은 미확인으로 표시합니다.

## 중단 시 재개

자동 런처는 자신이 시작한 70B와 실행 프로세스를 정리합니다. 종료됐는지 확인하고 로그·상태·부분 타이머를 백업합니다. 중단된 결과의 경과시간을 완료값으로 사용하지 않습니다. 사용자와 재실행을 정한 경우 동일한 조건으로 **새 결과 폴더**에서 시작합니다. 부분 복구 기록을 분석할 경우 실측과 분리해 `--timing-root` 없이 별도 품질 보고서를 만듭니다.

## 결과 백업

각 실험 완료 또는 중단 시점과 장시간 실행 중에 `R`을 지속 저장소로 동기화합니다. 전체 실행이 종료되면 아카이브와 체크섬을 만들고, 다른 호스트에서 읽을 수 있는지 확인합니다. 새 1·2번의 요약·라벨별 CSV·선택 CSV와 생성된 진행 기록, 네 점수 JSON, 3~5번 결과, 두 replay, comparison, 모든 타이머·상태·서버 로그·GPU 근거·환경 기록을 보존합니다. 인증 값과 모델 가중치 파일은 결과 묶음에서 제외합니다. [공통 압축·체크섬 명령](HAEMATOLOGIC_RUNBOOK.ko.md#결과-백업)
