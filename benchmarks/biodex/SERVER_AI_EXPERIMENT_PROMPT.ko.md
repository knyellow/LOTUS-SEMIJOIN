# 서버 AI에게 전달할 실험 실행 요청

[서버 GPU 임베딩 시간 측정](GPU_EMBEDDING_TIMING.ko.md)은 별도 보조 실험입니다.

PR과 문서를 읽고 사전 점검 → 3번 → 4번 → 5번 → 결과 검증 → 지속 저장소 백업까지 진행해주세요. 실행 중인 작업은 끝까지 추적하고, 실제로 진행을 막는 문제가 있을 때만 보고해주세요.

## 읽을 자료와 기준 코드

- 저장소: https://github.com/knyellow/LOTUS-SEMIJOIN
- 현재 GPU 실행·시간 측정 변경은 [PR #9](https://github.com/knyellow/LOTUS-SEMIJOIN/pull/9), 기존 실험 설계는 [PR #1](https://github.com/knyellow/LOTUS-SEMIJOIN/pull/1)을 읽으세요.
- 사용할 커밋은 **전달받은 서버 AI 실행 프롬프트 링크가 가리키는 커밋**입니다. 브랜치 링크라면 준비를 시작할 때 전체 커밋 SHA를 확인해 고정하세요.
- 같은 커밋의 [서버 실행 절차](NEGATIVE_PRUNING_RUNBOOK.ko.md), [코드·설계·지표 설명](NEGATIVE_PRUNING_GUIDE.ko.md), [기존 70B 기록](HISTORICAL_70B_RESULTS.ko.md)을 읽으세요.

먼저 `git status --short`로 기존 작업을 확인하고 보존하세요. 고정한 SHA의 깨끗한 체크아웃에서 `git rev-parse HEAD`와 작업 폴더 상태를 확인한 뒤 Runbook의 설치와 점검을 진행하세요. 기준 커밋과 패키지를 기록하고 세 실측에 같은 코드를 사용하세요.

## 고정할 조건

| 항목 | 조건 |
|---|---|
| 과거 1·2번 | 새 실측 범위는 3~5번입니다. 12월 5일 보관본이 있으면 품질을 별도로 집계할 수 있습니다. 11월 보고서와 12월 보관본의 수치를 섞지 마세요. |
| LLM | 기존 Llama-3.1-70B-Instruct Q4_K_M GPU 서비스. 실제 모델 ID·가중치·접속 주소·시작 설정을 확인합니다. |
| 판정 | test 앞 250편, liver 라벨 10개와 순서, `PROMPT=paper`, 본문 앞 8,000자, temperature 0, 최대 출력 256토큰, batch·worker 8 |
| Proxy | 전체 abstract, 공통 128토큰 이내 조각, 겹침 없음, 라벨별 최대 cosine similarity. 가중치·정밀도·정규화 유지 |
| 임베딩 장치 | 배정된 GPU 한 장의 전체 `EMBED_GPU_UUID`를 지정. 두 모델의 CUDA 시험을 통과한 뒤 네 score 계산에 같은 물리 UUID 사용 |
| 5번 정책 | Validation 양성 100% 보존 conservative 주 조건, 최소 95% retain_95 보조 조건. live는 conservative만 한 번 |

70B GPU 배정·서버·캐시 절차를 임베딩 때문에 바꾸지 마세요. 중지돼 있으면 기존 배포의 원래 기동 절차를 따르며, 다른 사람의 서비스를 중단하거나 8B·다른 양자화로 대체하지 마세요. Test 결과를 보고 threshold 규칙이나 정책을 바꾸지 마세요.

## 1. 사전 준비

Runbook의 서버 준비 절을 순서대로 실행하세요. 기존 LOTUS Python 환경을 활성화하고 `PYTHONOPTIMIZE`를 해제하세요. 같은 사용자·캐시에서 고정 리비전의 test·validation 데이터와 두 모델을 준비하세요. 오프라인 사전 검사에서 12월 5일 입력·정답·모델·tokenizer의 지문을 대조한 뒤 실측을 시작하세요. 임계값과 test 점수 파일은 각 실험이 새로 만듭니다.

새 결과 폴더 `R`을 한 번 만들고 기준 커밋·패키지·데이터 fingerprint·서버 설정·GPU·캐시 절차를 기록하세요. `LLM_MODEL`은 확인한 70B 서비스의 `hosted_vllm/<실제 ID>`로 지정하고 8B 코드 기본값에 의존하지 마세요. 배치 8개와 본문·프롬프트·출력을 수용하는 슬롯당 context를 확인하세요. LOTUS 짧은 요청은 연결과 출력 길이 인자를 포함한 요청의 수락·응답만 확인합니다. 서버가 256토큰 상한을 실제로 적용하는지는 설정·버전·로그로 별도 확인하고, 확인되지 않으면 미확인으로 기록하세요.

과거 기록의 70B 사용 V100 4장과 새 안내의 설치 V100 8장을 구분하세요. 시스템 RAM 48/96GB를 GPU VRAM으로 해석하지 마세요. 가중치·빌드·데이터 revision·캐시의 과거 동일성을 확인할 수 없다면 미확인으로 기록하고, 과거 대비 속도배수를 확정하지 마세요.

지속 저장소 백업 경로·용량과 노드 예약 시간을 미리 확인하세요. `/tmp`나 예약 종료 시 사라지는 디스크만 백업으로 사용하지 마세요. 유지되는 세션/스케줄러에서 진행하고 연결이 끊기면 기존 작업의 생존 여부를 확인해 중복 제출을 피하세요. 인증 값은 기록·백업하지 마세요.

**CloudLab GPU 노드 하나에서 70B와 벤치마크를 함께 실행**하세요. 기존 Llama 3.1 70B Instruct Q4_K_M, V100 16GB 4장, 빌드·기동 옵션이 Runbook 조건과 맞는지 시작 로그나 배포 기록으로 확인하세요. 확인할 수 없으면 중단하고 사용자에게 물어보세요. API 포트를 실제로 여는 로컬 `llama-server` PID를 `LLM_SERVER_PID`로 지정하고, `127.0.0.1`의 실제 포트가 지정된 `LLM_API_BASE`와 Runbook의 결합 함수를 사용하세요. 가중치·기동 명령과 해당 PID의 GPU UUID·메모리 사용량을 기록하세요. 두 서버의 호스트명과 예약 종료 후에도 접근할 수 있는 백업 위치를 기록하세요.

## 2. 임베딩 GPU 점검

**본 실험은 GPU 전용입니다. 70B를 GPU에 올려둔 상태에서 임베딩도 배정된 GPU에서 실행하세요.** 별도 배정 카드나 70B가 쓰는 카드의 여유 메모리를 사용할 수 있습니다. 임베딩에 사용할 한 장의 전체 UUID를 `EMBED_GPU_UUID`로 지정하세요. 70B를 켜 둔 채 E5와 BioLORD를 각각 별도 프로세스에서 시험하고, 둘 다 통과하면 본 실측을 시작합니다. 각 점수 생성이 끝난 뒤 같은 70B 서버로 LLM 판정을 시작하세요.

장치·UUID·호스트·원래 가시 목록과 시험 로그를 보존하세요. GPU 마스크는 시험과 score 자식 프로세스에 적용합니다. **E5 test 1회, BioLORD test 2회·validation 1회 모두 70B가 GPU에 올라간 상태에서 같은 UUID로 새로 계산**합니다. 점수 JSON의 `embedding_device=cuda:0`, 구간별 `*_llm_gpu_processes.csv`와 완료 상태를 대조하세요. GPU 할당 확인·시험 실패, OOM, 장치 이탈 또는 70B 종료가 감지되면 후속 실험을 중단하세요. 집계 전에 실패 로그와 부분 결과를 지속 저장소에 백업하세요. GPU 배정·배치·모델 설정 변경이나 재실행은 사용자의 결정을 기다리세요. CPU 임베딩으로 전환하지 마세요.

## 3. 독립된 3→4→5 실측

설정 파일과 최초 장치 선택 기록을 준비한 뒤, Runbook의 `benchmarks/biodex` 작업 위치에서 다음을 차례로 실행하세요. 각 명령은 전용 workflow 폴더에 완료 상태와 타이머를 기록합니다. 5번은 준비와 test 시간을 각각 기록합니다. 기존 출력이 있으면 중단합니다.

```bash
bash run_semijoin_experiment.sh 3 "$R"
cat "$R/experiment3_workflow/status.json"
bash run_semijoin_experiment.sh 4 "$R"
cat "$R/experiment4_workflow/status.json"
bash run_semijoin_experiment.sh 5 "$R"
cat "$R/experiment5_conservative_workflow/status.json"
```

| 실험 | 구간별 작업 | 고유 test 점수 |
|---|---|---|
| 3 | E5 test score → 정렬·LLM 조기 종료 | `test_e5.json` |
| 4 | BioLORD test score → 정렬·LLM 조기 종료. **Validation·보정 없음** | `test_biolord.json` |
| 5 | 준비는 BioLORD validation 전체 점수 생성·두 임계값 확정. Test는 **새 BioLORD test 점수 생성**·보수적 pruning·LLM 판정·저장 | `test_biolord_exp5.json` |

100%·95%는 validation 정답 양성 중 LLM 평가 대상으로 남기는 비율입니다. 최종 LLM recall이나 test 보존율의 보장은 아닙니다. Test 정답 양성이 10편인 이번 비교에서는 보존율과 함께 `9/10편`처럼 실제 편수도 보고하세요.

5번은 자체 점수와 판정 기록을 생성합니다. 동일한 BioLORD·GPU와 GPU에 올라 있는 70B 서버를 두 구간 동안 유지합니다. 미리 정한 100%·95% 규칙으로 validation에서 두 임계값을 계산하고, 보수적 임계값을 고정한 뒤 test 타이머를 시작합니다. 두 수치가 같아도 정상입니다.

각 실행의 종료 코드·상태·점수 입력 검사·`summary.json`·`articles.json`을 확인한 뒤 다음으로 진행하세요. 새 LLM test 실측은 3회뿐입니다. 전부 pruning되면 5번 progress가 없어도 정상입니다.

## 4. 실측 후 replay와 공통 집계

세 실측을 마친 뒤 Runbook의 replay와 `report --timing-root "$R"` 명령을 실행합니다. 이 분석은 실측 타이머 밖입니다. 어느 실험이든 기존 점수부터 재개했거나 외부에 보관된 과거 결과를 집계해야 한다면 `--timing-root`를 생략한 별도 품질 보고서를 사용합니다.

- 두 replay는 **원본 4번의 `test_biolord.json` + 완료 `experiment4/` + 5번 `thresholds.json`**을 사용합니다. 보조 retain_95의 별도 live 실행은 하지 마세요.
- **출력 경로 보호:** `calibrate`·`replay` CLI에는 다른 기존 파일을 출력으로 지정했을 때 덮어쓸 수 있는 알려진 제약이 있습니다. Runbook의 고정 파일명과 `fresh` 검사를 유지하고, 각 명령의 실제 출력 경로가 비어 있는지 먼저 확인하세요. 이번 실행에서 코드를 수정하거나 기존 결과를 덮어쓰지 마세요.
- Report는 3번에 `test_e5.json`, 4번에 `test_biolord.json`, **5번에 `test_biolord_exp5.json`**을 짝지어 줍니다. 과거 원본이 없는 1·2번을 가짜 파일로 만들지 마세요.
- 4·5번 독립 점수 파일은 `embedding_time_s`만 달라도 허용하며 나머지는 모두 같아야 합니다. 실제 점수가 조금이라도 다르면 결과를 보존하고 정렬·gate·원인을 보고하세요. 허용 오차를 임의로 추가하거나 파일을 서로 바꿔 검사를 통과시키지 마세요.

## 5. 지표와 시간 검토

| 보고할 값 | 읽을 위치·주의 |
|---|---|
| 논문 단위 품질·선택 수 | `comparison.json`의 `results[].vs_labels` TP/FP/FN/precision/recall/f1, `results[].n_selected` |
| 수락 후보 라벨 RP·P·R·F1@5·10·20 | `comparison.json`의 `results[].panel_label_topk`. Precision은 분모 K 고정, F1은 패널 양성 문서별 점수를 평균합니다. |
| 논리 LLM 비용 | `lm_calls`. HTTP 재시도·토큰 수와 다릅니다. Replay는 모의 비용이며 추가 실제 호출 0회 |
| 순서 효과 | 첫 gold 순위와 첫 LLM 수락 순위를 구분. 미매칭 K회·생략 0회를 순위로 넣지 않으며 LLM 비교는 공통 ID·편수 표시 |
| Pruning 손실 | Live `summary.json` 또는 replay JSON의 `summary`에서 `n_positive_pruned`·`positive_retention`, 공통 `results[].vs_labels`에서 recall·f1을 읽음. 4번만 찾은 정답 수와 live 5번이 새로 찾은 정답 수를 양쪽 `articles`의 선택 gold ID로 각각 계산해 FN 순변화와 구분. Replay/live를 구분 |
| 주 실행시간 | `comparison.json`의 `test_wall_s`. 3·4번은 각 workflow의 `total_wall_s.txt`, 5번은 `experiment5_conservative_workflow/test_wall_s.txt`가 원본 |
| 5번 준비와 최초 사용 비용 | `preparation_wall_s`는 같은 5번 workflow의 `preparation_wall_s.txt`에서 읽음. `first_use_wall_s`는 두 구간 타이머의 합이며 `total_wall_s`와 같음. Replay 시간은 모두 `null` |
| 보조 시간 | 각 score·calibrate·run `*_wall_s.txt`. 내부 `embedding_time_s`·`invocation_time_s`는 범위가 다른 상세 기록 |
| Null 요약 | `test_e5_score.log`, `test_biolord_score.log`, `validation_biolord.log`, `test_biolord_exp5_score.log`의 `null_scores=` 개수·영향 논문 수·qids |
| LLM 응답 진단 | `experiment3.log`, `experiment4.log`, `experiment5_conservative.log`와 별도의 재개 로그에서 `defaulting to True`와 `was truncated by the max_tokens limit`가 나온 줄 수 |

LLM 응답 진단은 타이머 밖에서 **최초·재개 로그별로** 집계하고 각 파일의 절대 경로를 함께 기록하세요. 읽을 수 있는 전체 로그에 문구가 없으면 `0건`, 일부 구간만 남았으면 `남은 구간 N건`, 로그를 읽을 수 없으면 `미확인`, 실행하지 않았으면 `미실행`으로 표시하세요. 잘림과 파싱 실패는 한 응답에서 함께 발생할 수 있으므로 합산하지 않습니다. 이 기록은 로그 이벤트 수이며 개별 오탐 논문과의 연결은 확인할 수 없습니다.

Runbook의 시간·순위 확인 Python을 실행하세요. 상태 `complete`, 종료 코드 0, 모든 단계가 새로 완료된 경우의 측정값을 사용하세요. 실패·부분 재개·LLM 복구 때 남은 타이머는 부분 기록으로 보존하세요. 기존 점수를 가져온 실행도 같은 기준을 적용하세요.

주 시간은 각 방법의 test 점수 생성·LLM 처리·저장과 점수 생성 직후의 70B 상태 검사를 포함합니다. 5번 준비 시간은 validation 점수 생성, 검증과 임계값 확정·저장을 포함합니다. 다운로드·70B 기동·GPU 사전 시험·연결 점검·구간 전환·종료 확인 및 사후 replay·report는 두 타이머 밖입니다.

새 실측 보고서는 3 live + 2 replay이며 `missing_experiments=[1,2]`, `vs_join_full=null`을 표시합니다. 12월 5일의 1·2번 원본을 확보했으면 별도 품질 집계에서 사용합니다. 11월 조사 보고서만 있을 때는 제공된 수치만 인용하세요. 두 기록의 외부 시간은 출처별 참고값으로 두고 같은 현재 환경에서 실행한 3~5번을 주 시간 비교로 사용하세요. Validation과 test의 보존율은 각각 보고하세요.

## 6. 실패·재개와 백업

실패하면 다음 단계로 넘어가지 말고 최초 로그·workflow status·타이머·점수·progress를 보존하세요. 같은 명령 재호출로 파일을 덮지 마세요. LLM만 복구할 때는 Runbook 재개 절과 원래 점수·threshold를 사용하고 전체 시간은 미측정으로 남깁니다. Workflow 상태를 수동으로 complete로 바꾸지 마세요. 추가 live나 조건 변경이 필요하면 먼저 상황을 보고하세요.

각 실측이 끝나거나 중단되면 타이머 밖에서 그때까지의 결과·로그를 지속 저장소에 복사하세요. 실험 노드의 **`llama-server` 시작·실행 로그**도 `R/llama-server/`에 보관하세요. 원본 위치와 수집 시간 범위를 시간대와 함께 기록하고, 서버가 로그 파일을 교체한 경우 이전 사본도 보존하세요. 접근할 수 없거나 시작 로그가 남아 있지 않으면 확보한 자료를 먼저 백업하고 빠진 범위를 보고하세요. 로그 수집을 위해 실행 중인 서비스를 재시작하지 마세요.

`R` 전체를 지속 저장소로 복사하고 파일 목록·크기·SHA-256을 대조하세요. 네 score JSON, threshold, live 세 폴더, 두 replay, comparison, 모든 단계와 workflow의 시간·로그·상태, 장치 선택·시험·환경·서버 기록이 들어가야 합니다. 인증 값과 모델 가중치 자체는 결과 백업에서 제외합니다. 원본은 백업 검증 전에 삭제하지 마세요.

## 최종 보고

실제 코드 커밋, 서버·장치와 과거 미확인 조건, 구간별 완료 상태와 오류, 3·4·5번 품질·호출 수·test 시간, 5번 준비 시간·최초 사용 비용을 표로 정리해주세요. Replay 두 조건의 추가 FN·호출 절감, 네 null 요약, 최초·재개 로그별 LLM 응답 진단 건수도 기록해주세요. 결과·로그 원본 경로와 검증된 지속 백업 경로·SHA 대조 결과, 재개 여부와 미측정 항목을 적어주세요.
