# 기존 70B 실험 1·2번의 결과와 근거

## 2026년 11월 조사 보고서

실험 1·2번은 2026년 11월 25일 제공된 서버 AI 조사 보고서의 세션 및 작업 출력 발췌를 인용합니다. 두 방법 모두 BioDEX test 앞 250편, 같은 순서의 간손상 라벨 10개, `paper` 질문, 본문 앞 8,000자를 사용한 것으로 보고됐습니다. 이 패널의 정답 양성은 10편입니다.

| 실험 | 방법 | 논리적 LLM 호출 수 | 논문 단위 F1 | 외부 경과시간 |
|---|---|---:|---:|---:|
| 1 | 전체 조인 후 논문 선택 (`join_full`) | 2,500 | 0.172 | 7,282초 |
| 2 | 고정 순서 조기 종료 (`early_stop`) | 1,855 | 0.172 | 1,896초 |

호출 수는 평가한 논문–라벨 쌍의 수입니다. F1은 보고서의 표시 자릿수를 유지합니다. 경과시간은 70B 서버가 가동된 상태에서 각 Python 명령의 시작부터 종료까지 측정한 값이며, 데이터 읽기·LLM 판정·결과 저장을 포함합니다.

## 2026-12-05 별도 실행의 보관본

팀이 별도로 제공한 `lotus_experiments_1-5_20261206T080125Z.tar.gz`의 `run_index.csv`에는 12월 5일에 완료된 1·2번이 있습니다. 두 실험은 같은 노드의 70B를 사용했고 종료 코드 0으로 재개 없이 완료됐습니다. 1번은 7,270.92초, 2번은 1,937.75초입니다. 두 값은 당시 각 Python 명령을 외부에서 잰 시간입니다. 위 11월 실행의 인용값과 출처가 다릅니다.

이 보관본을 사용할 때는 함께 제공된 `summary_full.json`, `summary_early.json`, `*_join.csv`와 `*_semi.csv`로 지금 실험과 맞는 품질만 별도 보고서에 집계합니다. 제공된 실행의 원본 시간은 해당 실행의 참고표에 표시합니다. [품질 집계 절차](NEGATIVE_PRUNING_RUNBOOK.ko.md#품질-집계)

## 새 결과와 비교할 때

11월 보고서만 사용할 때는 위 표의 호출 수·F1·시간을 인용합니다. 11월 원본 요약과 선택 논문 CSV는 삭제됐고, 조기 종료의 논문별 기록은 250편 중 42편만 남았습니다. 제공된 발췌에서 precision·recall·정수 TP·FP·FN과 공통 선택 논문의 첫 수락 순위는 확인할 수 없습니다.

새 간 패널 suite는 1~4번과 5번 두 정책을 실측하고 새 1번의 선택 결과로 `vs_join_full`을 계산합니다. 과거 원본은 별도 품질 보고서로 집계하며 `--timing-root`를 생략합니다.

기록에 따라 데이터 버전, 가중치 해시, 빌드, 초기 서버 캐시의 확인 범위가 다릅니다. 과거 5번에서 Validation과 test를 한 타이머로 잰 값은 당시 실측 범위에 속합니다. 최신 비교에는 같은 suite에서 두 임계값을 확정한 뒤 각각 직접 잰 `test_wall_s`를 사용합니다. 이전 완료 자료의 5번 실측은 보수적 정책 한 조건이며, 95% 결과는 저장 판정을 활용한 replay입니다. [서버 실행 절차](NEGATIVE_PRUNING_RUNBOOK.ko.md)

<details>
<summary>보고된 모델·장비·데이터 조건</summary>

| 항목 | 조사 보고서의 기록 |
|---|---|
| 모델 | `bartowski/Meta-Llama-3.1-70B-Instruct-GGUF`, 양자화 `Q4_K_M` |
| 장비 | `c4130-110533.wisc`, V100 16GB 4장 |
| 서버 인자 | `-ngl 99 -c 65536 --parallel 8 -fa on -ctk q8_0 -ctv q8_0 --no-jinja --chat-template llama3` |
| 클라이언트 | `LLM_BATCH=8`, `EARLY_WORKERS=8`, temperature 0, 최대 출력 256토큰 |
| 실행 순서 | 같은 서버에서 early → full → cascade. 1·2번은 재개 없이 종료 코드 0으로 완료했고 full은 단일 shard로 실행 |
| 정답 양성 행 번호 | 0부터 세었을 때 `[29, 119, 134, 143, 148, 153, 158, 167, 198, 223]` |

새 test 점수는 12월 5일 보관본의 원문·초록 조각·정답 지문을 대조합니다. 11월 실행의 원문과 데이터 버전은 미확인입니다. 조사 보고서는 CloudLab 예약 종료를 추정했으며 노드 접속을 시도하지 않았다고 밝힙니다. 현재 서비스의 가중치와 모델 ID는 실행할 서버에서 확인합니다.

</details>

<details>
<summary>경과시간의 원본 발췌와 자료 위치</summary>

조사 보고서가 인용한 `run_70b.sh`의 기록입니다. 두 시각의 차이는 early 1,896초, full 7,282초입니다.

```text
=== early start Fri Nov 13 10:58:29 PM CST 2026
=== early exit 0 Fri Nov 13 11:30:05 PM CST 2026
=== full start Fri Nov 13 11:30:05 PM CST 2026
=== full exit 0 Sat Nov 14 01:31:27 AM CST 2026
```

아래 경로는 조사 보고서에서 지목한 위치입니다. 이 문서의 근거는 제공된 발췌까지이며 원격 노드의 파일을 직접 재검증하지 못했습니다.

- 세션 기록은 `/root/.claude/projects/-root/15b74d0b-1e24-4b8b-b074-77da50243e37.jsonl`입니다.
- 작업 출력은 `/tmp/claude-0/-root/15b74d0b-1e24-4b8b-b074-77da50243e37/tasks/{bopev2c51,bicijhru2,bu4qd49hz}.output`이며, 실행 스크립트는 같은 세션 scratchpad의 `run_70b.sh`입니다.
- 시각 기록은 `/mydata/progress.txt`, 당시 결과 폴더는 `/root/lotus/benchmarks/biodex/semijoin_results/llama3.1-70b/n=250/`입니다.

</details>

<details>
<summary>혼동하기 쉬운 별도 실험</summary>

8B·CPU 전체 조인, 8B에서 추정한 조기 종료 1,285회, cascade 2,115회, 70B·ADR·1,000편, 25편·35편 점검은 모두 별도 조건입니다. 회의록의 `cloudlab_node/semijoin_250.log`도 조사 보고서에 따르면 컨텍스트 길이 초과로 중단된 실행입니다. 위 표는 완료된 70B·paper·250편의 전체 조인과 고정 순서 조기 종료 기록만 인용합니다.

</details>
