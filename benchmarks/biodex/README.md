# BioDEX 논문 단위 semi-join 실험

세 벤치마크를 간 → 혈액 → Stack Overflow 순서로 실행하려면 [서버 AI 통합 실행 요청](../SERVER_AI_ALL_BENCHMARKS.ko.md)을 전달합니다. 이 문서는 BioDEX 실험의 개요이며, 간은 [간 실행 절차](NEGATIVE_PRUNING_RUNBOOK.ko.md), 혈액은 [혈액 실행 절차](HAEMATOLOGIC_RUNBOOK.ko.md)를 따릅니다.

BioDEX test 앞 250편에서 간손상 반응 10개 중 하나라도 논문에 나타나는지 기존 `paper` 질문으로 판정합니다. 실험 3·4번은 초록으로 라벨의 평가 순서를 정해 첫 매칭까지 필요한 LLM 호출 수를 비교합니다. 실험 5번은 점수가 낮은 논문을 통째로 생략했을 때 추가로 줄어든 호출 수와 놓친 정답 양성 논문 수를 함께 확인합니다.

| 실험 | 평가 방법 |
|---|---|
| 1 | 후보 10개를 모두 LLM으로 판정하고 선택 논문을 투영합니다. |
| 2 | 기존 후보 순서대로 평가하고 첫 수락에서 멈춥니다. |
| 3 | E5 점수가 높은 라벨부터 평가하고, LLM이 한 쌍을 수락하면 그 논문의 평가를 마칩니다. |
| 4 | 같은 초록 조각을 BioLORD로 채점하고, 3번과 같은 조기 종료 규칙을 사용합니다. |
| 5 | Validation에서 두 임계값을 한 번 정합니다. 각 조건에서 새 test 점수로 논문을 생략하고 새 LLM 판정을 실측합니다. 준비는 두 test 타이머 밖입니다. |

**새 간 패널 실측은 1→2→3→4→5(100%)→5(95%), 총 6회입니다.** 각 실측은 같은 설정의 새 70B GPU 서버를 사용하고 LLM은 기존 본문 앞 8,000자를 읽습니다. 3번·4번과 두 5번의 test 점수는 사전 시험을 통과한 `EMBED_GPU_UUID`의 GPU에서 각각 새로 계산합니다. Validation 정답 양성 100% 또는 최소 95%를 남기는 두 기준을 test 전에 확정합니다. 실측 뒤의 replay는 4번 판정을 고정한 보조 분석입니다. 새 요청은 0회이며 시간은 미측정입니다.

- **[서버 AI 실행 요청](SERVER_AI_EXPERIMENT_PROMPT.ko.md)을 실험을 수행할 AI에게 전달합니다.** 준비부터 여섯 실측·결과 검증·백업까지 지시합니다.
- [실험 설계와 코드](NEGATIVE_PRUNING_GUIDE.ko.md)에서 초록을 나누는 기준, 임계값을 정하는 방법, 결과 지표를 확인합니다.
- [서버 실행 절차](NEGATIVE_PRUNING_RUNBOOK.ko.md)에 환경 설정, 공통 런처, 실패 처리와 결과 집계가 있습니다.
- [기존 70B 실험 기록](HISTORICAL_70B_RESULTS.ko.md)에 1·2번 호출 수·F1·경과시간의 출처와 비교 범위를 정리했습니다.

<details>
<summary>기존 BioDEX Join·JoinAndRerank 파이프라인 안내</summary>

팀 semi-join 실험은 논문 단위 F1·recall과 함께 수락한 패널 라벨의 RP·P·R·F1@5·10·20을 집계합니다. 지표 해석과 기존 결과 재집계 방법은 [실행 문서](NEGATIVE_PRUNING_RUNBOOK.ko.md#품질-집계)에 있습니다. 아래의 원래 BioDEX 벤치마크는 다중 라벨 분류를 평가합니다.

원문의 `requirements.txt`와 `biodex_results/Mar-17-25` 예시 자료는 현재 저장소에 없습니다. 아래는 당시 안내를 참고 기록으로 보존한 것이며, 팀의 1~5번 실험은 위 서버 실행 절차를 사용합니다.

Instructions for running biodex pipeline:

Setup:
```
conda create lotus-bench python=3.10 -y
conda activate lotus-bench
pip install -r requirements.txt
```

Run the biodex tester file which includes the following two programs:
- Join only
- JoinAndRerank (which uses follows the join with listwise re-ranking, resembling the orignal logic in https://arxiv.org/pdf/2401.12178, and comparble to the docetl baseline)
Both are configured with gpt-4o-mini as the LLM and text-embeddings-3-small as the retreiver model

```
python biodex_tester.py
```

This will run both the Join and JoinAndRerank programs and output summary metrics for each, including RP@K and total_latency, in the directory biodex_results.
Note that the latency for the JoinAndRerank pipeline measures the ranking step only, reusing the Join outputs as intermediate results, so latency numbers from the Join should be added to get the latency for the full JoinAndRerank pipeline.


You can find example results I ran earlier in biodex_results/Mar-17-25, which gave the following for the full JoinAndRerank 

```
+-------------------------+--------+---------+-------------+
|                         |   RP@5 |   RP@10 | Latency (s) |
+=========================+========+=========+=============+
| Lotus JoinAndRerank     | .2669  |  .2722  |  566.55     |
+-------------------------+--------+---------+-------------+
```

</details>
