# BioDEX semantic semi-join의 FDJ 적용 실험 보고서

**작성일** 2026-11-28  
**프로젝트** 데이터베이스 시스템 팀 프로젝트 · LOTUS semantic semi-join

## 1. 실험 목표

기존 LOTUS semantic semi-join에 **Featurized-Decomposition Join(FDJ)**을 앞단 필터로 추가하면, 선택하는 논문을 유지하면서 전체 LLM 호출과 실행 시간을 줄일 수 있는지 평가했다.

프로젝트는 BioDEX 논문에서 간 관련 반응 10개 가운데 하나 이상이 본문에 문맥상 서술됐는지 판단한다. 팀 회의에서 정한 기준에 따라, 후보 제거로 절약한 최종 판정 비용과 필터에 든 특성 추출·임베딩 비용을 함께 비교했다. [11/23 회의록](https://app.notion.com/p/42170ae17922804dac0ed47f878066bc) · [프로젝트 제안서](https://app.notion.com/p/3f770ae1792280e59c37c8d8f9498403)

## 2. 구현 방식

모든 조건에서 LOTUS는 후보 반응을 고정 순서로 판정한다. 첫 매칭(witness)을 찾으면 해당 논문을 반환하고 나머지 반응 평가를 끝낸다. [LOTUS 조기 종료 코드](semijoin_baseline.py)

| 실험 조건 | 실행 내용과 비교 목적 |
| --- | --- |
| 조기 종료 단독 | 논문마다 반응 10개를 모두 후보로 둔다. 기존 semi-join의 비용과 선택 결과를 기준으로 삼는다. |
| FDJ 1B + 조기 종료 | Llama 3.2 1B로 FDJ 특성을 설계·추출해 후보 쌍을 줄인다. 1B로 FDJ를 적용했을 때의 비용과 논문 보존을 평가한다. |
| FDJ 8B + 조기 종료 | FDJ의 특성 설계·추출에 Llama 3.1 8B를 사용한다. 더 큰 모델로 만든 규칙의 효과와 추출 비용을 평가한다. |
| E5 유사도 필터 + 조기 종료 | 논문 원문과 반응 용어를 직접 임베딩해, 코사인 유사도가 임계값보다 낮은 쌍을 제거한다. 특성 추출용 LLM 호출이 0회인 임베딩 대조군이다. |

두 FDJ 조건은 양성·음성 예시를 바탕으로 특성을 설계하고, 논문과 반응 양쪽에서 추출한 값을 E5로 임베딩한다. FDJ가 학습 표본의 유사도 점수로 필터 규칙과 임계값을 정한다. [FDJ 실행 코드](fdj_upstream.py) · [특성 제안 프롬프트](fdj_paper_feature_prompt.txt) · [E5 대조군 설정](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/e5-direct/profile.json)

## 3. 실험 방법

| 항목 | 설정 |
| --- | --- |
| 데이터 | BioDEX 학습 60편, 검증 60편, 테스트 30편 |
| 반응 패널 | 간 관련 이상반응 10개. 테스트의 최초 후보는 논문 30편 × 반응 10개 = 300쌍 |
| 입력과 판정 질문 | 본문 앞 8,000자와 기존 LOTUS `paper` 질문 |
| 최종 판정 | 모든 조건에서 로컬 Llama 3.2 1B와 같은 반응 순서 |
| 임베딩 | CPU에서 `intfloat/e5-base-v2` 사용 |
| 실행 환경 | RTX 5080, llama.cpp, Llama Q4_K_M, 유료 API 호출 0회 |

학습 데이터에서 규칙과 임계값을 정하고, 별도 검증 데이터에서 후보량과 양성 보존율을 확인했다. 이후 같은 설정을 테스트에 적용했다. [실험 설정](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/experiment-plan.json) · [판정 기준과 반응 패널](https://app.notion.com/p/41b70ae17922803c9468e61067d645a9)

### 결과 지표

| 지표 | 설명 |
| --- | --- |
| 테스트 후보 | 최초 300개의 논문–반응 쌍 중 필터를 통과해 최종 판정 대상으로 남은 쌍 수. |
| 양성 쌍 보존 | 저장된 Llama 전수 판정에서 매칭된 72쌍 중 필터가 남긴 쌍 수. `70/72`는 기준 양성 72쌍 가운데 70쌍이 살아남았다는 뜻이다. |
| 특성 추출 LLM | 테스트 후보를 만드는 데 사용한 LLM 호출 수. 구조화 응답 재시도를 포함한다. |
| 최종 판정 LLM | LOTUS가 실제로 판정한 쌍 수. 매칭이 있으면 첫 매칭까지, 없으면 남은 후보 전체를 평가한다. |
| 전체 온라인 LLM | 특성 추출과 최종 판정에 사용한 호출의 합. 학습 단계의 호출은 별도로 본다. |
| 임베딩 시간 | 테스트 후보를 만들 때 E5 벡터를 계산한 시간. |
| LLM 처리 시간 합계 | 온라인 특성 추출·재시도·최종 판정에 사용한 요청의 llama.cpp 서버 처리 시간 합계. |
| 호출당 평균 LLM 처리 시간 | LLM 처리 시간 합계를 전체 온라인 LLM 호출 수로 나눈 값. |
| 전체 온라인 실행 시간 | 후보 생성과 최종 판정의 경과시간 합계. 오프라인 학습은 별도로 본다. |
| 선택 논문 | 최종 판정에서 반응이 한 개 이상 매칭돼 반환한 논문 수. |
| BioDEX F1 | 간 관련 반응 주석을 정답으로 삼은 논문 단위 F1. 선택 결과의 정밀도와 재현율을 함께 나타낸다. |
| 온라인 LLM 토큰 | 특성 추출과 최종 판정에 사용한 입력·출력 토큰의 합. |

## 4. 실험 결과/분석

| 조건 | 테스트 후보 | 양성 쌍 보존 | 특성 추출 LLM | 최종 판정 LLM | 전체 온라인 LLM | 선택 논문 | BioDEX F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 조기 종료 단독 | 300 | 72/72 | 0 | 214 | **214** | 10 | 0.1818 |
| FDJ 1B + 조기 종료 | 281 | 68/72 | 50 | 195 | **245** | 11 | 0.1667 |
| FDJ 8B + 조기 종료 | 287 | 70/72 | 63 | 204 | **267** | 10 | 0.1818 |
| E5 유사도 필터 + 조기 종료 | 275 | 68/72 | 0 | 195 | **195** | 10 | 0.1818 |

### 실행 시간

| 조건 | 임베딩 시간(초) | LLM 처리 시간 합계(초) | 호출당 평균 LLM 처리 시간(ms) | 전체 온라인 실행 시간(초) |
| --- | ---: | ---: | ---: | ---: |
| 조기 종료 단독 | 0.00 | 29.69 | 138.7 | **32.62** |
| FDJ 1B + 조기 종료 | 약 5.62 | 53.03 | 216.4 | 65.47 |
| FDJ 8B + 조기 종료 | 약 7.18 | 307.83 | 1,152.9 | 326.12 |
| E5 유사도 필터 + 조기 종료 | 6.29 | 27.77 | 142.4 | 약 36.73 |

FDJ의 임베딩 시간은 신규 벡터를 계산한 배치 로그에서 추정했다. E5 대조군의 **6.29초**는 모델과 반응 용어 벡터가 준비된 상태에서 측정한 논문 임베딩·유사도 계산 시간이다. 이 값과 별도 실행의 최종 판정 경과시간 **30.44초**를 더해 **36.73초**를 얻었다. [1B 임베딩 로그](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/fixed-1b-apply.log) · [8B 임베딩 로그](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/fixed-8b-apply.log) · [E5 임베딩 로그](/home/gusdn/.local/share/lotus-fdj/biodex-study/paper-cpu-embedding.Oi9FfY/run.log) · [E5 최종 판정 경과시간](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/arm_4/summary.json)

LLM 처리 시간은 서버 로그의 요청별 `total time`을 합산한 값이다. 전체 온라인 실행 시간에는 서버 처리 시간 외에도 요청 전달, 응답 처리, 후보 계산 등 실행 과정의 비용이 들어간다. [8B 추출 서버 로그](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/fixed-8b-server.log) · [8B 조건의 최종 판정 서버 로그](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/arm-3-server.log)

8B FDJ와 E5 유사도 필터는 조기 종료 단독과 **동일한 논문 10편**을 선택했다. 1B FDJ는 대조군에 비해 논문 한 편을 더 선택했다. [실측 결과](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/summary.json)

1B FDJ는 기본 의미 유사도 규칙을 채택했다. 8B FDJ는 논문과 반응 용어에서 임상 개념을 추출해 비교하는 `ClinicalConceptsMatch`를 채택했다. 8B 조건은 테스트에서 기준 양성 쌍의 **97.2%(70/72)**를 보존했다. [8B 채택 규칙](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/development/fixed-8b/frozen_filter.json)

E5 필터는 같은 논문 집합을 유지하면서 LLM 호출을 **19회(8.9%)** 줄였다. 임베딩을 합산한 실행 시간은 조기 종료 단독보다 **약 4.1초** 길었다. [E5 실측](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/arm_4/summary.json)

## 5. FDJ 적용 효과가 제한된 이유

### 5.1 후보 제거가 최종 판정 절감으로 이어지는 경우

실행 순서는 **FDJ로 후보 쌍을 먼저 제거한 뒤, 남은 후보에 조기 종료 semi-join을 적용**하는 것이다. 추가로 절감한 호출 수는 이 실행을 조기 종료 단독과 비교해 계산한다.

예를 들어 한 논문의 반응 후보가 `A → B → C → D → E`이고 `C`가 첫 매칭이라면 다음과 같다.

| 조건 | 실제 판정 순서 | 최종 판정 호출 |
| --- | --- | ---: |
| 조기 종료 단독 | A → B → C | 3회 |
| FDJ가 먼저 E를 제거한 뒤 조기 종료 | A → B → C | 3회 |
| FDJ가 먼저 B를 제거한 뒤 조기 종료 | A → C | 2회 |

첫 매칭이 보존되면, **조기 종료 대조군이 첫 매칭까지 실제로 판정할 후보**를 제거했을 때 추가 절감이 생긴다. 매칭이 없는 논문에서는 남은 후보를 모두 평가하므로, 제거한 후보 수만큼 호출이 줄어든다. 실제 8B FDJ는 테스트 후보 **13쌍**을 먼저 제거했고, 이후 조기 종료를 적용했을 때 최종 판정은 **214회에서 204회로 10회** 줄었다. [실측 결과](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/summary.json)

### 5.2 특성 추출 비용이 절감분을 초과

1B FDJ는 최종 판정 **19회**를 줄였지만 특성 추출에 **50회**가 들어 전체 호출이 **31회(+14.5%)** 늘었다. 8B FDJ는 최종 판정 **10회**를 줄이는 데 특성 추출 **63회**를 사용해 전체 호출이 **53회(+24.8%)** 늘었다. 온라인 LLM 토큰도 각각 **12.8%, 30.2%** 증가했다. [호출·토큰 기록](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/summary.json)

호출당 비용도 달랐다. 8B 조건의 특성 추출 요청은 서버에서 평균 **4.43초**, 최종 판정 요청은 **0.142초**였다. 줄어든 판정 시간보다 특성 추출에 걸린 시간이 길어, 전체 온라인 시간은 **32.62초에서 326.12초**로 증가했다. [8B 추출 서버 로그](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/fixed-8b-server.log) · [8B 조건의 최종 판정 서버 로그](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/arm-3-server.log)

### 5.3 양성 쌍을 보존하며 제거할 수 있었던 후보가 적음

FDJ는 양성 쌍 보존을 고려해 임계값을 정한다. 추출에 실패한 값은 해당 특성으로 후보를 탈락시키지 않도록 처리했다. 8B 테스트에서도 재시도 후 추출 실패가 **15건** 있었으며, 최종 규칙은 양성 **70/72쌍**을 보존하면서 전체 **300쌍 중 13쌍(4.3%)**만 제거했다. 반응이 논문당 10개인 이번 설정에서는 이 정도의 제거량으로 추출·임베딩 비용을 상쇄하기 어려웠다. [FDJ 결측값 처리](fdj_upstream.py) · [테스트 보존율 및 추출 기록](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/summary.json)

## 6. 결론

**이번 실험 조건에서는 조기 종료를 기본으로 유지하는 편이 효율적이다.** FDJ는 후보를 제거했고 8B 조건은 대조군의 논문 선택 결과도 보존했다. 그러나 특성 추출에 든 비용이 최종 판정 절감분을 초과해, 두 FDJ 조건 모두 전체 호출·토큰·온라인 시간이 늘었다. 이 판단의 범위는 BioDEX 논문 30편, 간 관련 반응 10개, 본문 앞 8,000자를 사용한 실측이다. [최종 비교 결과](/home/gusdn/.local/share/lotus-fdj/biodex-study/fdj-repaired.iVo7IZ/summary.json)
