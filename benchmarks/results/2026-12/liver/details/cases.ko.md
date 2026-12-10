# 간 패널에서 E5가 호출을 늘린 이유

고정 순서와 E5 조기 종료가 공통으로 선택한 83편에서 실제 첫 True는 평균 2.23위에서 3.47위로 늦어졌다. 한편 패널 정답이 있는 10편의 첫 정답 후보는 평균 4.40위에서 4.20위로 앞당겨졌다. **호출 수를 결정한 것은 LLM이 처음 수락한 후보의 위치였다.**

## 정답이 9위인 논문을 3회 만에 선택한 사례

시험 집합의 `_qid=223`은 PMID 34720979이다. 패널 정답은 `Immune-mediated hepatitis` 하나다. 초록에는 간 전이가 등장하고, 면역치료와 관련된 간염은 LLM 입력으로 사용한 가공 본문 약 4,620자 부근에 등장한다. E5는 초록을, LLM은 가공 본문 앞 8,000자를 사용했다. [원 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC8525261/)

| 후보 순서 | 정답 후보 순위 | 1번의 저장 판정으로 얻은 첫 True | 독립 실행에서 실제로 멈춘 후보 |
| --- | ---: | --- | --- |
| 2번 고정 | 9위 | 1위 · Drug-induced liver injury | 같은 후보, 1회 |
| 3번 E5 | 9위 (0.7654) | 3위 · Liver injury | 같은 후보, 3회 |
| 4번 BioLORD | 2위 (0.2910) | 2위 · Immune-mediated hepatitis | 같은 후보, 2회 |

E5의 1위 `Hepatic necrosis`(0.8080)와 2위 `Acute hepatic failure`(0.7993)는 1번에서 둘 다 False였다. 3위 `Liver injury`(0.7933)와 9위 정답은 둘 다 True였다. 따라서 3번은 문서를 맞게 선택했고 정답 라벨에 도달하기 전에 멈췄다. 초록과 본문에서 확인한 단서의 위치는 이 순서와 일치한다. 특정 단서가 임베딩 점수에 미친 영향은 별도 입력 대조 실험이 필요하다.

## 전체 250편과 대조

1번에서 선택한 83편 중 70편은 고정 순서의 첫 두 후보 안에 True가 있었다. 1번의 쌍별 판정을 고정하고 순서만 바꾸자 호출이 1,855회에서 1,958회로 늘었다. 순증가 103회 중 96회는 패널 정답이 없는 문서에서 발생했다. 독립 실측은 2번 1,855회, 3번 1,951회였다. `_qid=13`은 1번에서 True가 없어 E5 순서 재생 시 10회가 필요했지만 3번 실측에서는 3회에 수락되어 7회 차이를 설명한다.

| 보관 분석의 추가 사례 | 패널 정답과 1번 저장 판정 | 독립 실행에서 확인한 결과 |
| --- | --- | --- |
| `_qid=13` · [PMID 33602282](https://pubmed.ncbi.nlm.nih.gov/33602282/) | 정답 없음, True 0개 | 3번만 3위 Hepatic enzyme increased를 수락했다. 2·4·5번 모두 10회 후 미선택 |
| `_qid=48` · [PMID 33782470](https://pubmed.ncbi.nlm.nih.gov/33782470/) | 정답 없음, Hepatic enzyme increased만 True | 2·3·4번은 각각 6·8·4회에 이 후보를 수락했다. 5번은 문서를 생략해 0회 |
| `_qid=86` · [PMID 34257976](https://pubmed.ncbi.nlm.nih.gov/34257976/) | 정답 없음, Hepatic enzyme increased만 True | 2·3·4번은 각각 6·10·10회에 이 후보를 수락했다. 5번은 문서를 생략해 0회 |
| `_qid=134` · [PMID 34179707](https://pubmed.ncbi.nlm.nih.gov/34179707/), `_qid=148` · [PMID 34797551](https://pubmed.ncbi.nlm.nih.gov/34797551/) | 두 문서 모두 Hepatic function abnormal이 정답, True 0개 | 정답 후보의 고정·E5·BioLORD 순위는 각각 2·8·7위와 2·2·2위였다. 두 문서 모두 2~5번에서 후보 10개를 평가하고도 미선택 |

검산에는 `test_e5.json`과 `test_biolord.json`의 후보 점수·정답 인덱스, `join_full_join.csv`의 True 쌍, `early_stop_progress.jsonl` 및 3~5번의 `articles.json`을 사용했다. PMID는 공개 BioDEX 시험 집합의 같은 행에서 확인했다. 223번은 저장된 1번 결과의 제목까지 일치한다. 12월 5일 1·2번 보관본에는 입력 해시가 없어 전체 재생은 행 순서가 일치한다는 전제를 둔다. [BioDEX 시험 자료 고정 버전](https://huggingface.co/datasets/BioDEX/BioDEX-Reactions/tree/01a5dacdabd144a120af04931a11a99febd48432/data)

## 시험 문서 250개와 공개 ID 대조

[문서 ID 목록](document_ids.csv)은 한 행에 시험 행 번호, 공개 원문 ID, 원문 링크를 담았습니다. 고정 BioDEX test Parquet의 앞 250행에서 PMID를 같은 순서로 뽑았습니다. 원본 Parquet SHA-256은 `7ea93550ba12993ad87d47d0afd665574d42ec14218bca1bfdba13fe3d4ff749`입니다. 공개 데이터의 논문 입력과 정답으로 재구성한 입력 해시는 3·4·5번 점수 파일의 기록과 일치합니다. 1·2번 요약에는 실행별 입력 해시가 없습니다. [고정 원자료](https://huggingface.co/datasets/BioDEX/BioDEX-Reactions/tree/01a5dacdabd144a120af04931a11a99febd48432) · [8,000자 안에 초록이 들어가는지 확인한 자료](../../../../biodex/evidence/abstract_containment/README.ko.md)
