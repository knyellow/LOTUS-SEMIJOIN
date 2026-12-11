# 혈액 패널에서 첫 정답이 앞당겨져도 호출이 늘어난 이유

패널 정답이 있는 32편의 첫 정답 후보는 E5 평균 3.72위에서 BioLORD 평균 2.66위로 앞당겨졌다. 두 실행이 공통으로 선택한 131편에서는 실제 첫 True가 반대로 3.08위에서 3.84위로 늦어졌다. 두 평균은 문서 집합도, 순위로 세는 사건도 다르다.

## 같은 논문에서 반대로 움직인 두 순위

시험 집합의 `_qid=153`(PMID 33585636)의 패널 정답은 `Anaemia`다. 1번은 후보 10개를 모두 판정해 `Normocytic anaemia`만 수락했다. 벤치마크는 두 라벨을 별개로 채점한다. [원 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC7852636/)

| 후보 순서 | 정답 Anaemia의 순위 | 1번의 저장 판정으로 얻은 첫 True | 독립 실행의 실제 첫 True |
| --- | ---: | --- | --- |
| 2번 고정 | 3위 | Normocytic anaemia, 10위 | 같은 후보, 10회 |
| 3번 E5 | 10위 (0.7739) | Normocytic anaemia, 7위 (0.7914) | 같은 후보, 7회 |
| 4번 BioLORD | 9위 (0.0952) | Normocytic anaemia, 10위 (0.0404) | 같은 후보, 10회 |

BioLORD가 정답을 한 칸 앞당겼지만 정답 후보에서 LLM은 False를 냈다. 실제로 수락한 후보가 세 칸 뒤로 가면서 3회 더 평가했다. 세 실행 모두 문서 단위로는 참양성이고, 반환한 라벨은 gold와 일치하지 않는다. 서로 다른 모델의 점수는 각 모델 안에서 후보 순서를 확인하는 데 사용했다.

## 정답이 없는 문서를 1회에 고른 사례

`_qid=0`(PMID 33768838)은 제목과 초록에 재생불량성 빈혈이 등장한다. 혈액 패널의 gold는 비어 있다. 1번은 후보 7개를 수락했고 그중 하나가 `Aplastic anaemia`였다. 2번은 고정 1위 `Neutropenia`에서 멈췄고, 3·4번은 각자 1위인 `Aplastic anaemia`에서 멈췄다(E5 0.8932, BioLORD 0.6264). 세 경우 모두 1회에 끝난 문서 단위 오탐이다. 문서에서 질환을 알아보는 것과 데이터셋에 그 이상반응이 주석된 것은 서로 다른 관측이다. 이 사례로 전체 오탐의 원인 비율을 추정할 수는 없다. [원 논문](https://pubmed.ncbi.nlm.nih.gov/33768838/)

1번 판정을 고정한 250편 재생에서 고정 순서 1,663회와 E5 순서 1,593회는 2·3번 독립 실측 합계와 일치했다. 줄어든 70회 가운데 58회는 패널 정답이 없는 선택 문서에서 줄었다. 집계 호출 감소에는 오탐 문서를 더 일찍 선택한 효과도 포함된다.

검산에는 12월 8일 혈액 보관본의 `test_e5.json`, `test_biolord.json`, 1번 `join_full_join.csv`, 2번 `early_stop_progress.jsonl`, 3·4번 `articles.json`을 사용했다. 두 PMID와 패널 정답은 공개 시험 집합의 같은 행에서 확인했고, 1번에 저장된 제목도 두 행 모두 일치한다. [BioDEX 시험 자료 고정 버전](https://huggingface.co/datasets/BioDEX/BioDEX-Reactions/tree/01a5dacdabd144a120af04931a11a99febd48432/data)

## 시험 문서 250개와 공개 ID 대조

[문서 ID 목록](document_ids.csv)은 한 행에 시험 행 번호, 공개 원문 ID, 원문 링크를 담았습니다. 고정 BioDEX test Parquet의 앞 250행에서 PMID를 같은 순서로 뽑았습니다. 원본 Parquet SHA-256은 `7ea93550ba12993ad87d47d0afd665574d42ec14218bca1bfdba13fe3d4ff749`입니다. 공개 데이터의 논문 입력과 정답으로 재구성한 입력 해시는 3·4·5번 점수 파일의 기록과 일치합니다. 1·2번 요약에는 실행별 입력 해시가 없습니다. [고정 원자료](https://huggingface.co/datasets/BioDEX/BioDEX-Reactions/tree/01a5dacdabd144a120af04931a11a99febd48432) · [8,000자 안에 초록이 들어가는지 확인한 자료](../../../../biodex/evidence/abstract_containment/README.ko.md)
