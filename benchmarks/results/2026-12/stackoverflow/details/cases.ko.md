# Stack Overflow에서 고정 순서 뒤쪽 태그를 먼저 검사한 효과

고정 순서에서는 `java`가 9위, `html`이 10위다. 아래 두 질문에서는 해당 태그가 **10개 후보 중 유일한 gold이자 1번 Full Join의 유일한 True**였다. 따라서 1번의 저장 판정에서 이 태그를 첫 번째로 옮기면 나머지 후보를 물을 필요가 없다. 별도로 실행한 2·3번에서도 같은 변화가 관찰됐다.

| 시험 행과 공개 질문 | 입력에서 확인한 단서 | 1번 판정을 고정한 첫 True 순위 | 독립 실측 2번 → 3번 |
| --- | --- | --- | --- |
| `_qid=20` · [질문 7385490](https://stackoverflow.com/questions/7385490/css-background-image-issue-for-select-option) | 선택 요소와 옵션에 적용한 배경을 비교하는 HTML 코드 | html 고정 10위 → E5 1위 (0.8091) | html 10회 → html 1회 |
| `_qid=57` · [질문 26726980](https://stackoverflow.com/questions/26726980/understanding-try-catch-and-exception-handling-in-java) | 제목에 Java가 등장하고 본문에 예외 처리 코드가 있다 | java 고정 9위 → E5 1위 (0.7988) | java 9회 → java 1회 |

질문의 제목·본문·코드는 이 두 사례에서 proxy와 LLM에 공통으로 제공됐다. 입력 단서가 태그와 맞아떨어진다는 점은 관찰할 수 있다. 개별 단어나 코드가 순위를 얼마나 바꿨는지는 별도로 측정하지 않았다.

250개 질문에 대해 1번의 저장 판정을 고정하고 순서만 바꾸면 총 1,735회에서 1,223회로 줄었다. 순절감 512회 중 **403회**는 고정 순서에서 처음 수락한 태그가 java 또는 html인 질문군에서 나왔다. 독립 실측은 2번 1,729회에서 3번 1,225회로 504회 줄었다. 두 실행 모두 선택한 155개 질문에서는 평균 첫 True가 5.07위에서 1.88위로, gold 양성 91개에서는 첫 정답 후보가 7.33위에서 1.77위로 앞당겨졌다.

## 같은 순서에서도 재판정이 바꾼 결과

`_qid=133`의 공개 질문 ID는 `21148820`이고 10개 패널 태그 중 gold는 없다. 1번에서 유일한 True는 html이었다. 2번은 10회째에, 3번은 E5 1위(0.7630)에서 html을 수락했다. 5번 보수 정책도 이 질문을 통과시켰지만 새로 판정한 결과는 10회 모두 False였다. 이 질문은 3번에서 오탐, 5번에서 참음성이다. [실험 입력의 공개 원천 테이블](https://github.com/Kronk12/CS-541-Semantic-Join-Exploration/tree/d16b468846326baf2b325ffca735dd0d0f37bde3/data)

3번의 판정을 저장한 채 5번에서 통과한 236개 질문의 호출만 더하면 1,115회다. 실제 5번은 1,135회였다. 그 차이를 만드는 원본 행은 `_qid=116`(10→4회), `133`(1→10회), `164`(1→10회), `209`(2→10회)로, 합계가 −6+9+9+8=20회다. 이 중 164번만 패널 정답 html이 있으며 5번은 생략하지 않은 이 질문을 놓쳤다.

질문 ID와 정답은 12월 8일 보관본의 `input/input.json` 시험 행에서 확인했다. `test_e5.json`의 후보 점수, 1번 `join_full_join.csv`의 True 쌍, 2번 `early_stop_progress.jsonl`, 3·5번 `articles.json`의 수락 태그·호출·생략 여부를 같은 `_qid`로 연결했다.

## 시험 문서 250개와 공개 ID 대조

[문서 ID 목록](document_ids.csv)은 한 행에 시험 행 번호, 공개 원문 ID, 원문 링크를 담았습니다. 보관 당시 `06_stackoverflow.tar.gz`의 `06_stackoverflow/stack_run_01/input/input.json`(SHA-256 `9fa086dd075eba926bc61371a32756f28dc1de05a7e2a541b71f5a151907388a`)에서 test 배열 순서대로 게시물 ID를 뽑았습니다. 별도 입력 점검표 `input/per_question.csv`의 test 250행과 일치합니다. 입력의 제목·본문·코드와 gold 태그로 재구성한 해시도 점수 파일의 입력 해시와 일치합니다. [입력 표본 재현 방법](../../../../stackoverflow/README.ko.md)
