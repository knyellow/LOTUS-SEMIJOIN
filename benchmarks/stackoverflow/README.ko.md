# Stack Overflow 질문 태그 semi-join

질문의 실제 태그 중 대상 10개가 하나라도 있으면 정답 양성입니다. 같은 질문·후보 태그에 네 방법 모두 “이 태그가 질문의 핵심 기술이나 주제를 정확히 설명하는가?”라고 묻습니다. 결과는 게시물에 저장된 태그와의 일치도로 해석합니다. 적절한 태그가 게시물에 빠져 있을 수 있습니다.

## 비교 조건

| 번호 | 실험 | 전체 시간에 들어가는 주요 작업 |
| --- | --- | --- |
| 1 | Full Join + Projection | 250질문 × 10태그 판정, 질문 ID 투영, 저장 |
| 2 | 고정 순서 조기 종료 | 원래 태그 순서에서 첫 True까지 판정, 저장 |
| 3 | E5 정렬 + 조기 종료 | 독립 test 점수 생성, 정렬·판정, 저장 |
| 5 | E5 정렬 + 보수적 pruning | E5 validation 점수 생성, 임계값 결정, 독립 E5 test 점수 생성, 생략·판정, 저장 |

4번은 BioDEX의 BioLORD 조건입니다. Stack Overflow는 범용 E5 하나를 정렬과 pruning에 사용하므로 **1→2→3→5, 총 네 번 실측**합니다. 5번의 주 임계값은 validation 정답 양성을 모두 통과시키는 값입니다. 최소 95% 정책은 실측 후 3번의 저장된 판정에서 재생합니다. 보정과 두 replay에는 LLM 호출이 없습니다.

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

간 패널 실측과 같은 **Llama 3.1 70B Instruct Q4_K_M**, llama.cpp b13004, V100-SXM2 16GB 4장, 8개 슬롯, 65,536 전체 context를 사용합니다. LLM temperature 0, 최대 출력 256토큰, 배치·조기 종료 워커 8, 단일 shard, Full Join 10질문 청크를 유지합니다. E5는 이전 revision·tokenizer를 검증하고 CPU에서 계산합니다. 기존 1·2번과 같이 baseline 실행기의 CPU E5 초기화 비용도 외부 시간에 포함됩니다. 전체 [환경 목록](../biodex/HAEMATOLOGIC_RUNBOOK.ko.md#실행-전-확인)에 맞춘 가상환경에서 저장소를 editable로 설치하고 E5를 캐시에 준비합니다. Stack Overflow 점수는 BioLORD 캐시를 요구하지 않습니다.

저장소 루트에서 공개 자료를 받은 뒤, 깨끗한 커밋을 사용해 실행합니다. 이미 고정 CSV 5개가 있으면 `--download`를 생략할 수 있습니다. 감사와 실험의 출력 폴더는 각각 새로운 경로를 지정합니다.

```bash
python benchmarks/stackoverflow/prepare.py /path/to/stack-source /path/to/input-audit \
  --download --check-reference

bash benchmarks/stackoverflow/run_suite.sh \
  /path/to/new-stack-results /path/to/llama-server /path/to/model.gguf /path/to/stack-source
```

실험마다 70B 서버와 Python 프로세스를 새로 시작합니다. 2번은 1번의 체크포인트를 읽지 않고, 5번은 3번의 E5 test 점수를 읽지 않습니다. 각 외부 타이머는 지원 계산부터 결과 저장까지 포함하며, 서버 기동·상태 확인·파일 다운로드·입력 감사·사후 집계는 제외합니다. 같은 서버의 OS 파일 캐시와 부하 변동은 남습니다. 기존 간 패널은 3→4→5→1→2를 한 서버 프로세스로 진행했으므로, 두 벤치마크의 절대 시간 차이는 참고값으로 다룹니다.

`comparison.json`에서 네 live 행의 `total_wall_s`, `lm_calls`, `vs_labels`, `vs_join_full`을 비교합니다. `not_applicable_experiments=[4]`이며 두 replay의 `total_wall_s`는 null입니다. 5번은 추가로 생략한 양성 수와 validation 보존율을 각 결과에서 확인합니다. 모델 서버 로그에서 실제 입력 잘림 여부와 요청 오류를 확인합니다. 예약 종료 전에 결과·점수·타이머·입력 감사·서버 로그를 함께 백업합니다.
