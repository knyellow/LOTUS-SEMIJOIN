# 서버 AI 실행 요청 · BioDEX 혈액 패널

아래 내용을 서버에 연결된 AI에게 전달합니다. [Draft PR #5](https://github.com/knyellow/LOTUS-SEMIJOIN/pull/5) · [혈액 패널 실행 문서](HAEMATOLOGIC_RUNBOOK.ko.md)

```text
https://github.com/knyellow/LOTUS-SEMIJOIN/pull/5 와 PR에 연결된 혈액 패널 실행 문서를 읽어줘.

PR 브랜치에서 서버 사전 점검 후 혈액 패널 실험을 1→2→3→4→5 순서로 실행해. 각 실험은 새 70B GPU 서버와 독립 결과를 사용하고, 본 실험 임베딩은 CPU로 고정해. comparison.json과 실행 로그를 검증하고 백업해줘.

본 실험이 끝나고 70B가 종료되면, 빈 GPU 한 장에서 E5 test, 4번 BioLORD test, 5번 BioLORD validation·test의 점수 생성 시간만 각각 재줘. LLM은 다시 호출하지 마. CPU/GPU 시간을 표로 비교하고, 정렬이나 생략 대상이 달라졌는지도 알려줘. 빈 GPU가 없으면 보조 측정만 건너뛰고 이유를 기록해.
```
