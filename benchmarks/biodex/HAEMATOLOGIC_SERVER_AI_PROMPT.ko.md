# 서버 AI 실행 요청 · BioDEX 혈액 패널

아래 내용을 서버에 연결된 AI에게 전달합니다. [Draft PR #5](https://github.com/knyellow/LOTUS-SEMIJOIN/pull/5) · [혈액 패널 실행 문서](HAEMATOLOGIC_RUNBOOK.ko.md)

```text
PR #5(https://github.com/knyellow/LOTUS-SEMIJOIN/pull/5)와 benchmarks/biodex/HAEMATOLOGIC_RUNBOOK.ko.md를 읽어줘. PR head를 깨끗한 별도 체크아웃으로 준비하고 커밋 SHA를 기록해. 기존 70B GGUF·llama-server, 전용 GPU 4장, 포트 8080, Python 환경, BioDEX·E5·BioLORD 캐시, 결과·지속 백업 경로를 먼저 확인해. 같은 노드에서 Stack Overflow와 동시에 실행하지 말아줘.

실행 문서의 run_haematologic_suite.sh를 새 출력 폴더에 한 번 실행해. 순서는 1→2→3→4→5야. 각 실험은 새 70B GPU 서버와 독립 결과를 쓰고, 본 실험 임베딩은 CPU로 고정해. comparison.json의 live 5개·replay 2개와 완료 로그를 대조하고, live별 호출 수·F1·전체 시간과 5번의 양성 누락 수를 정리해. 같은 파일의 panel_label_rank_precision에서 RP@5·10·20도 확인해. 실행 로그의 실패·잘림·무효 점수도 확인해.

본 실험이 끝나고 70B가 종료되면, 빈 GPU 한 장에서 E5 test, 4번 BioLORD test, 5번 BioLORD validation·test의 점수 생성 시간만 각각 재줘. LLM은 다시 호출하지 마. CPU/GPU 시간을 표로 비교하고, 정렬이나 생략 대상이 달라졌는지도 알려줘. 빈 GPU가 없으면 보조 측정만 건너뛰고 이유를 기록해.

결과 폴더와 로그를 예약 종료 뒤에도 접근 가능한 기존 저장소에 백업하고 아카이브 경로와 SHA-256을 알려줘. 중단되면 남은 로그와 결과부터 보존하고 보고해.
```
