# 서버 AI 실행 요청 · Stack Overflow

아래 내용을 실험 서버의 AI에게 전달합니다. [Draft PR #6](https://github.com/knyellow/LOTUS-SEMIJOIN/pull/6) · [Stack Overflow 실행 문서](README.ko.md)

```text
PR #6(https://github.com/knyellow/LOTUS-SEMIJOIN/pull/6)과 benchmarks/stackoverflow/README.ko.md를 읽어줘. PR head를 깨끗한 별도 체크아웃으로 준비하고 커밋 SHA를 기록해. 기존 70B GGUF·llama-server, 전용 GPU 4장, 포트 8080, Python 환경, E5 캐시, 결과·지속 백업 경로를 먼저 확인해. 같은 노드에서 혈액 패널과 동시에 실행하지 말아줘.

실행 문서의 prepare.py --check-reference로 고정 CSV와 입력을 확인한 뒤 run_suite.sh를 새 출력 폴더에 한 번 실행해. 순서는 1→2→3→5이고 임베딩은 CPU E5야. 4번 BioLORD는 적용되지 않아. 각 실험은 새 70B 서버를 쓰고, 5번은 validation 보정과 test 점수 재계산을 자체 타이머에 포함해.

완료 후 comparison.json에서 live [1,2,3,5], replay 2개, 미완료 실험 없음, not_applicable_experiments=[4]를 확인해. live의 호출 수·F1·전체 시간과 5번의 양성 누락 수를 정리해. 같은 파일의 panel_label_rank_precision에서 RP@5·10·20도 확인해. 로그에서 실패·잘림·무효 점수를 확인해. 결과 폴더 전체를 예약 종료 후에도 접근 가능한 기존 저장소에 백업하고 아카이브 경로와 SHA-256을 알려줘. 중단되면 남은 로그와 결과부터 보존하고 보고해.
```
