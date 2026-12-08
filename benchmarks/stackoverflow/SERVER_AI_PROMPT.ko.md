# 서버 AI 실행 요청 · Stack Overflow

아래 내용을 실험 서버의 AI에게 전달합니다. [PR #6](https://github.com/knyellow/LOTUS-SEMIJOIN/pull/6) · [Stack Overflow 실행 문서](README.ko.md)

```text
main의 benchmarks/stackoverflow/README.ko.md를 읽어줘. 실험에 사용할 main 커밋을 깨끗한 별도 체크아웃에 준비하고 SHA를 기록해. 기존 70B GGUF·llama-server, 전용 GPU 4장, 포트 8080, Python 환경, E5 캐시, 결과·지속 백업 경로를 먼저 확인해. 같은 노드에서는 혈액 패널 완료 뒤에 실행해.

실행 문서의 prepare.py --check-reference로 고정 CSV와 입력을 확인한 뒤 run_suite.sh를 새 출력 폴더에 한 번 실행해. 순서는 1→2→3→5이고 임베딩은 CPU E5야. 4번 BioLORD는 적용되지 않아. 각 실험은 새 70B 서버를 쓰고, 5번은 validation 보정과 test 점수 재계산을 자체 타이머에 포함해.

완료 후 comparison.json에서 live [1,2,3,5], replay 2개, 미완료 실험 없음, not_applicable_experiments=[4]를 확인해. live의 호출 수·질문 단위 F1·전체 시간과 5번의 양성 누락 수를 정리해. 같은 파일의 panel_label_topk에서 태그 RP·P·R·F1@5·10·20도 확인해. 로그에서 실패·잘림·무효 점수를 확인해.

본 실험에서 임베딩을 CPU로 계산했다면, 마지막 실험과 70B 서버가 종료된 직후 실행 문서의 ‘GPU 임베딩 시간 별도 측정’을 진행해. 본 실험의 input/input.json과 빈 GPU 한 장으로 3번 E5 test, 5번 E5 validation과 독립 test를 각각 새로 계산해. 점수 생성 명령의 외부 경과시간을 CPU의 대응 시간과 대조하고, 순서나 생략 대상이 달라졌는지 알려줘. 이 단계는 70B 호출 없이 진행해. 빈 GPU나 CUDA를 사용할 수 없으면 사유와 로그를 보존해.

실험이 끝나면 본 실험 결과 폴더 전체와 별도로 만든 GPU 보조 측정 폴더를 각각 .tar.gz로 묶어줘. tar -tzf로 input/ 전체, 1·2번의 태그별 *_join.csv, 3·5번의 articles.json과 원본 test 점수 JSON, validation·threshold·replay·comparison 파일, 서버와 실험 로그·타이머가 들어갔는지 확인해줘. 각 실험의 요약과 생성된 진행 기록도 포함해줘. 나중에 이 원본으로 RP@K와 태그 F1@K를 재계산할 수 있어야 해.

예약이 끝난 뒤에도 내가 받을 수 있는 기존 저장소에 각 .tar.gz와 .tar.gz.sha256을 같이 복사하고, 내려받을 쪽에서 접근과 체크섬을 확인해줘. 마지막 답에는 내려받을 호스트, 두 파일의 절대경로, 파일 크기·SHA-256, VS Code Remote에서 받을 경로나 로컬 scp 명령을 적어줘. 종료 뒤에 접근 가능한 경로를 확보할 수 없으면 예약이 남아 있을 때 알려줘. 중단되면 같은 방식으로 남은 전체 결과를 보존하고 빠진 파일을 적어줘.
```
