# 서버 AI 실행 요청 · Stack Overflow

아래 내용을 실험 서버의 AI에게 전달합니다. [PR #6](https://github.com/knyellow/LOTUS-SEMIJOIN/pull/6) · [Stack Overflow 실행 문서](README.ko.md)

```text
실험에 사용할 커밋의 benchmarks/stackoverflow/README.ko.md를 읽어줘. 깨끗한 별도 체크아웃을 준비하고 SHA를 기록해. 기존 70B GGUF·llama-server, 전용 GPU 4장, 포트 8080, Python 환경, E5 캐시, 결과·지속 백업 경로를 먼저 확인해. 같은 노드에서는 혈액 패널 완료 뒤에 실행해.

본 실험은 GPU 전용이야. 같은 실험 노드에서 Llama 3.1 70B를 기존 GPU 4장에 올려둔 상태로 E5 임베딩도 GPU에서 계산해. 별도 배정 카드가 있으면 사용할 수 있고, 4장만 있으면 그중 여유가 있는 한 장을 시험해. 임베딩을 계산하는 동안에도 70B 서버를 켜 둬. 점수 생성 프로세스가 끝난 뒤 같은 서버로 LLM 판정을 시작해.

실행 문서의 prepare.py --check-reference로 고정 CSV와 입력을 확인해. 배정된 GPU 한 장의 전체 UUID를 EMBED_GPU_UUID에 지정하고 run_suite.sh를 새 출력 폴더에 실행해. 순서는 1→2→3→5야. 각 실험은 새 70B 서버를 써. 런처는 첫 70B 기동 뒤 E5를 선택한 GPU에서 시험해. 통과하면 3번 E5 test, 5번 E5 validation과 독립 test를 모두 그 GPU에서 새로 계산해. 5번은 validation·임계값 준비를 완료한 뒤 새 test 점수 생성부터 생략·LLM 판정·저장까지 따로 재. 두 구간 동안 5번의 70B 서버를 GPU에 유지해.

GPU를 확인할 수 없거나 시험 실패·OOM·장치 이탈이 나면 후속 실험을 중단하고 장치·메모리·오류 로그와 부분 결과를 보존해. 실패한 단계와 가능한 GPU 설정을 나에게 알려주고, 배정·배치·모델 설정을 바꾸거나 재실행하기 전에 내 결정을 기다려. CPU 임베딩으로 전환하지 마.

완료 후 comparison.json에서 live [1,2,3,5], replay 2개, 미완료 실험 없음, not_applicable_experiments=[4]를 확인해. live의 호출 수·질문 단위 F1·test_wall_s와 5번의 양성 누락 수를 정리해. 5번은 preparation_wall_s와 first_use_wall_s도 따로 보고하고, 원본 experiment5_preparation_wall_s.txt·experiment5_test_wall_s.txt와 확인해. Replay 시간 필드는 null이야. 같은 파일의 panel_label_topk에서 태그 RP·P·R·F1@5·10·20도 확인해. 모든 test·validation 점수 JSON에서 embedding_device가 cuda:0인지 확인하고, embedding-choice.json의 물리 UUID와 시험 로그, 70B의 GPU 프로세스 기록을 함께 보존해. 로그에서 실패·잘림·무효 점수를 확인해.

실험이 끝나면 본 실험 결과 폴더 전체와 별도로 만든 GPU 보조 측정 폴더를 각각 .tar.gz로 묶어줘. tar -tzf로 input/ 전체, 1·2번의 태그별 *_join.csv, 3·5번의 articles.json과 원본 test 점수 JSON, validation·threshold·replay·comparison 파일, 서버와 실험 로그·타이머가 들어갔는지 확인해줘. 각 실험의 요약과 생성된 진행 기록도 포함해줘. 나중에 이 원본으로 RP@K와 태그 F1@K를 재계산할 수 있어야 해.

예약이 끝난 뒤에도 내가 받을 수 있는 기존 저장소에 각 .tar.gz와 .tar.gz.sha256을 같이 복사하고, 내려받을 쪽에서 접근과 체크섬을 확인해줘. 마지막 답에는 내려받을 호스트, 두 파일의 절대경로, 파일 크기·SHA-256, VS Code Remote에서 받을 경로나 로컬 scp 명령을 적어줘. 종료 뒤에 접근 가능한 경로를 확보할 수 없으면 예약이 남아 있을 때 알려줘. 중단되면 같은 방식으로 남은 전체 결과를 보존하고 빠진 파일을 적어줘.
```
