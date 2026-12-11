# 서버 AI 실행 요청 · BioDEX 혈액 패널

세 벤치마크 전체의 실행은 [통합 서버 AI 요청](../SERVER_AI_ALL_BENCHMARKS.ko.md)에서 시작합니다. 병합된 main의 SHA를 한 번 고정하고 간 → 혈액 → Stack Overflow를 순서대로 실행합니다. 각 묶음의 실측·집계와 GPU 노드 밖 백업을 검증한 뒤 다음 묶음으로 넘어갑니다. 아래는 이 패널의 세부 절차입니다. 통합 실행의 백업은 RUN_ROOT 전체를 대상으로 하며, 패널이 끝나도 감시를 유지하고 최종 종합표·보고서까지 검증한 뒤 종료합니다.

아래 내용을 서버에 연결된 AI에게 전달합니다. [GPU 실행·시간 측정 PR #9](https://github.com/knyellow/LOTUS-SEMIJOIN/pull/9) · [혈액 패널 실행 문서](HAEMATOLOGIC_RUNBOOK.ko.md)

```text
실험에 사용할 커밋의 benchmarks/biodex/HAEMATOLOGIC_RUNBOOK.ko.md를 읽어줘. 깨끗한 별도 체크아웃을 준비하고 SHA를 기록해. 기존 70B GGUF·llama-server, 전용 GPU 4장, 포트 8080, Python 환경, BioDEX·E5·BioLORD 캐시, 결과·지속 백업 경로를 먼저 확인해. 같은 노드에서는 간 패널 suite가 끝나 포트와 GPU가 비었을 때 시작해. Stack Overflow와도 순차 실행해.

본 실험은 GPU 전용이야. 같은 실험 노드에서 Llama 3.1 70B를 기존 GPU 4장에 올려둔 상태로 E5·BioLORD 임베딩도 GPU에서 계산해. 별도 배정 카드가 있으면 사용할 수 있고, 4장만 있으면 그중 여유가 있는 한 장을 시험해. 1·2번은 proxy 점수를 만들지 않아. 3번 이후에는 70B가 GPU에 올라 있는 동안 선택한 GPU에서 임베딩 벡터를 만들고, 점수 생성이 끝나면 같은 70B 서버로 판정해.

배정된 GPU 한 장의 전체 UUID를 EMBED_GPU_UUID에 지정해. 전체 작업에 5장 이상이 보이면 기존 70B에 승인된 네 장의 전체 UUID를 LLM_GPU_UUIDS에 쉼표로 연결해 지정해. 부모 CUDA_VISIBLE_DEVICES는 유지해. run_haematologic_suite.sh를 새 출력 폴더에서 실행해. 순서는 1→2→3→4→5(100%)→5(95%)야. 각 실측은 새 70B 서버와 독립 결과를 사용해. 첫 서버에서 E5·BioLORD 시험을 통과한 뒤 같은 선택 GPU에서 점수를 계산해.

GPU 할당 확인·시험에 실패하거나 OOM, 장치 이탈, 70B 종료가 감지되면 후속 실험을 중단해. 집계 전에 장치·메모리·오류 로그와 부분 결과를 지속 저장소에 백업해. 실패 단계와 가능한 GPU 설정을 알려주고, 배정·배치·모델 설정을 바꾸거나 재실행하기 전에 내 결정을 기다려. CPU 임베딩으로 전환하지 마.

5번은 같은 BioLORD·GPU에서 혈액 validation 점수를 한 번 계산해. 정답 양성을 100% 남기는 conservative, 최소 95% 남기는 retain_95를 같은 thresholds.json에 확정해. 두 조건 모두 확정된 자기 임계값으로 새 test 점수 생성·생략·새 70B 판정·저장까지 따로 재. Validation과 임계값 보정은 두 test 타이머 밖이야.

comparison.json에서 실측 6개, 보조 replay 2개, missing_experiments=[], missing_pruning_policies=[]를 확인해. 두 5번 실측은 threshold_source.policy로 식별해. 실측별 호출 수·논문 단위 F1·test_wall_s와 두 5번의 정답 양성 생략 수를 정리해. preparation_wall_s는 두 정책이 공유한 한 번의 준비로 기록해. Replay는 4번 저장 판정에 문서 생략만 적용하므로 새 LLM 요청은 0회이며 시간은 null이야. 같은 파일의 panel_label_topk에서 라벨 RP·P·R·F1@5·10·20도 확인해. 모든 test·validation 점수 JSON의 embedding_device=cuda:0을 확인해. embedding-choice.json, server_cuda_visibility.txt, GPU 시험 로그와 구간별 *_llm_gpu_processes.csv를 보존해. 실행 로그의 실패·잘림·무효 점수도 확인해.

실행 전 GPU 노드와 다른 수신 서버의 백업 경로를 정하고 접근을 확인해. 런처와 별도로 결과 폴더 전체를 10분마다 수신 서버에 동기화해. completed_experiments.log에 각 실측 완료가 찍히거나 런처가 실패·중단되면 즉시 한 번 더 복사해. 수신 쪽에서 성공 시각과 오류를 기록하고, 복사가 실패하면 재시도해. 마지막 replay와 comparison.json까지 생성된 뒤 최종 동기화를 하고 백업 작업을 종료해.

실험이 끝나면 최종 동기화한 결과 폴더 전체를 .tar.gz로 묶어줘. tar -tzf로 1·2번의 라벨별 *_join.csv, 3·4번과 두 5번의 articles.json과 원본 test 점수 JSON, 공유 validation 점수와 thresholds.json, replay·comparison 파일, 서버와 실험 로그·타이머가 들어갔는지 확인해줘. 각 실험의 요약과 생성된 진행 기록도 포함해줘. 나중에 이 원본으로 RP@K와 라벨 F1@K를 재계산할 수 있어야 해.

예약이 끝난 뒤에도 내가 받을 수 있는 기존 저장소에 각 .tar.gz와 .tar.gz.sha256을 같이 복사하고, 내려받을 쪽에서 접근과 체크섬을 확인해줘. 마지막 답에는 내려받을 호스트, 두 파일의 절대경로, 파일 크기·SHA-256, VS Code Remote에서 받을 경로나 로컬 scp 명령을 적어줘. 종료 뒤에 접근 가능한 경로를 확보할 수 없으면 예약이 남아 있을 때 알려줘. 중단되면 같은 방식으로 남은 전체 결과를 보존하고 빠진 파일을 적어줘.
```
