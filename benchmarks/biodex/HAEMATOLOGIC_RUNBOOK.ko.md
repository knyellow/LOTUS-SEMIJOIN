# BioDEX 혈액 패널 실험 1~5 실행

간 패널 실측과 같은 논문·질문·모델을 사용하고, 대상 라벨만 BioDEX 혈액 관련 반응 10개로 바꿉니다. 실행 순서는 **1→2→3→4→5**입니다. 각 실험 전에 같은 설정으로 새 70B 프로세스를 띄우고, 해당 실험이 끝나면 종료합니다.

## 실행 전 확인

| 항목 | 고정 조건 |
| --- | --- |
| 논문 | BioDEX test 앞 250편을 1~5번에 사용합니다. 5번 임계값은 전체 validation 2,886편에서 정합니다. 혈액 패널 정답 양성은 각각 32편과 343편입니다. |
| 질문과 출력 | 기존 `paper` 질문, `fulltext_processed[:8000]`, temperature 0, max output 256. LLM 배치와 조기 종료 워커는 각각 8, Full Join은 논문 10편씩 단일 shard로 처리합니다. |
| LLM | 같은 노드의 **Llama 3.1 70B Instruct Q4_K_M**, llama.cpp b13004(`a105b192`), GPU offload 99, 총 context 65,536, 슬롯 8개, Flash Attention, K·V 캐시 q8_0. 런처가 모델 SHA와 빌드 버전을 검사합니다. |
| Proxy | CPU에서 실험 3은 E5, 4·5는 BioLORD. 이전과 같은 tokenizer와 겹치지 않는 공통 최대 128토큰 초록 조각을 사용하며, 라벨마다 조각 cosine의 최댓값을 사용합니다. |
| Pruning | 실험 5는 validation 양성을 모두 통과시키는 보수적 임계값으로 실측합니다. 최소 95%를 통과시키는 정책은 후속 replay로 계산합니다. 간 패널 임계값을 가져오지 않습니다. |

기존 실측 환경은 Python 3.11.18, PyTorch 2.9.1+cu128, sentence-transformers 3.4.1, transformers 4.57.1, tokenizers 0.22.1, datasets 5.0.1, huggingface-hub 0.36.0, pyarrow 21.0.0, numpy 1.26.4, pandas 2.3.3, litellm 1.80.0입니다. 이 환경을 활성화하고 저장소 루트에서 `python -m pip install --no-deps -e .`를 실행합니다. 런처가 설치된 버전과 실제 LOTUS import 경로를 확인합니다.

전용 노드에서 V100-SXM2 16GB 4장을 할당합니다. 런처는 매번 서버 기동 직후 같은 4장에 서버 PID가 GPU 메모리를 잡았는지 검사합니다. CPU로 기동됐거나 점검 시점에 같은 GPU를 다른 프로세스가 쓰면 중단합니다. 설치 목록·GPU·CPU·RAM·실행 바이너리 해시도 보관합니다.

계산 전에 기존 BioDEX 데이터와 두 임베딩 모델 파일을 같은 사용자·캐시 경로에 준비합니다. E5는 `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`, BioLORD는 `167aab527b238a50ca65224e6319215d2ff4fc9f`입니다. 런처는 다운로드를 막고 실제 데이터 지문을 확인합니다. 각 점수 생성 후에도 입력·초록 조각·모델 revision·tokenizer가 간 패널 실측과 같은지 검사합니다. 캐시에 파일이 없다면 [기존 준비 명령](NEGATIVE_PRUNING_RUNBOOK.ko.md#시간-측정-전-데이터와-모델-파일-준비)으로 미리 준비하세요. 다른 실험의 결과 파일을 준비할 필요는 없습니다.

## 한 번에 실행

Linux에서 변경사항이 커밋된 체크아웃으로 실행합니다. Bash, GNU time, `setsid`, `ss`, `curl`, `nvidia-smi`가 필요합니다. 새 출력 폴더의 부모 폴더는 있어야 하고, 출력 폴더 자체와 TCP 포트 8080은 비어 있어야 합니다. 경로 두 개에는 기존 설치된 실행 파일과 실제 GGUF 파일을 지정합니다.

```bash
bash benchmarks/biodex/run_haematologic_suite.sh \
  /path/to/results/haematologic_run_01 \
  /path/to/llama-server \
  /path/to/Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf
```

| 실험 | 해당 실험의 타이머 안에서 하는 일 | 전체 시간 파일 |
| --- | --- | --- |
| 1. Full Join + Projection | 250편 × 10라벨 평가, 투영, 체크포인트와 결과 저장 | `experiment1_total_wall_s.txt` |
| 2. 고정 순서 + 조기 종료 | 자기 폴더에서 새 판정·저장. 1번의 체크포인트와 판정을 읽지 않습니다. | `experiment2_total_wall_s.txt` |
| 3. E5 정렬 + 조기 종료 | E5 test 점수 생성 → 새 LLM 판정·저장 | `experiment3_workflow/total_wall_s.txt` |
| 4. BioLORD 정렬 + 조기 종료 | BioLORD test 점수 생성 → 새 LLM 판정·저장 | `experiment4_workflow/total_wall_s.txt` |
| 5. BioLORD + 보수적 pruning | BioLORD validation 점수 생성 → 임계값 계산 → 독립 BioLORD test 점수 생성 → 생략과 새 LLM 판정·저장 | `experiment5_conservative_workflow/total_wall_s.txt` |

1~5번의 전체 시간은 각 실험에 필요한 처리와 결과 저장을 한 번에 잰 경과시간입니다. 서버 준비와 상태 확인, 최초 다운로드, 실측 후 replay 및 공통 보고서는 시간 밖입니다. 각 실험의 서버 PID·로그와 판정 결과를 따로 저장합니다. 중단되면 결과 폴더를 보존하고, 새 실측이 필요할 때는 다른 출력 폴더를 사용합니다.

각 실행은 별도 프로세스·체크포인트·점수 파일을 사용합니다. 70B 서버의 이전 요청 KV 캐시도 새 프로세스에 넘어가지 않습니다. 미리 준비한 모델·데이터 파일과 OS 파일 캐시는 같은 장비에서 공유되므로 디스크 캐시나 온도 변동까지 통제하는 측정은 아닙니다. 간 패널은 3→4→5→1→2를 단일 서버 프로세스로 실행했습니다. **새 혈액 패널 안의 실측 시간을 직접 비교하고, 간 패널과의 절대 시간 차이는 참고값으로 표시합니다.**

모두 끝나면 `comparison.json`에서 다섯 live 결과의 `lm_calls`, `vs_labels`, `vs_join_full`, `total_wall_s`를 읽습니다. 두 replay는 4번의 저장 판정에 5번의 임계값을 적용한 보조 결과이므로 `total_wall_s`는 비워 둡니다. `completed_experiments.log`에 다섯 실험이 있는지 확인하고 결과 폴더 전체를 백업합니다.

## 초록 포함 여부 재현

고정된 BioDEX 리비전 `01a5dacdabd144a120af04931a11a99febd48432`의 각 parquet SHA를 검증했습니다. 초록 원문이 `fulltext_processed[:8000]`의 연속 부분 문자열인지 검사했습니다. 공백·대소문자 정규화 없이 검사했고 빈 초록은 세 split 모두 0편입니다.

| 범위 | 초록 전체 포함 | 가장 늦게 끝난 초록 위치 |
| --- | ---: | ---: |
| Test 전체 | 4,249 / 4,249 | 4,339자 |
| Validation 전체 | 2,886 / 2,886 | 5,270자 |
| Train 전체 | 11,543 / 11,543 | 4,746자 |

Test 앞 250편도 250/250편입니다. Proxy에 넣은 초록은 실험 논문의 LLM 본문에도 들어 있습니다. 약물 부작용 판정에 필요한 모든 근거가 앞 8,000자 안에 있는지까지는 별도 확인이 필요합니다. Train은 포함 여부 확인용이며 실험 1~5는 사용하지 않습니다.

```bash
(
  set -e
  for split in test validation train; do
    python benchmarks/biodex/audit_abstract_containment.py --split "$split" \
      --output-dir "/path/to/audit/$split" --check-reference
  done
)
```

세 분할 모두 요약과 논문별 CSV의 SHA를 비교하며 test는 기존 PR의 CSV 행도 직접 비교합니다. 미리 받은 parquet를 사용하려면 `--parquet PATH`를 지정합니다. Train은 파일명 순서대로 두 번 지정합니다. [검증 기록](evidence/abstract_containment/)
