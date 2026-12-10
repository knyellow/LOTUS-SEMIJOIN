# BioDEX 간 · 실제 실행조건과 코드 버전

이 표는 기존 결과를 만든 실행의 조건입니다. 실행 커밋은 아래의 저장소 코드 버전이며, 결과 문서를 추가한 PR 커밋과 구분합니다.

| 확인할 항목 | 기록된 조건 |
| --- | --- |
| 본 실험일 / 순서 | 2026-12-05 / 3→4→5→1→2 |
| 실험을 실행한 저장소 커밋 | 37b39f9 |
| LLM과 양자화 | Meta-Llama-3.1-70B-Instruct · Q4_K_M GGUF |
| 실제 추론 서버 | llama.cpp b13004 · a105b1924 |
| 70B가 사용한 GPU | V100-SXM2-16GB × 4장 |
| 본 실험의 임베딩 장치 | CPU · 1·2번은 정렬용 점수 계산 없음, CPU E5 초기화는 포함 |
| 임베딩 모델 | 3번 E5-base-v2 / 4·5번 BioLORD-2023 |
| CPU / 시스템 RAM | Xeon E5-2667 v4 × 2 · 16코어/32스레드 / 약 125 GiB |
| LLM 요청 설정 | temperature 0 · 최대 출력 256토큰 · workers 8 · LLM batch 8 |
| 서버 재시작과 캐시 | 동일 70B 프로세스 유지 · 다음 실험으로 prompt cache가 이어질 수 있음 |
| NVIDIA 드라이버 | 550.163.01 |
| Test / validation | 250개(정답 양성 10개) / 2,886개 |
| 70B / 임베딩에 넣은 내용 | 70B는 fulltext_processed 앞 8,000자 / 임베딩은 abstract 전체 |
| 공통 조각과 점수 | 128토큰 예산 · 겹침 없음 · 벡터 정규화 · 후보별 조각 cosine 최댓값 |
| 5번 정책과 측정 횟수 | 조건별 1회 · 보수적 정책만 70B 실측 · 95%는 저장 판정 replay |

[실행 당시 코드](https://github.com/knyellow/LOTUS-SEMIJOIN/tree/37b39f9324b05bbf78ae1bb18d96389548f3902c) · [조건·모델 revision·원본 해시](execution_conditions.json) · [설정 파일에서 추출한 근거](configuration_evidence.json)

클라이언트 모델 이름은 `hosted_vllm/llama3.1-70b`입니다. 저장한 실행 명령과 버전 기록에서 실제 서버가 llama.cpp였음을 확인했습니다. 3번 이후의 생성 설정은 manifest에 직접 기록됐고, 1·2번은 저장된 실행 커밋과 시작 설정을 대조한 값입니다.

## 재현용 세부 설정

- 실제 GGUF 파일은 `Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf`입니다.
- 세 작업의 모델 파일 SHA-256은 `f775c87029be95fb41df9e2882e6e938b73121c30ffc235ac6b6b880add49aa5`로 같습니다.
- 모델 출처는 `bartowski/Meta-Llama-3.1-70B-Instruct-GGUF`, revision은 `83fb6e83d0a8aada42d499259bc929d922e9a558`입니다. 간 서버 설정에 남은 출처이며 이후 두 작업도 같은 가중치 해시를 사용했습니다.
- llama.cpp 소스 revision은 `a105b192467c08611c1a00aec4f322bb947275ee`입니다. 서버 실행 파일 SHA-256은 `d4a36c193fecd3e0ff89a786bbb69b14d76360a5c7313b0b9d5ff5ed3fe4c9b2`입니다.
- 서버의 주요 실행 옵션은 아래와 같습니다. `-c 65536`은 서버 전체 context이며 8개 slot의 각 context는 8,192토큰입니다. 이 값과 문서 앞 8,000자라는 입력 길이는 다른 단위입니다.

```text
-ngl 99 -c 65536 --parallel 8 -fa on -ctk q8_0 -ctv q8_0 --no-jinja --chat-template llama3
```

| 임베딩 | 가중치 revision | 입력 접두어 |
| --- | --- |
| intfloat/e5-base-v2 | `f52bf8ec8c7124536f0efb74aca902b2995e5bcd` | 문서 `passage: ` / 후보 `query: ` |
| FremyCompany/BioLORD-2023 | `167aab527b238a50ca65224e6319215d2ff4fc9f` | 문서 `(없음)` / 후보 `(없음)` |

E5의 모델 입력 상한은 512토큰이고 BioLORD는 128토큰입니다. 이 실험의 조각은 특수 토큰과 접두어가 들어갈 자리를 포함해 128토큰 예산에 맞춥니다. 조각 단위 정책과 각 토크나이저 해시는 점수 파일의 scorer에 남아 있습니다.

고정 후보 순서 · Drug-induced liver injury → Hepatic function abnormal → Hepatotoxicity → Liver injury → Hepatic failure → Hepatic enzyme increased → Acute hepatic failure → Hepatitis → Immune-mediated hepatitis → Hepatic necrosis

## 자료와 버전의 확인 범위

입력 test SHA-256은 `99d513bb00a15beae699300cd3b010c10de521f6339a9ed7f4af22f19ce8ce47`, validation은 `18055c2fb311a5a5fd06343dfc4a3865cfea245862448bc3470e964406d3be95`입니다. 이 해시는 입력·정답 구성이 일치하는지 대조하는 데 사용합니다.

BioDEX 공개 원자료를 대조한 revision은 `01a5dacdabd144a120af04931a11a99febd48432`입니다. 원래 score/manifest에는 데이터셋 revision 문자열을 별도로 저장하지 않았으므로 실측 입력 해시와 함께 확인합니다. 간·혈액은 같은 test 250편과 같은 validation 2,886편을 쓰며 후보 반응 패널이 다릅니다.

고정 원자료 test 4,249편에서 빈 초록은 0편이며, abstract 원문 전체가 fulltext_processed[:8000]에 포함됐습니다. 따라서 시험 앞 250편에서도 proxy에 쓰인 초록 전체를 LLM이 함께 볼 수 있었습니다. [재현 스크립트와 확인 자료](../../../../biodex/evidence/abstract_containment/README.ko.md)

간 3번 준비에서 작업 트리 확인 기록이 있고 1·2번 시작 기록에서는 HEAD 일치를 확인했습니다. 1·2번 출력에는 실행별 입력 해시가 없습니다.

Python · Python 3.11.18. 주요 패키지 · datasets==5.0.1 / huggingface-hub==0.36.0 / litellm==1.80.0 / numpy==1.26.4 / pandas==2.3.3 / sentence-transformers==3.4.1 / torch==2.9.1 / transformers==4.57.1.

요청별 seed·top_p·cache_prompt 값과 서버의 batch/ubatch 기본값은 별도로 수집되지 않았습니다. temperature 0인 독립 실행에서도 판정이 달라진 문서가 있어, 반복 실행의 결과가 항상 같다고 가정하지 않습니다.

## 시간을 비교할 때 함께 볼 조건

모델·데이터 다운로드와 사전 캐시 준비, 70B 서버 기동·연결 점검은 test 타이머 앞에서 진행했습니다. 1·2번은 정렬용 벡터·유사도를 계산하지 않지만 공통 실행기의 CPU E5 모델 초기화가 외부 타이머 안에 포함됩니다. 3번 이후도 점수 생성 명령 안의 모델 로딩·임베딩·유사도 계산 시간이 포함됩니다. 5번은 당시 전체 시간에 validation 점수와 임계값 결정이 함께 들어갔으므로, test 비교표에서는 그 외부 명령 시간을 뺀 추정을 사용합니다.

V100 보조 측정은 70B가 실행되지 않은 상태에서 임베딩 점수만 다시 계산한 기록입니다. 간 보조 측정은 12월 8일 70B 기동 전에 진행했습니다. 간 5번 전용 V100 test 기록이 없어 4번 BioLORD test 시간을 대입했습니다. CPU 본 실험과 GPU·70B 동시 실행을 직접 비교한 실측으로 해석할 수는 없습니다.

간과 12월 8일 실행은 저장소 코드·서버 실행 파일·GPU 드라이버·캐시 초기 상태가 다릅니다. 같은 GGUF와 같은 GPU 모델을 사용했다는 사실만으로 서로 다른 벤치마크의 절대 시간을 알고리즘 효과로 비교하기는 어렵습니다. 호출 수·품질·시간 효과는 같은 벤치마크 안의 대조군을 기준으로 읽습니다.

각 항목의 원본 파일명·SHA-256은 configuration_evidence.json에 남겼습니다. 이 파일은 서버 경로와 식별자를 가린 설정 발췌이며, 원래 파일 전체를 보관한 것으로 해석하지 않습니다.
