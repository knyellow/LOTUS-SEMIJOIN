# BioDEX FDJ 후보 필터와 조기 종료 비교

같은 후보 파일과 라벨 순서를 사용해, FDJ 방식으로 후보를 줄인 뒤에도 첫 매칭에서 멈추면 LLM 평가가 얼마나 더 줄어드는지 측정합니다.

| 조건 | 실행 방식 |
|---|---|
| `all` 대조군 | 필터가 남긴 후보 쌍을 모두 평가합니다. 하나라도 매칭된 논문을 반환합니다. |
| `first` 실험군 | 같은 후보를 같은 순서로 평가합니다. 첫 매칭에서 해당 논문의 평가를 끝냅니다. |

간손상 라벨 10개와 기존 `paper` 질문을 사용합니다. 필터와 최종 LLM 판정에는 동일한 본문 앞 8,000자를 사용합니다. 필터는 고정된 영문 표현과 동의어의 구문·토큰 일치 점수로 후보를 고릅니다. 본문이 비었거나 특징을 추출할 수 없으면 해당 논문의 후보를 모두 유지합니다. 이 실험은 FDJ의 후보 가지치기 아이디어를 적용한 것으로, 논문의 자동 규칙 학습이나 통계적 품질 보장을 구현 범위에 포함하지 않습니다. [FDJ 논문](https://arxiv.org/html/2512.05399v1)

## 실행

저장소 루트에서 Python 3.10~3.12의 기존 LOTUS 실험 환경을 사용합니다. 새 환경이 필요하면 활성화된 가상환경에 `python -m pip install -e . datasets`로 설치합니다. 준비는 BioDEX 데이터에 접근할 수 있어야 하며, 실측에는 팀의 LLM 서버가 필요합니다.

```bash
export REACTION_SET=liver
export PROMPT=paper
R="$(mktemp -d "${TMPDIR:-/tmp}/lotus-fdj.XXXXXX")"
printf '실험 결과 폴더 %s\n' "$R"

python benchmarks/biodex/fdj_semijoin.py prepare \
  --n-articles 250 --target-retention 1.0 --output "$R/candidates.json"
```

준비 단계는 고정 버전의 validation 전체에서 라벨이 하나 이상 남는 정답 양성 논문의 비율을 계산합니다. 목표 비율을 만족하는 가장 높은 임계값을 고른 뒤 고정된 test 데이터의 첫 250편에 적용합니다. 임계값이 0이면 모든 후보가 유지됩니다. 작은 개발용 검증에서는 새 결과 폴더를 사용하고 `prepare`에 `--split train --n-articles 30`을 지정합니다.

후보 가지치기가 작동하는 조건도 검증하려면, 별도 개발 실험에서 `--split train --n-articles 30 --target-retention 0.90`을 사용할 수 있습니다. 각 실험의 보존 목표는 test 결과를 읽기 전에 정합니다. 보수적 기본값에서 임계값이 0이면 그 조건은 조기 종료의 효과를 확인하는 데 사용할 수 있습니다.

초기 후보 필터 확인에서 보존 목표 100%는 test의 2,500쌍을 모두 유지했습니다. 목표 90%는 validation 양성 논문 136편 중 123편에 정답 후보를 남겼고, test에서는 1,239쌍을 유지하면서 정답 양성 논문 10편 중 2편의 정답 후보를 모두 제거했습니다. 이 수치는 어휘 필터의 동작을 확인한 결과이며, LLM 판정 품질과 실제 실행 시간은 아래 절차에서 측정합니다.

실측 전에 `LLM_MODEL`을 `hosted_vllm/<팀 서버의 실제 모델 ID>`로 설정합니다. 서버 주소와 동시성 설정은 두 실행에서 동일하게 유지합니다.

```bash
: "${LLM_MODEL:?팀 서버의 실제 모델 ID를 LLM_MODEL에 설정하세요}"
export LLM_MODEL
export LLM_API_BASE="${LLM_API_BASE:-http://127.0.0.1:8080/v1}"
export EARLY_WORKERS="${EARLY_WORKERS:-8}"
export LLM_BATCH="${LLM_BATCH:-8}"

python benchmarks/biodex/fdj_semijoin.py run \
  --candidates "$R/candidates.json" --mode all --output-dir "$R/all"

python benchmarks/biodex/fdj_semijoin.py report \
  --candidates "$R/candidates.json" --all-run "$R/all" \
  --output "$R/replay-comparison.json"
```

첫 보고서는 대조군에 저장된 쌍별 판정을 재생합니다. LLM 호출 없이 조기 종료에서 반환할 논문 ID와 평가 쌍 수를 계산합니다. 실측 호출 수와 실행 시간을 비교하려면 `first`도 실행합니다.

```bash
python benchmarks/biodex/fdj_semijoin.py run \
  --candidates "$R/candidates.json" --mode first --output-dir "$R/first"

python benchmarks/biodex/fdj_semijoin.py report \
  --candidates "$R/candidates.json" --all-run "$R/all" --first-run "$R/first" \
  --output "$R/live-comparison.json"
```

각 실측 폴더에는 설정을 담은 `manifest.json`, 논문별 판정을 담은 `progress.jsonl`, 집계 결과인 `summary.json`이 남습니다. 중단된 실행은 동일한 후보 파일, 모델 설정과 출력 폴더로 같은 `run` 명령을 다시 호출하면 완료된 논문 이후부터 재개합니다. 전체 시간 비교에는 처음부터 완료된 실행을 사용합니다. 후보 파일과 실측·재생 보고서는 해당 실행 폴더와 함께 보관합니다.

## 결과 해석

- **가지치기로 생략한 쌍**인 `pairs_removed_by_filter`는 필터 전 `unfiltered_pairs`에서 필터 통과 쌍 수 `candidate_pairs`를 뺀 값입니다. 250편과 라벨 10개를 쓰면 전체는 2,500쌍입니다.
- **조기 종료로 추가 생략한 쌍**인 `pairs_saved_by_early_stop`을 확인합니다. `all`과 `replay_first`의 `selected_article_ids`는 일치해야 합니다. 별도로 평가한 `live_first`에서 판정이 달라지면 선택 ID와 품질 지표를 확인합니다.
- **논문 단위 품질**은 `vs_labels`의 BioDEX 라벨 기준 F1·재현율과 `gold_positive_articles_without_candidate`로 비교합니다. 후자는 정답 라벨 후보가 모두 제거된 양성 논문 수입니다. Validation 보존율은 그 분할에서 관측된 수치입니다.
- **비용과 실행 시간**은 논리적 평가 쌍 수인 `llm_calls`, 서버가 제공한 `usage`의 토큰 수, LLM 평가 경과 시간인 `evaluation_time_s`를 확인합니다. `run_time_s`는 설정과 데이터 읽기를 포함한 내부 타이머이며, `total_with_preparation_time_s`는 여기에 공통 후보 준비 시간을 합산합니다. 재개된 실행과 재생에는 전체 시간 수치를 붙이지 않습니다. 별도 실측 간에는 같은 서버 캐시 초기화 절차를 적용하거나 캐시 상태를 기록합니다.
