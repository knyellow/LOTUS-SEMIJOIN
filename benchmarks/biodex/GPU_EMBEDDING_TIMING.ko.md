# 과거 CPU 실측 분석용 · GPU 단독 임베딩 시간 측정

이 문서는 과거 CPU 실측과 비교할 GPU 단독 시간을 별도로 요청받았을 때 사용합니다. **PR #9의 세 벤치마크 17회 본 실측은 [통합 실행 요청](../SERVER_AI_ALL_BENCHMARKS.ko.md)을 따릅니다.** 본 실측에서는 70B가 GPU에 올라 있는 상태에서 인코더도 GPU로 실행하며 그 시간을 직접 측정합니다.

아래는 과거 BioDEX 입력으로 점수 생성만 세 조건 각 1회 측정하는 별도 절차입니다. 70B 없는 GPU 단독 시간이며, GPU·70B 동시 상주 본 실측 시간과 구분합니다.

| 측정 | 모델 | 대상 |
| --- | --- | --- |
| E5 test | `intfloat/e5-base-v2` (`f52bf8ec8c7124536f0efb74aca902b2995e5bcd`) | test 앞 250편 |
| BioLORD test | `FremyCompany/BioLORD-2023` (`167aab527b238a50ca65224e6319215d2ff4fc9f`) | 같은 test 250편 |
| BioLORD validation | 같은 BioLORD | validation 전체 2,886편 |

## 준비

- 이 문서가 있는 커밋에서 원래 실험의 `score` 경로를 사용합니다. 기존 LOTUS Python 환경을 활성화하고 저장소 루트에서 진행합니다. 환경이 없다면 [서버 실행 절차의 Python 환경 준비](NEGATIVE_PRUNING_RUNBOOK.ko.md)를 참고합니다. 이 측정은 아래 `score` 명령만으로 진행합니다.
- 현재 작업에 배정된 GPU 한 장을 사용합니다. 70B를 띄우기 전이나 다른 프로세스와 공유하지 않는 GPU에서 측정합니다. 작업의 GPU 할당 범위 안에서 한 장만 보이도록 설정하고, 세 실행에 같은 장치를 사용합니다. CUDA 확인이 실패하면 원인과 로그를 기록합니다.
- 측정에 쓸 같은 환경에서 BioDEX-Reactions test·validation과 두 모델의 가중치·토크나이저 캐시를 미리 준비합니다. 아래 명령은 오프라인 캐시를 사용합니다. `score`에는 revision 인자가 없으므로 캐시가 위 revision을 가리키는지 확인하고, 측정 후 JSON의 revision과 입력 해시를 대조합니다.
- 기존과 같은 liver 라벨 10개, 공통 128토큰 이내 초록 조각, 겹침 없음, 배치 크기 64, 기존 모델 정밀도를 유지합니다. 결과 보관 위치를 `GPU_SCORE_OUT_ROOT`로 지정합니다.

## 실행

```bash
set -euo pipefail
: "${GPU_SCORE_OUT_ROOT:?결과를 보관할 디렉터리 경로를 지정하세요}"
export REACTION_SET=liver PROMPT=paper HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$GPU_SCORE_OUT_ROOT"
R=$(mktemp -d "$GPU_SCORE_OUT_ROOT/gpu_score_timing_XXXXXX")
printf '결과 폴더: %s\n' "$R"

{
  git rev-parse HEAD
  printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-<unset>}"
  python - <<'PY'
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("현재 작업에 배정된 GPU 한 장이 보여야 합니다.")
gpu = torch.cuda.get_device_properties(0)
torch.ones(1, device="cuda:0").item()
print(f"PyTorch={torch.__version__} CUDA={torch.version.cuda}")
print(f"cuda:0={gpu.name} UUID={getattr(gpu, 'uuid', 'unavailable')}")
PY
} > "$R/environment.log" 2>&1

measure_score() {
  local name=$1
  shift
  /usr/bin/time -f '%e' -o "$R/${name}_wall_s.txt" \
    python benchmarks/biodex/semijoin_pruning.py score \
      --device cuda:0 --output "$R/$name.json" "$@" > "$R/$name.log" 2>&1
}

measure_score test_e5 --model e5 --split test --n-articles 250
measure_score test_biolord --model biolord --split test --n-articles 250
measure_score validation_biolord --model biolord --split validation
```

## 결과 확인과 전달

1. JSON에서 `embedding_device`가 `cuda:0`인지, 모델 revision이 위 표와 같은지 확인합니다. Test는 각각 250편·710조각, validation은 2,886편·8,145조각입니다. 로그의 `null_scores`를 함께 보고하고, 차이가 있으면 원인을 확인할 때까지 기존 실험과의 직접 비교를 보류합니다.
2. 기존 CPU 점수 파일이 있으면 `input_sha256`, `chunks_sha256`, `scorer`의 모델·토크나이저 정보와 라벨 목록을 대조합니다. 원본이 없으면 아래 해시로 입력과 분할을 확인할 수 있습니다.
3. 아래 표를 채워 전달합니다. 각 점수 JSON, `*_wall_s.txt`, 실행 로그, `environment.log`가 들어 있는 결과 폴더의 경로도 함께 적습니다.

| 측정 | 전체 점수 생성(초) | `embedding_time_s`(초) | 점수 파일과 로그 |
| --- | ---: | ---: | --- |
| E5 test | | | `test_e5.*`, `test_e5_wall_s.txt` |
| BioLORD test | | | `test_biolord.*`, `test_biolord_wall_s.txt` |
| BioLORD validation | | | `validation_biolord.*`, `validation_biolord_wall_s.txt` |

표는 점수 생성 명령의 시작부터 JSON 저장과 프로세스 종료까지 잰 값입니다. 내부 `embedding_time_s`에는 모델·토크나이저 로딩, 초록 분할, 임베딩, 유사도 계산이 포함됩니다. 이전 실측의 5번 test 시간을 추정할 때는 전체 시간에서 validation 점수 생성과 임계값 보정을 뺀 후, CPU test 점수 생성 시간만 GPU 단독 시간으로 교체합니다. 정책별 test 처리의 직접 측정은 각 5번 live 실험을 사용합니다. [구간별 시간 확인](NEGATIVE_PRUNING_RUNBOOK.ko.md#시간과-순위-확인)

<details>
<summary>2026-12-05 서버 실행의 입력·초록 조각 해시</summary>

| 대상 | `input_sha256` | `chunks_sha256` |
| --- | --- | --- |
| test 앞 250편 | `99d513bb00a15beae699300cd3b010c10de521f6339a9ed7f4af22f19ce8ce47` | `90aa22708f9a3ac0ec5c620265c3ef38df187cca22eaa161da1684eb04df3d87` |
| validation 전체 | `18055c2fb311a5a5fd06343dfc4a3865cfea245862448bc3470e964406d3be95` | `044a4605a6e7f18611fa47b2805488ae22bce7743175924c663cc2ba7b33eeea` |

</details>
