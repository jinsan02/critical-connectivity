# scripts/

실행 진입점: 데이터 생성 · 학습 · 평가 · 스윕 · 분석 (기획서 §16). 로직은 `src/` 에 두고 여기서는 부르기만 한다.

| 스크립트 | 내용 |
| --- | --- |
| `generate_dataset.py` | `configs/data/*.yaml` → 분할 생성 · 해시 대조 |
| `count_params.py` | `configs/model/*.yaml` → 블록 파라미터 대 설계값(±1%) · 임베딩 · 출력층 · Adapter(전체 · 활성) · Router 표 |
| `bench_step.py` | 학습 1 스텝 시간 · VRAM (기본: 배치 256 · fused AdamW · CUDA Graph) |
| `bench_concurrency.py` | 프로세스 k 개 동시 실행의 steps/s 합 (같은 시각 시작, 고정 시간 창) |
| `bench_seed_batch.py` | 한 프로세스 안 Seed K 개 묶음(vmap) 처리량 |
| `train.py` | 실행 하나 학습 + 원장 start · ok/fail 행 (`--phase` · `--exp` 로 run_id 자동, `--set 영역.키=값` 덮어쓰기, 재개 파일 있으면 이어서) |
| `run_queue.py` | 대기열 파일의 실행을 한 줄로 차례대로 (끝난 것은 건너뛰고 중단된 것은 재개). 화면 출력은 `experiments/logs/<대기열>-<시각>.log` 에도 남는다 |
| `collect_outputs.py` | 끝난 run 의 산출물을 모은다: 지표 Parquet 을 `experiments/runs/<run_id>/metrics.parquet` 로 복사, 가중치 목록 · sha256 을 `artifacts.json` 에, 전체 목록 `experiments/ARTIFACTS.tsv` (`run_queue.py` 가 끝날 때 자동 실행) |
| `plot_runs.py` | run 묶음 학습 곡선 그림 → `results/figures/<name>/` (정확도 · $T_{grok}$ · 가중치 노름, 진행 중 run 포함). `--unit` 은 가는 선의 단위 (기본 Seed, P1 은 "lr 시도") |
| `select_configs.py` | run 묶음마다 판정(후보 · 점진형 · 반-Grokking · 지연 없음 · 불안정 · 일반화 안 됨 · 출력 고정)하고 설정 하나를 고른다 (`docs/p1-pilot.md` 9.1) |
| `launch_detached.ps1` | 본체에서 대기열을 SSH 와 분리해 띄운다 (WMI, 로그 `experiments/logs/launch-*.log`, T-013) |
| `measure_ceff.py` | 끝난 run 의 $t_0$ 체크포인트 · Calibration 분할로 유효 연결량(u · b · q, $C_{eff}$, 경로 수)을 재 `experiments/runs/<run_id>/ceff.json` 에 (사전등록 4절) |
| `exp11_measure.py` | EXP-11 MVP: Pythia 공개 체크포인트의 학습 나이테 (층 × 모듈 × head 이동량 · 반복 패턴 탐지 점수 · 로짓 차이) → `--out` 에 CSV · JSON (기획서 §28.6, `env/exp11/README.md`) |
| `exp11_ablate.py` | EXP-11 head mean ablation: A 에서 고른 head 대 무작위 · 층 맞춤 200회 (기획서 §28.5) → `ablation.csv` · `ablation_summary.json` |
| `exp11_figures.py` | EXP-11 그림 R1 · R2 · R3 (측정 CSV 만 읽음) |
| `diag_determinism.py` | 같은 설정 2회 실행의 가중치 비교 · 결정론 모드 · B-5 `_mix` 연산 바꿔 보기 (T-015, 진단 전용) |
| `diag_grad_groups.py` | 초반 스텝 영역별 기울기 · 가중치 노름 (T-014, 진단 전용, 원장 안 씀) |
| `hf_export.py` | Hugging Face 공개용 데이터셋 · 모델 폴더 만들기 (카드는 `docs/hf/`, 업로드는 `hf upload`) |
| `analyze_density.py` | 밀도 실험 분석 보고서 (사전등록 5절: 조건별 · H3 변화점 · H1 동등성 · AFT) → `reports/p2/` · `reports/p4/` |
| `analyze_v2.py` | prereg-v2 확증 분석 보고서: H8 (P3b) · H9 · H1b · H2b (P5) → `reports/v2/` |
| `make_masks.py` | P6 1단계 뒤: 기반 run (L01) 의 간선 중요도로 마스크를 만들고 2단계 대기열 (`p6b.yaml`) 을 쓴다 |
| `analyze_p6.py` | prereg-v2.1 확증 분석 보고서: H5 (P6 중요 경로) → `reports/p6/` |
| `analyze_p7.py` | prereg-v2.2 확증 분석 보고서: H7 (P7 외부 검증, ρ 기울기 동등성) → `reports/p7/` |

측정 기록은 `docs/throughput-YYYYMMDD.md`. 그림 예:

```
python scripts/plot_runs.py --name gate2 --group "R1=p0_r1_*" --group "R2 음성=p0_r2_r1_neg_*" --group "R2 양성=p0_r2_r1_pos_*"
```

`analyze_*.py` · `measure_ceff.py` · `make_masks.py` · `train.py` 는 사전등록 동결 파일이다. 바꾸면 `Deviation:` 트레일러가 필요하다.
