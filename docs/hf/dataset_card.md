---
license: cc-by-4.0
language:
- en
- ko
pretty_name: Critical Connectivity — 525 grokking runs on modular addition
size_categories:
- 100K<n<1M
task_categories:
- other
tags:
- grokking
- training-dynamics
- modular-arithmetic
- mixture-of-experts
- preregistration
configs:
- config_name: runs
  data_files: data/runs.parquet
  default: true
- config_name: curves
  data_files: data/curves.parquet
---

# Critical Connectivity — grokking runs (525)

Training records of every run in the *critical-connectivity* study: does the density of
connections between small models (ρ) set when a 64M-parameter cluster generalizes
("groks") on modular addition? Source code, preregistrations and reports:
<https://github.com/jinsan02/critical-connectivity>.

한국어 요약: 모듈러 덧셈에서 작은 모델 8개 사이 연결 밀도 ρ 가 Grokking 시점을 정하는지 본 실험의
run 525회 전체 기록이다 (원장 · 학습 곡선 · 설정). 사전등록 4판으로 판정했고 결과는 저장소 `reports/final/` 에 있다.

## What is in it

| File | Rows | Content |
| --- | ---: | --- |
| `data/runs.parquet` (config `runs`) | 525 | One row per finished run: ledger columns (phase, architecture, ρ, router, seeds, `t_mem`, `t_grok`, censoring, final accuracies, speed, git commit, config/env hashes) and the full run `config` as a JSON string |
| `data/curves.parquet` (config `curves`) | one row per evaluation | Learning curves, evaluated every 100 steps: batch/train/eval loss and accuracy, weight norm, wall time, events, and for routed models router entropy, load-balance loss and per-layer block usage |
| `data/ledger.tsv` | all | The append-only ledger as written during the runs (start and ok rows) |
| `data/exp11/` | — | Side experiment EXP-11 on public Pythia-160M-deduped checkpoints: induction-score per head (`heads.csv`), repeat-copy behaviour (`behavior.csv`), parameter movement (`params.csv`), head mean-ablation with 200 random controls (`ablation.csv`, `ablation_summary.json`) |

Column definitions follow `docs/LEDGER_SCHEMA.md` in the repository. `t_grok` is empty and
`censored = 1` when a run did not grok before its step limit.

## Runs

| Phase | Purpose | Architectures (`arch`) | Runs |
| --- | --- | --- | ---: |
| P0 | Reproduction anchor and negative/positive controls | `r1` | 16 |
| P1 | Pilot: pick lr · init · weight decay per architecture (12 settings) | `dense8m` `dense64m` `dense64m8l` `ens8x8m` `pmix` `cross` `crosshash` | 84 |
| P2 | Density sweep ρ ∈ {0 … 1}, 3 seeds | `cross` `pmix` | 60 |
| P3 | Router type sweep; P3b forced router-0 split k ∈ {1, 2, 8} | `crossrand` `crosshash` `cross` | 75 |
| P4 | Confirmatory: ρ 6.1 – 9.9 %, 20 seeds | `cross` `pmix` | 160 |
| P5 | Adapter rank sweep at ρ 6.1 % | `cross` `pmix` | 60 |
| P6 | Edge-importance masks (fixed random router) | `crossrand` | 45 |
| P7 | External task, p = 113 (lockbox) | `cross` | 25 |

Task: `a + b mod p`, p = 97 (train 40 %), external check p = 113. All main models have a
~64M parameter budget; `cross` = 8 small models with a learned top-1 router and low-rank
adapters on allowed cross edges, `crossrand` / `crosshash` = same with a fixed random / hash
router, `pmix` = 8 parallel chains that mix through adapters (no routing). ρ is the fraction
of the 392 candidate cross edges that are open.

## Findings (short)

None of the eight confirmatory hypotheses was supported. The ρ effect depends on the router
(slope of log T_grok on log ρ: learned −2.00, fixed random −0.85, hash −0.04, `pmix` +0.02)
and kept its direction on p = 113 (−1.25). Full verdicts: `reports/final/README.md`.

## Caveats

- `pmix` runs are not bit-reproducible: the mixing step uses CUDA `index_add` (atomic adds),
  so the same seed gives slightly different curves (TROUBLESHOOTING T-015). `cross*` runs are
  bit-reproducible.
- Pilot (P1) settings were chosen from one seed per architecture.
- Weights are not in this dataset. Checkpoints of 16 selected runs are in
  [`haribomalibu/critical-connectivity-checkpoints`](https://huggingface.co/haribomalibu/critical-connectivity-checkpoints);
  the rest stay on the author's disk, listed with sha256 in `experiments/ARTIFACTS.tsv`.

## License

CC BY 4.0 (the repository's documentation license). EXP-11 numbers are measurements of
`EleutherAI/pythia-160m-deduped` (Apache-2.0); no Pythia weights are included.
