# 사전등록 v2 — P3b · P5 · P6 · P7

[`preregistration.md`](preregistration.md) (`prereg-v1`) 의 뒤를 잇는다. v1 의 판정(H3 · H2 지지 안 됨, H1 판정 불가, [`../reports/p4/README.md`](../reports/p4/README.md))은 바꾸지 않는다. 이 문서는 그 뒤 단계(P3b · P5 · P6 · P7)의 가설과 분석을 자료를 보기 전에 정한다. 확정되면 7절의 분석 코드와 함께 태그 `prereg-v2` 로 동결한다.

> **상태: 확정 (2026-12-02).** 9절의 결정 7개를 사람이 정했다 (모두 권장안 ★). 이 판과 7절의 P3b · P5 분석 코드를 태그 `prereg-v2` 로 동결한다. P6 (H5) 분석 코드는 P6 전에 `prereg-v2.1`, P7 (H7) 은 lockbox 를 열기 전에 `prereg-v2.2` 로 따로 동결한다 (v1 8절-2 와 같은 방식). 동결 뒤 바뀌는 것은 [`deviation_log.md`](deviation_log.md) 에 적는다.

## 0. 자료 상태 (투명성)

| 단계 | 실행 | 이 문서와의 관계 |
| --- | --- | --- |
| P0 ~ P4 | 364회 + P0 16회, 끝남 | **모두 열어 봤다.** v2 가설은 이 자료에서 나왔다 (특히 $n_{eff}$ 는 P3 에서 찾고 P4 에서 재현). 그래서 v2 의 확증 판정에는 쓰지 않는다 |
| EXP-11 (Pythia) | 측정 끝남 | 별도 과제. v2 범위 밖 |
| P3b · P5 · P6 · P7 | 아직 없음 | 태그 뒤 시작. P7 자료는 lockbox (4절) |

## 1. v1 결과에서 바뀐 질문

v1 의 두 주 가설이 지지되지 않았다. 밀도 효과는 계단이 아니라 완만한 기울기였고(x 계수 −0.586), $C_{eff}$ 는 ρ · 아키텍처를 넘는 설명력이 없었다. 반면 두 신호가 남았다.

- **아키텍처 차이가 밀도 차이보다 크다.** 같은 ρ 에서 B-5 는 학습 Router Cross-Model 보다 약 6배 빠르다 (시간 비 ×0.16).
- **Router 의 초기 분배 $n_{eff}$ 가 시점을 설명한다.** 처음 1,000 스텝에 입력을 여러 체인에 고르게 나눈 run 일수록 늦다 (P4 새 자료 80회에서 계수 +1.21, CI +0.40 ~ +1.86).

그래서 v2 는 질문을 **"$C_{eff}$ 가 임계점을 예측하는가"** 에서 **"연결 구조 효과는 어디서 오는가: Router 분배 · 전달 차원 · 중요 경로"** 로 옮긴다 (결정 9-1).

## 2. 가설과 위계

| 위계 | 가설 | 사전 예측 | 기각 조건 | 자료 |
| --- | --- | --- | --- | --- |
| 주 (확증) | **H8** Router 분배 | 첫 Router 의 분배를 체인 k 개로 강제하면 k 가 클수록 $T_{grok}$ 이 늦다 | log2 k 의 AFT 계수 95% CI 하한 ≤ 0, 또는 Holm 보정 후 유의하지 않음 | P3b |
| 주 (확증) | **H5** 중요 경로 | 같은 ρ 에서 중요 경로 마스크가 무작위 마스크보다 빨리 Grokking 한다 | 마스크 종류 AFT 계수(시간 비) 95% CI 상한 ≥ 1, 또는 Holm 보정 후 유의하지 않음 | P6 |
| 부 (확증) | **H9** 전달 차원 | Adapter rank 가 작을수록 $T_{grok}$ 이 늦다 (P(G) 는 낮다) | log2 rank 의 AFT 계수 95% CI 상한 ≥ 0 | P5 (Cross-Model) |
| 부 (확증) | **H2b** (결정 9-2) | $C_{eff}$ 가 ρ · 아키텍처 · $n_{eff}$ 를 넘어 C-index 를 높인다 | Δ C-index 95% CI 하한 ≤ 0 | P5 |
| 부 (확증) | **H7** Data Collapse | 정규화한 P(G) 곡선이 과제 · p 사이에 겹친다 | 순열 검정 p ≥ 0.05 | P7 (lockbox) |
| 탐색 | H1b | P5 에서 B-5 와 Cross-Model 의 rank 효과 비교 | — (효과 크기 · CI 만) | P5 |
| 탐색 | 불안정 | 학습 Router Cross-Model 의 Train 붕괴 · 반-Grokking 비율이 무엇과 함께 가는가 | — | 전체 |

- 주 가설 H8 · H5 를 한 가족으로 Holm 보정(α = 0.05)한다. 부 가설은 각각 α = 0.05, 보정 없이 보고한다. 탐색은 효과 크기와 CI 만.
- H3 · H2 · H1 은 다시 검정하지 않는다. 같은 자료로 다시 묻는 것은 v1 판정을 뒤집는 일이 되기 때문이다.
- 귀무가설(§3.3)은 그대로다.

## 3. 설계

공통: 과제 D01 (add mod 97, `configs/data/add97.yaml`), 학습 설정은 v1 2절과 같다 ($S_{\max}$ 100,000, 지속 창 · 확인 연장 같음). L1 사건 정의는 v1 3절을 그대로 쓴다. 반복은 `mask_seed` × `init_seed` 로 두고 군집은 `mask_seed` 다.

| 단계 | 조건 | 반복 | run | GPU 어림 |
| --- | --- | --- | --- | --- |
| **P3b** Router 분배 고정 | 학습 Router Cross-Model, ρ 0, 처음 1,000 학습 스텝 동안 첫 Router 의 분배를 체인 k ∈ {1, 2, 8} 개로 강제하고 그 뒤 푼다 (결정 9-3). `configs/queue/p3b.yaml`, run_id `p3_exp04_cross_k<k>_…` | 5 (`init_seed` 0~4, `mask_seed` 0) | 15 | 약 5시간 |
| **P5** 전달 차원 (EXP-03) | Adapter rank ∈ {16, 32, 64, 128, 256, 288} × {Cross-Model, B-5} (결정 9-4), ρ 6.1% (결정 9-5). `configs/queue/p5.yaml`, run_id `p5_exp03_<arch>_rk<rank>_…`, Seed s = `init_seed` = `mask_seed` | 5 | 60 | 약 15 ~ 20시간 |
| **P6** 중요 경로 (EXP-05) | 기반: 해시 Router Cross-Model ★ (결정 9-6). Grokking 한 run 의 간선 중요도(4절 $q_e$)로 상위 ρ 마스크 vs 같은 ρ 무작위 마스크, 같은 초기 가중치로 되감아 학습 | 6 마스크 × 5 | 30 | 약 12 ~ 15시간 |
| **P7** 외부 검증 | p = 113 ★ 먼저 (결정 9-7). ρ 5개 × 5 | 5 | 25 | 약 10시간 |

- P3b 의 강제 분배 (`src/models/cross_model.py` `force_k`): 강제 기간에 Router 0 의 선택을 블록 0 ~ k−1 중 (a·31 + b) mod k 번째로 바꾼다. 게이트는 그 블록의 Router 확률이라 Router 는 계속 학습된다. 기간은 기울기를 계산하는 학습 forward 횟수로 센다 (`force_count`, 평가 forward 는 세지 않고, 강제 기간의 평가도 강제 분배로 한다). ρ 0 이라 첫 층의 선택이 곧 체인이다. k = 8 은 '모든 체인에 고르게' 로, P4 에서 늦었던 쪽이다.
- P5 의 ρ: v1 에서 변화점이 없었으므로 "임계 부근" 을 쓸 수 없다. ★ **ρ 6.1% (교차 간선 24개)**: P4 에서 Cross-Model P(G) 가 0.75 로 가장 낮아 rank 효과가 보일 여지가 크다. 대안은 ρ 100% (안정, 효과는 작을 수 있음).
- P6 스냅샷: 되감기 시점(초기 가중치는 `init_seed` 로 다시 만든다)과 최종 체크포인트만 저장한다. 원안(5K 마다)은 약 80GB 다.
- GPU 어림은 P1 ~ P4 실측 속도 기준이다. Gate 1 공식 측정 뒤 다시 적는다 (deviation 아님, v1 8절-4 와 같다).

## 4. Lockbox (RULES 3)

- ★ **P7 외부 검증 자료 전체**를 git 밖에 둔다: p = 113 분할(`split_seed`), 검증 Seed, (나중에 할 경우) D04 · Stitched 설정.
- H7 정규화 변수(밀도 좌표의 이동 · 척도)는 P2 ∪ P4 의 add97 자료로만 적합해 이 문서와 함께 동결한다. 그다음에 lockbox 를 연다. 열면 태그 `lockbox-opened` 를 남긴다.
- 대안: 검증 Seed 만 lockbox 에 둔다 (더 가볍지만 설정을 보고 분석을 바꿀 여지가 남는다).

## 5. 분석 절차

### 5.1 H8 (P3b)
Weibull AFT, 공변량 log2 k. 계수의 95% CI 는 run 단위 Bootstrap 2,000회 (`mask_seed` 가 하나). 단측 p = 계수 ≤ 0 인 Bootstrap 비율. 조작 확인: 조건별 실제 $n_{eff}^{(1000)}$ (`src/analysis/neff.py`) 의 중앙값이 k 순서를 엄격히 따르지 않으면 '조작 실패' 로 판정 불가.

### 5.2 H5 (P6)
Weibull AFT, 공변량 1[중요 경로 마스크]. 시간 비의 95% CI 는 (기반 run) 군집 Bootstrap 2,000회. 단측 p = 시간 비 ≥ 1 비율. Grokking 비율은 Wilson CI 로 따로 보고한다.

### 5.3 H9 · H1b (P5)
Weibull AFT, 공변량 log2 rank (아키텍처별). H9 는 Cross-Model 계수만 판정한다. 군집은 `mask_seed`.

### 5.4 H2b (P5)
P5 Cross-Model 30회에서 v1 5.3 과 같은 Leave-one-condition-out C-index (조건 = rank). 기준 모형은 log 총 파라미터 + ln $n_{eff}^{(1000)}$ (한 단계 안에서 lr · wd · 학습 비율이 같아 M1 은 파라미터 수만 남는다), 비교는 그 위에 log(1 + $C_{eff}$) 를 더한 것. $C_{eff}$ 는 v1 4절 그대로 `scripts/measure_ceff.py` 로 잰다. 차이의 CI 는 조건 단위 Bootstrap 2,000회.

### 5.5 H7 (P7)
정규화 x' = (x − μ_arch) / σ_arch (P2 ∪ P4 로 적합, 동결). P7 의 P(G) 곡선과 add97 곡선의 차이 통계(로지스틱 곡선 사이 적분 제곱 차)를 조건 표지 순열 2,000회와 비교한다.

### 5.6 다중비교
H8 · H5 의 p값에 Holm (α = 0.05). H5 가 나오기 전 P3b 보고서에는 H8 의 단측 p 만 적고, Holm 판정은 P6 보고서에서 한다. P6 를 하지 않게 되면 H8 은 Bonferroni 와 같은 α/2 = 0.025 로 판정한다.

구현: `src/analysis/v2.py` · `neff.py`, 보고서 `scripts/analyze_v2.py` (태그 `prereg-v2` 가 없으면 P3b · P5 run 을 읽지 않는다). 테스트 `tests/test_v2.py` · `tests/test_force_route.py`.

## 6. 정지 · 예외 규칙

- 어떤 run 도 빼지 않는다. 오류로 끝난 run 은 같은 설정으로 다시 돌리고 둘 다 남긴다 (v1 3절).
- P3b 에서 강제 분배가 학습을 깨뜨리면(예: 1,000 스텝 안 NaN), 그 조건은 '조작 실패' 로 보고하고 H8 은 남은 조건으로 판정하지 않는다 (판정 불가).
- B-5 비결정성(T-015)은 실행 간 잡음으로 보고, Seed 반복 수로 흡수한다. 확인 결과는 `docs/TROUBLESHOOTING.md` T-015.

## 7. 동결하는 코드 (태그 전에 작성)

| 파일 | 역할 | 상태 |
| --- | --- | --- |
| v1 7절 전부 | L1 사건 · 설명 변수 | 동결됨 (`prereg-v1`) |
| `src/models/cross_model.py` (`force_k`) · `src/models/build.py` | P3b 강제 분배 | `prereg-v2` |
| `src/analysis/neff.py` | $n_{eff}^{(1000)}$ (`reports/p1234/analyze.py` 와 같은 정의) | `prereg-v2` |
| `src/analysis/v2.py` · `scripts/analyze_v2.py` | 5.1 · 5.3 · 5.4 | `prereg-v2` |
| `configs/queue/p3b.yaml` · `p5.yaml` | 설계 | `prereg-v2` |
| `src/analysis/lottery.py` · `scripts/make_masks.py` · `configs/queue/p6.yaml` · H5 분석 | P6 | `prereg-v2.1` (P6 전) |
| P7 설정 · H7 분석 · 정규화 변수 | P7 | `prereg-v2.2` (lockbox 열기 전) |

`tools/check_commit_msg.py` 의 `FROZEN_PATHS` 에 `prereg-v2` 파일을 더해, 태그 뒤 변경에 `Deviation:` 트레일러를 요구한다.

## 8. 일정 (어림)

P3b (5시간) → P5 (15 ~ 20시간) → P6 (12 ~ 15시간, 코드 반나절 ~ 하루) → P7 p = 113 (10시간). GPU 약 2 ~ 2.5일. 나머지 P7 (D04 · Stitched) 은 p = 113 결과를 본 뒤 정한다.

## 9. 사람이 정한 것 (2026-12-02, 모두 권장안)

1. **질문 전환** (1절): "$C_{eff}$ 검증" 에서 "구조 효과의 출처" 로
2. **$n_{eff}$ 처리**: 주 가설 H8 (P3b 로 인과 확인) + 부가설 H2b
3. **P3b 강제 기간**: 처음 1,000 학습 스텝만 강제하고 푼다 (P4 의 $n_{eff}^{(1000)}$ 과 같은 창)
4. **P5 아키텍처**: Cross-Model + B-5 병행 (60회)
5. **P5 고정 ρ**: 6.1%
6. **P6 기반 모델 · 스냅샷**: 해시 Router, 되감기 · 최종 체크포인트만
7. **P7 범위 · lockbox**: p = 113 25회 먼저, lockbox 는 P7 외부 검증 자료 전체
