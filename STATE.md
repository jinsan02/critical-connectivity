# STATE.md — 지금 어디까지 왔나

사람과 에이전트가 함께 고치는 진행 기록. 작업을 끝낼 때마다 해당 줄을 고치고 '최근 변경' 맨 위에 한 줄.

## 지금

- 마지막 갱신: 2026-12-07
- 단계: **Gate 2 통과** — R1 10 Seeds 모두 Grokking, R2 음성 대조 우연 수준 · 양성 대조 빠른 일반화. **파일럿 P1 완료** (7종 × 12회 = 84, 7종 모두 지연 Grokking 후보 있음). **Gate 1 통과** (12-02 공식 처리량 측정, `docs/throughput-20261202.md`). Gate 2.5 사전등록 `prereg-v1`. **P2 완료** (60회, `reports/p2/`), **P3 완료** (60회, `reports/p3/`), **P4 완료** (160회, 12-02 10:36, `reports/p4/`). **확증 판정: H3 · H2 지지 안 됨, H1 판정 불가** (P2 ∪ P4, Holm). 종합 탐색 `reports/p1234/` → P1 ~ P5 와 교호작용 `reports/p12345/` (12-04). **prereg-v2 확정** (12-02, `docs/preregistration-v2.md`): **P3b · P5 완료** (12-04, `reports/v2/`): H8 · H9 · H2b 지지 안 됨. **P6 완료** (12-07, 45회, `reports/p6/`): **H5 지지 안 됨** (L03 대 L05 시간 비 ×1.07, 조작 확인 8/10 통과), Holm {H8, H5} 모두 유의 아님. **P7 완료** (prereg-v2.2, 12-07 14:13, 25회, `reports/p7/`): **H7 지지 안 됨 (정밀하지 않음)** (Δβ +0.765, 90% CI +0.123 ~ +1.475, δ 0.999). 확증 단계 모두 끝. **최종 종합** `reports/final/` (12-07): 확증 가설 8개 중 지지 0 (지지 안 됨 7 · 판정 불가 1), run 525회
- 대상 환경: 본체 desktop-5070 (RTX 5070 Ti 16GB, `C:\critical-connectivity`, conda `critconn`) — 실측 `env/hw-20261125.md`
- 주 실행자: 사람 + Claude Code · Codex

## 단계 진행표

| 단계 | ID | 상태 | 완료 조건 | 근거 |
| --- | --- | --- | --- | --- |
| 저장소 세팅 | S0 | 완료 | 뼈대 · 훅 · CI · 템플릿, CI 초록 | 커밋 2139236 |
| 환경 구축 | E0 | 완료 | `critconn` 설치, 버전 고정, `env/hw-*.md`, 본체 verify 통과 | `env/hw-20261125.md`, `env/install-critconn-20261125-try*.log` |
| Gate 1 | G1 | 완료 | 파라미터 수 · 분할 무결성 · 숫자 빈도 pytest, 1K 스텝 처리량 · VRAM · 동시 수 실측 | 기획서 §12B-7, §15.1 |
| Gate 2 | G2 | 완료 | R1 10 Seeds 중 8개 이상 Grokking, R2 우연 수준 | 원장 `p0_r1_*` · `p0_r2_*` (16 run), 이슈 #12 |
| Gate 2.5 | G2.5 | 완료 | $S_{\max}$ · 하이퍼파라미터 확정, 사전등록 · `prereg-v1` | §17 |
| Gate 3 | G3 | 완료 | 모델 간 Hidden State 전달 정상 동작 | Cross-Model · B-5 학습 · Grokking (P1 ~ P4) |
| Gate 4 | G4 | 완료 | 연결 밀도별 성능 곡선 확보 | P2 ∪ P4 (220 run), `reports/p4/density.md` |
| Gate 5 | G5 | 완료 (임계점 없음) | 임계점 신뢰구간 및 대조군 | H3 지지 안 됨 (ΔAIC −3.50) — 임계점 대신 완만한 밀도 효과. 대조군 P3. prereg-v2: H8 · H9 · H2b 지지 안 됨 (`reports/v2/`), H5 지지 안 됨 (`reports/p6/`), H7 지지 안 됨 (`reports/p7/`). 종합 `reports/final/` |
| Gate 6~7 | G6–G7 | 하지 않음 | 기획서 §17 | 확증 단계는 P7 로 끝났다. 기획서의 H4 와 확장 가설 X1 ~ X5 는 하지 않았다 (`reports/final/` 6절) |

## 다음 할 일

1. ~~`src/datasets/` 모듈러 덧셈 생성 · 분할 + Gate 1 pytest~~ → `feat/data-modular` (해시: `configs/data/*.yaml`, 숫자 빈도 최소/평균 add97 0.75 · r1 0.65, 표시 없음)
2. ~~모델 Dense 계열(R1 · B-1 · B-2 · B-3 · B-4) + 파라미터 수 ±1% pytest~~ → `feat/model-dense` (표: `scripts/count_params.py`)
2b. ~~Cross-Model · Parallel-Mixing · Router · Adapter · 마스크~~ → `feat/conn-cross` (Adapter 3,612,672 · Router 18,496, `scripts/count_params.py`)
2c. Top-2 · Top-4 Router (EXP-04 · P4 전), 가지치기 (EXP-05)
3. ~~처리량 벤치마크 · Cross-Model 속도 · 공식 측정~~ → `docs/throughput-20261202.md` (12-02): 예비 측정과 1% 안에서 같음, 동시 실행 이득 없음 (0.92×). 종료 목록 앱은 끄지 못하고 잼 (T-017)
3b. ~~학습 루프 + 작업 대기열 + 조기 종료~~ → `feat/train-loop` (Seed 묶음 학습은 아직 — R1 · Dense-8M 용, 필요하면 추가)
4. ~~원장 열 · run_id 규칙 확정~~ → `feat/ledger-record` (LEDGER_SCHEMA v1, 학습 스크립트가 원장 행을 씀). ~~Gate 2 — R1 10 Seeds (P0) · R2 음성 대조~~ → `exp/p0-gate2` 통과 (R1 10/10, T-011 git_dirty 수정)
5. (보조) EXP-11 학습 나이테 MVP — 측정 완료 (12-02, `results/exp11/pythia160m-deduped/`): 반복 패턴 head 가 step 512 ~ 1000 사이에 나타남 (최고 점수 0.04 → 0.97, 반복 정확도 0 → 0.50). ~~head mean ablation · 그림 R1 · R2~~ (12-08): A 에서 고른 4 head (4층 h10 · h11 · h6, 5층 h6) 를 끄면 step 1000 ~ 4000 반복 정확도가 0 근처로, 효과는 무작위 · 층 맞춤 200회 모두보다 큼. step 16000 은 96.5 백분위 (3층 h0 이 든 무작위 7회가 더 큼, 역할은 추정)
6. 파일럿 P1 — 설계 `docs/p1-pilot.md` (7종 × 12회 = 84). ~~84회 완료~~ (2026-11-28). 선택 확정 (`docs/p1-pilot.md` 9절): B-1 h11 · B-2 h12 · B-3 h11 · B-4 h04 · B-5 h11 · B-6 h12 · Cross-Model h05, 모두 wd 1.0. ~~지속 창 수정~~ (`early_stop.py` `max_window` · `confirm_extension`)
7. ~~P2 1차 밀도 탐색~~ (2026-11-29 11:18 완료, 60회 실패 0) — 결과 `reports/p2/README.md`. Cross-Model 은 ρ 6% 이하 9/18 (C-015 정정) · 10% 이상 12/12 Grokking, B-5 29/30. P2 만의 H3 중간 값 ΔAIC −0.30 (판정은 P2 ∪ P4)
8. ~~Gate 2.5 사전등록~~ — `docs/preregistration.md` 확정, 태그 `prereg-v1` (2026-11-28). 이후 동결 파일 변경은 `Deviation:` + `docs/deviation_log.md`
9. ~~P2 뒤 $C_{eff}$ · 분석 · P4 밀도~~ → P4 ρ = 간선 24 · 28 · 33 · 39개 (`configs/queue/p4.yaml`, 160회). ~~P3~~ (2026-11-30 06:03 완료, 60회 실패 0) — 결과 `reports/p3/README.md`. 해시 29/30 · 고정 무작위 30/30 Grokking (학습 Router 21/30). H6(탐색)과 반대 방향: 고정 무작위 Router 의 $T_{grok}$ 이 학습 Router 의 ×0.25
10. ~~H2 입력 코드~~ → D-002 `prediction.load_rows`, 보고서 H2 · Holm 절
11. P3 → P4 자동 이어 띄우기: 본체 대기 프로세스(`C:/Users/Public/chain_p4.ps1`, 로그 `experiments/logs/chain-p4-*.log`)가 P3 대기열 종료를 기다려 `p4.yaml` 을 띄운다. 본체가 재부팅되면 대기 프로세스도 사라진다. → 11-30 06:10 P4 시작 확인 (`experiments/logs/chain-p4-20261129-1228.log`)
12. P4 보고서에 탐색 지표: Val 95% 첫 도달 시점의 생존 분석 · Train 붕괴 횟수 (판정에 쓰지 않음, 안건 4)
13. ~~P4 뒤 확증 분석 · 탐색 지표(12) · P4 보고서~~ → `reports/p4/README.md` (12-02). H3 지지 안 됨 (ΔAIC −3.50, p 0.881), H2 지지 안 됨 (Δ C-index −0.022, CI −0.060 ~ +0.038), H1 판정 불가 (정의되지 않은 반복 33.4%). 보조: ρ 의 시점 효과 x −0.586 (CI −1.526 ~ −0.040). 남은 것: 라이브 트리를 main 으로 (PR 머지 뒤)
14. ~~P3 열린 질문: ρ 0 에서 Router 가 무엇을 바꾸나~~ → `reports/p3/routing.md` (탐색). ρ 0 은 Router 0 이 고른 체인 하나만 지나는 하드 분할이라, Router 가 입력을 몇 개 체인에 나누는지(유효 체인 수 $n_{eff}$)가 체인당 데이터 양을 정한다. 해시는 늘 8등분이라 가장 늦다. 모든 ρ 에서 처음 1,000 스텝의 $n_{eff}$ 가 ρ · Router 를 통제한 뒤에도 $T_{grok}$ 을 설명 (2배당 ×2.4, ΔAIC −13). 후속: P4 탐색 지표에 $n_{eff}$ 를 함께 적고, prereg-v2 에서 공변량 · Router 0 분배 고정 대조 실험을 검토
16. ~~prereg-v2 결정~~ → 12-02 사람 결정 (권장안 7개), `docs/preregistration-v2.md` · 태그 `prereg-v2`. ~~P3b (15회) · P5 (60회)~~ 완료 (12-04, `reports/v2/`, 실패 0). 남은 것: ~~P6 설계 · 코드 · 테스트~~ → 태그 `prereg-v2.1` (12-04, `docs/preregistration-v2.1.md`) → ~~P6 45회~~ 완료 (12-07 06:26, 실패 0, `reports/p6/`): **H5 지지 안 됨** → ~~`prereg-v2.2`~~ (12-06, `docs/preregistration-v2.2.md`, D-005) → ~~P7 25회~~ 완료 (12-07 14:13, 실패 0, `C:\cc-dev2` `record/p7`, 태그 `lockbox-opened` push) → ~~P7 record · `scripts/analyze_p7.py`~~ (`reports/p7/`): **H7 지지 안 됨 (정밀하지 않음)** → ~~P1 ~ P7 최종 종합~~ (`reports/final/`, 12-07)
15. P1 · P2 · P3 통합 분석 (`reports/p123/README.md`, 탐색): $C_{eff}$ 는 ρ 를 보정하면 시점 설명력이 사라짐 (H2 에 대한 신호), Router 학습이 저밀도 불안정과 함께 감. B-5 비결정성 T-015 — P4 뒤 200 스텝 2회 실행으로 확인, 12-08 원인 연산 확인 (`_mix` 의 `index_add`, 코드는 그대로)
17. 실험 이후 남은 것 (모두 선택, 사람이 정할 때): ~~라이브 트리 `C:\critical-connectivity` 를 main 으로 (13)~~ (12-08, 사람 결정) · ~~체크포인트 보관 범위~~ (12-10, 사람 결정) · ~~B-5 비결정성 원인 (T-015)~~ (12-08) · ~~EXP-11 남은 것 (5)~~ (12-08) · ~~`experiments/logs/` 커밋 여부~~ (12-08 커밋, 사람 결정: 세 트리의 22개, 내용은 그대로)
    - 12-10 체크포인트 정리 (사람 결정): Hugging Face 에 더 올리지 않는다 (무료 계정 공개 저장은 best-effort, 계정 합계 37 GB). 라이브 트리에서 `snap_*.pt` 2,688개 (389 GB, 커밋된 분석 코드가 읽지 않음) 와 Hugging Face 와 sha256 이 같은 원본 60개 (8.1 GB) 를 지웠다. 남은 것: 라이브 트리 `t0.pt` · `final.pt` · `grok.pt` (155.7 GB, `measure_ceff.py` · `make_masks.py` 가 읽음) · `snapshots.json`, `C:\cc-dev\checkpoints` (P6 45 run 17.1 GB). `C:\cc-dev2\checkpoints` (P7 25 run 9.0 GB) 는 잘못 지웠다 (C-023): 가중치는 Hugging Face 의 2 run 만 남음. 디스크 여유 약 1,353 GB
    - 12-10 추가 정리 (사람 결정: 분석이 끝나 새로 나올 결과가 없음): 라이브 트리 `grok.pt` 370개 (45.7 GB, 커밋된 분석 코드가 읽지 않음) 와 `C:\cc-dev\checkpoints` (P6 45 run 17.1 GB, run 기록 45개는 저장소에 있음) 를 지웠다. 남은 것: 라이브 트리 `t0.pt` · `final.pt` (110.0 GB, 검증용 보험) · `snapshots.json`. 디스크 여유 약 1,420 GB
    - 12-08 라이브 트리를 main (2c69b5e) 으로 fast-forward 했다. 바꾸기 전 변경 · 추적 안 된 파일 817개를 `C:\live_backup_20261208` 에 복사하고, 되돌린 뒤 대조했다: run 폴더 파일 800개 중 380개는 `artifacts.json` 크기 · 시각 기록만 다르고 420개는 main 과 같다 (main 에 없는 파일 0). `checkpoints/` (455 run) · `experiments/logs/` 는 그대로다
    - 12-08 조사 (읽기만): 라이브 트리 (ae7cb43, main 보다 38 뒤) 에는 main 에 없는 정보가 없다. 원장 · `ARTIFACTS.tsv` 는 main 이 위에 P6 · P7 을 더 가진 상위 집합이고, run 폴더 차이 380개는 모두 `artifacts.json` 의 `bytes` · `mtime_ns` · `sha256` 이다 (`config.json` · `summary.json` 을 CRLF 로 잰 크기와 LF 로 잰 크기 차이, 지표 Parquet sha256 은 같음). 추적 안 된 P3b · P5 run 폴더 75개는 main 에 이미 있다. 체크포인트: 라이브 트리 455 run 526.0 GB · `C:\cc-dev` (P6) 45 run 17.1 GB · `C:\cc-dev2` (P7) 25 run 9.0 GB, 디스크 여유 약 917 GB. `experiments/logs/` 는 세 트리 합쳐 22개 약 0.1 MB

## 사람에게 요청한 것

| 날짜 | 요청 | 상태 |
| --- | --- | --- |
| 2026-11-25 | 본체 deploy key 생성 · GitHub 등록 | 완료 (사람 승인 후 에이전트가 진행) |

## 결정 기록

| 날짜 | 결정 | 근거 |
| --- | --- | --- |
| 2026-11-25 | 운영 규칙 v1.0(GitHub + 프로젝트 관리 통합)을 따른다 | 사람 요청 |
| 2026-11-25 | 저장소 이름 `critical-connectivity`, 공개(public) | 기획서 §16 디렉터리 이름, 사람 요청 |
| 2026-11-25 | 기준 기획서 v0.4 와 조사 문서 3편을 `docs/plan/` 에 공개한다. v0.1~v0.3 은 저장소에 두지 않는다 | 사람 결정 (기획서 §22.1-4 공개 범위 중 기획서 부분) |
| 2026-11-25 | 커밋 scope: `env data model conn train analysis exp ext infra docs` | 기획서 §16 `src/` 구성 |
| 2026-11-25 | conda 환경 이름 `critconn` | — |
| 2026-11-25 | PyTorch `2.15.0+cu132` 로 고정 (본체 드라이버 616.92 = CUDA 13.4 지원, RTX 50 은 CUDA 12.8 이상 필요) | 기획서 §14 "RTX 50 지원 확인 후 고정", `env/hw-20261125.md` |
| 2026-11-25 | 환경은 `env/create-critconn.ps1` 로 만든다 (conda-forge 만, 환경 `.condarc` 고정). conda-forge 패키지 버전도 설치 값으로 고정 | `conda env create` 가 defaults 채널 이용약관에서 멈춤 (`env/install-critconn-20261125-try1.log`) |
| 2026-11-25 | 본체 push 는 저장소 전용 deploy key + `core.sshCommand` | 운영 규칙 5절, strata-local-llm 과 같은 방식 |
| 2026-11-25 | `main` 보호: ruleset `main-history`(삭제 · force push 금지, 예외 없음), `main-ci`(CI 필수, 관리자 · deploy key 예외) | 문서 · 환경 작업의 `main` 직접 커밋 허용(CONTRIBUTING 1절)과 양립 — docs/ENVIRONMENT.md 7절 |
| 2026-11-25 | 노트북에도 `critconn` 을 둔다 (커밋 훅 전체 검사용, 학습은 본체) | 노트북 훅이 python 없이 제목 · 경로만 검사하고 있었음 |
| 2026-11-25 | 측정 전 종료 목록: `RadeonSoftware` · `AMDRSSrcExt` · `KakaoTalk` · `PhoneExperienceHost`. Riot Vanguard · NVIDIA · Tailscale 은 넣지 않는다 | 사람 결정, `env/prep-20261125-1916-before.txt` |
| 2026-11-26 | 기획서 원본은 저장소 `docs/plan/` 이다. v0.4 → v0.5 로 개정, OneDrive 사본은 고치지 않는다 | 사람 결정 (권장안), 운영 규칙 원칙 1 |
| 2026-11-26 | 블록 세부 구조: R1 은 [8] 그대로(LayerNorm 없음 · ReLU), 8M · 64M 계열은 pre-LN · GELU · 학습 위치 임베딩 · 입출력 분리 · bias · dropout 0 | 사람 결정 (권장안), 기획서 v0.5 §5.8 |
| 2026-11-26 | 파라미터 계수 설계값은 블록 파라미터 $12d^2L$, ±1%. 임베딩 · 출력층 · Adapter · Router 는 따로 기록 | 사람 결정 (권장안), 기획서 v0.5 §5.8 · §12B-7 |
| 2026-11-26 | 실행 OS 는 Windows 11 네이티브 (WSL2 안 씀) | 사람 결정 (권장안), 기획서 v0.5 §14 |
| 2026-11-26 | 분할 seed `split_seed` = 0 | 에이전트 임의 결정 — 기획서 §12A-5 는 "하나를 고정"만 정함 |
| 2026-11-26 | B-3 Dense-64M-8L 은 12헤드 (헤드 차원 68) | 에이전트 결정 — 기획서에 헤드 수 없음. 다른 모델의 헤드 차원 72 에 가장 가까운 약수. 파라미터 수와 무관 |
| 2026-11-26 | 초기화: Linear · Embedding N(0, 0.02²), bias 0, LayerNorm (1, 0). CPU 에서 `init_seed` 로 만들고 옮긴다 | 에이전트 결정 (GPT 형 기본값, 파일럿에서 바꿀 수 있음) — 기획서 §15.2 "init_seed 로 재생성", §9 가중치 노름 기록 |
| 2026-11-26 | 작업 방식: 본체에서 커밋 · push, PR CI 가 통과하면 merge commit 으로 머지까지 | 사람 지시 |
| 2026-11-26 | Cross-Model 첫 층: 임베딩 평균을 받는 Router 0 을 더한다 (Router 8개, 첫 층은 마스크 없음, 교차 간선 392개 그대로) | 사람 결정 (권장안), 열린 질문 8 해소 — 기획서 §22.1-1 |
| 2026-11-26 | Cross-Model 층 계산: 교차 이동이면 블록 입력 `h + A(h)`(같은 체인이면 `h`), 게이트는 블록 증분에만 `x + g·(F(x) − x)` | 사람 결정 (권장안) — §5.4 식을 Parallel-Mixing 의 잔차 더하기 · Switch 게이트 [19] 와 맞춰 구현. `g·F(A·h)` 그대로면 16차원 병목과 층마다 g 배 감쇠 |
| 2026-11-26 | Adapter 는 bias 없음(간선당 2dr = 9,216), Router 는 선형 288→8 bias 있음 · FP32 로짓, 해시 Router 는 허용 블록 중 `(a·31+b) mod 허용 수` 번째(게이트 1), 밀도 → 간선 수는 반올림, 중첩 순서는 numpy PCG64(`mask_seed`) | 에이전트 결정 — §5.7 "약 9.2K · 3.6M" 은 bias 없는 값, 반올림이 §6.2 · EXP-02 표와 일치 |
| 2026-11-26 | 초기화: 생성 직후 `init_seed` 를 다시 걸고 등록 순서(임베딩 → 체인 → 출력층 → Router → Adapter)로 초기화, Adapter 는 (`init_seed`, 간선 번호) 생성기로 간선별 | 에이전트 결정 — 같은 seed 면 Ensemble · Parallel-Mixing · Cross-Model 공유 부분과 밀도가 다른 중첩 마스크의 같은 간선이 같은 값으로 시작. Dense 계열 초기값도 바뀌었다(기록된 run 없음) |
| 2026-11-26 | 기획서 v0.6: 보조 실험 EXP-11 학습 나이테(§28) 추가. 주 가설 · 주 실험은 그대로, 탐색 실험으로 확증 검정에 쓰지 않는다. 이번 개정은 계획만 (학습 · 다운로드 없음) | 사람 요청 |
| 2026-11-26 | 교차 간선 Adapter 는 후보 392개를 밀도와 관계없이 모두 할당하고 마스크로 끈다 (저장 3,612,672 고정, 활성 몫은 따로 기록) | 사람 승인 — 기획서 §27.2 와 PR #4 구현의 차이(열린 질문 9) 해소. 밀도에 따른 파라미터 교란 제거, ρ=0 차단 조건도 같은 저장 파라미터 |
| 2026-11-26 | 군집 모델 기본 구현은 블록 풀 묶음 계산(`impl: batched`), 어텐션은 직접 계산, 학습은 fused AdamW + CUDA Graph 기준. 블록별 계산(`impl: loop`)은 동치 테스트 기준으로 남긴다 | 사람 방향("쾌적한 실험환경 먼저") + 에이전트 구현 — T-009, `docs/throughput-20261126.md` |
| 2026-11-26 | 묶음 계산에서 Cross-Model 의 배치에 안 쓰인 블록은 기울기 0 (None 아님) → AdamW 가 weight decay · 모멘트 감쇠를 적용한다. 막힌 교차 간선 Adapter 는 계속 기울기 None | 에이전트 결정 — 블록별 계산과 다른 점. 표준 MoE 구현과 같고, Load Balancing 아래에서는 드물다. 바꾸려면 사람 결정 |
| 2026-11-26 | 64M급은 한 번에 하나씩 돌린다. 프로세스 동시 실행은 하지 않는다 | 실측: Windows 에서 2~6개 동시 실행 합이 약 0.92×, Parallel-Mixing 6개는 0.18× |
| 2026-11-27 | 조기 종료: $T_{\mathrm{grok}}$ 확정 뒤 $T_{\mathrm{grok}}$ + max(지속 창, 20,000) 에서 멈춘다. 반-Grokking 은 이 관측 기간 안에서만 판정 | 사람 결정 (권장안, 열린 질문 11) — 20,000 은 §12B-3 의 +5K · +20K 관측. 기획서 §10.2 v0.6 |
| 2026-11-27 | R1 초기화는 1/√d_model (0.0884). 다른 모델은 0.02 그대로 (열린 질문 12) | 에이전트 결정 — T-010: 0.02 로는 100K 안에 Grokking 안 함, 1/√d 는 T_grok ≈ 3,200. 2026-11-26 초기화 결정의 R1 예외 |
| 2026-11-27 | 학습 정밀도 기본 bf16(로짓 FP32), `precision: fp32` 선택 가능. 원장 쓰기 전까지 학습 결과는 `summary.json` 으로 남긴다 | 에이전트 결정 — R1 진단에서 bf16 · fp32 의 T_grok 차이 100 스텝 (3,300 · 3,200) |
| 2026-11-27 | 원장 열 v1 = 초안 v0 + `stop_reason` · `anti_grok`. Router 엔트로피 등은 Parquet 에만 | 사람 결정 (권장안, 열린 질문 2) — 두 열은 조기 종료 결정으로 생긴 정보 |
| 2026-11-27 | Gate 2 통과: R1 10/10 Grokking ($T_{\mathrm{grok}}$ 3,300~6,900, 중앙값 5,850), R2 음성(Train 무작위 라벨) Test 0.0088~0.0093 = 우연 1/113 ≈ 0.0088 (±2%p 안, Train 은 100% 암기), R2 양성(Train 90%) $T_{\mathrm{grok}}$ 200 | 기획서 §12B-7, 원장 16 run (커밋 d6b4f19) |
| 2026-11-27 | `git_dirty` 는 기록 출력(`experiments/LEDGER.tsv` · `experiments/runs/`)을 빼고 코드 변경만 본다 | 에이전트 결정 — T-011. Gate 2 16 run 의 `git_dirty 1` 은 원장 쓰기 때문이며 코드는 d6b4f19 그대로 |
| 2026-11-27 | 본체 사용자 환경 변수 `MKL_THREADING_LAYER=SEQUENTIAL` 고정, `verify.ps1` 이 numpy 행렬곱을 먼저 확인 | 사람 결정 — T-012 (MKL INTEL 계층 · llvm-openmp 충돌). 패키지를 바꾸지 않아 환경 재현성 그대로 |
| 2026-11-27 | P1 격자: 아키텍처마다 lr {1e-4, 3e-4, 1e-3} × wd {0.1, 1.0} × init {0.02, 1/√d} = 12회, Seed 1개, ρ = 1.0, D01 · 배치 256 · $S_{\max}$ 100K. 기획서 EXP-01 의 wd 0.01 과 학습 비율 조율은 뺐다 | 사람 결정 (권장안) — §12A-4 동일 탐색 예산 · 동일 분할, T-010 초기화. `docs/p1-pilot.md` |
| 2026-11-27 | P1 선택 규칙: Validation 으로 $T_{\mathrm{grok}} - T_{\mathrm{mem}} \ge$ 1,000 인 지연 Grokking 중 $T_{\mathrm{grok}}$ 최단. 없으면 최종 Val 최고 + '지연 Grokking 없음' 표시 | 사람 결정 (권장안) — §9 EXP-01: 전이가 없으면 임계점 비교가 어렵다 |
| 2026-11-27 | P1 은 B-1 12회(약 1시간)를 먼저 돌려 격자에서 지연 Grokking 이 나오는지 보고 나머지 72회를 시작한다 | 사람 결정 (권장안) |
| 2026-11-27 | P1 1단계 B-1: 지연 Grokking 후보 7/12 → 2단계 시작. 선택 h05 (init 0.02 · wd 1.0 · lr 3e-4, $T_{\mathrm{grok}}$ 1,500) | 설계 5절 확인 조건 · 3절 선택 규칙 (`docs/p1-pilot.md` 7절) |
| 2026-11-28 | P1 2단계 72회 선택: B-2 h04 (0.02 · 1.0 · 1e-4) · B-3 h11 (1/√d · 1.0 · 3e-4) · B-4 h06 (0.02 · 1.0 · 1e-3) · B-5 h11 (1/√d · 1.0 · 3e-4) · B-6 h12 (1/√d · 1.0 · 1e-3) · Cross-Model h05 (0.02 · 1.0 · 3e-4). 선택은 Gate 2.5 사전등록에서 동결 | 설계 3절 선택 규칙 (`docs/p1-pilot.md` 8절), 원장 72 run (커밋 8c167b1) |
| 2026-11-28 | P1 선택 규칙 수정: 반-Grokking 후보 제외, 간격 중간 지점 Val < 0.5 (정체 뒤 전이만). 확정 선택 B-1 h11 · B-2 h12 · B-3 h11 · B-4 h04 · B-5 h11 · B-6 h12 · Cross-Model h05 | 사람 결정 (권장안, Gate 2.5 안건 1 · 2) — `docs/p1-pilot.md` 9.1 · 9.2. 사전등록 전이라 규칙 변경을 기록하고 7종에 같이 적용 |
| 2026-11-28 | B-6 은 h12, $S_{\max}$ 는 다른 아키텍처와 같게. 중도절단은 생존 분석으로 다루고 '약한 대조군' 으로 표시 | 사람 결정 (권장안, 안건 3) — §12B-6 동일 탐색 예산 |
| 2026-11-28 | 지속 창 = max(5,000, min(0.5 × 후보, 20,000)), $S_{\max}$ 에서 후보 확인 중이면 창이 끝날 때까지만 연장 (최대 +20K). P2 부터 | 사람 결정 (권장안, 안건 4) — 늦은 Grokking 을 더 엄하게 보는 편향. P1 재판정 확정 46 → 53, 선택은 같음 (`docs/p1-pilot.md` 9.4) |
| 2026-11-28 | B-5 wd 0.1 붕괴는 짧은 진단까지만 하고 보류 (T-014) | 사람 결정 (권장안, 안건 5) — 고른 설정에 없음 |
| 2026-11-28 | 본체 긴 작업은 WMI `Win32_Process.Create` 로 띄운다. `Start-Process` 는 SSH 종료 때 같이 죽고, 작업 스케줄러 1회 작업은 실행되지 않음 | 실측 (T-013 11-28 확인) |
| 2026-11-28 | P2 Seed 는 `init_seed` = `mask_seed` = s (s = 0, 1, 2) | 사람 결정 (권장안) — 마스크 변동을 보고 §12B-4 군집 Bootstrap 단위 3개 |
| 2026-11-28 | P2 를 사전등록보다 먼저 띄우고, `prereg-v1` 태그 전까지 결과(Grokking 여부 · 곡선 · 판정)를 열어 보지 않는다. 진행 확인은 진행 수 · 오류만 | 사람 결정 (권장안) — GPU 를 쉬지 않으면서 '데이터를 보기 전 동결' (§17) 을 지킨다. 사전등록 문서에 이 순서를 적는다 |
| 2026-11-28 | 사전등록 8절: P3 해시 = B-6 h12, 고정 무작위 = Cross-Model h05 설정 · H7 은 P7 전 `prereg-v2` · M2 = log ‖w‖ at $t_0$ · 일정 P1 실측 기준 · 동결 파일 변경에 `Deviation:` 훅 강제 (열린 질문 5 해소) | 사람 결정 (권장안 다섯 가지) — `docs/preregistration.md` 8절 |
| 2026-11-28 | 사전등록 확정 · 태그 `prereg-v1`. P2 결과 가림 해제 | §17 Gate 2.5 |
| 2026-11-29 | 안건 다섯 가지 권장안: ① P4 S_max 100K 그대로 (Cross-Model 중도절단 9/30 = 30% 는 '넘으면' 이 아님) ② H2 입력 코드는 동결 파일에 D-002 로 ③ P3 가 끝나면 P4 를 자동으로 이어 띄움 ④ 저밀도 불안정 · B-5 반-Grokking 은 P4 보고서에 탐색 지표로 ⑤ main 에 직접 올리는 문서 커밋도 PR 또는 `docs(docs): …` 형식 | 사람 결정 (권장안) |
| 2026-11-29 | P4 밀도 = 간선 24 · 28 · 33 · 39개 (두 아키텍처 같음). Cross-Model 중도절단 9/30 = 30% 는 6절 '넘으면' 에 해당하지 않아 $S_{\max}$ 그대로. P3 를 먼저, P4 는 그 뒤 | 사전등록 6절 규칙 그대로 (`reports/p2/README.md` 3절), 사람 결정 '진행' |
| 2026-11-28 | P2 는 그대로 진행. Router 붕괴 표시를 사용률 기준으로 바꾼다 (D-001) | 사람 결정 (권장안) — P2 ρ 0 · 2 · 3% Cross-Model 이 첫 층 한 블록으로 몰림 (P1 ρ 100% 는 블록 6~8개). 원래 엔트로피 기준은 이를 놓친다. P2 를 멈추고 Router 를 바꾸면 모델 정의가 바뀌어 P1 재조율 · 재등록 · 재실행이 필요 |
| 2026-11-27 | 실험 산출물은 모두 모은다: 지표 Parquet 은 run 폴더로 복사해 record 커밋에 넣고(run 하나에 수십 KB), 가중치는 본체 디스크에 두고 목록 · sha256 만 커밋, 대기열 로그도 커밋 | 사람 요청 (나중 전체 분석) — .gitignore 의 '지표 Parquet 은 git 밖' 방침을 run 폴더 사본으로 보완 |
| 2026-11-27 | 학습 중간 가중치(스냅샷) 8개를 더 남긴다: 스텝 1K · 2K · 5K · 10K · 20K · 50K, 평가 정확도가 처음 50% 를 넘는 스텝(Grokking 직전), Grokking 후보 + 5K. `configs/train/*.yaml` 의 `snapshots`. 지금 도는 P1 2단계에는 적용되지 않고 다음 대기열부터 | 사람 결정 (권장안) — 기획서 §22.1 '궤적 스냅샷 정책은 Gate 2.5 전에', EXP-11 · 층별 변화 분석용. 64M급 run 하나 약 1GB 추가, P2~P7 약 420GB (디스크 여유 1.47TB) |
| 2026-11-27 | run_id = `<phase>_<exp>_<arch>_<변형>_i<init>m<mask>o<order>`, 학습 스크립트가 만든다 (arch 짧은 이름, 변형 `r<ρ>`/`base`, mask 없으면 `x`) | 사람 결정 (권장안, 열린 질문 3) — STRUCTURE 5절 |
| 2026-11-30 | 라이선스: 코드 MIT, 문서 · 보고서 · 결과 CC BY 4.0 (`LICENSE` · `LICENSE-docs.md`). 열린 질문 6 해소 | 사람 결정 (권장안) |
| 2026-11-30 | Gate 1 공식 처리량 측정은 P4 뒤 GPU 가 비면 한다. 측정 전 `env/prep-measure.ps1 -Apply`(전원 '고성능', 종료 목록 비어 있음), 끝나면 `-Restore` — 이 결정을 그때의 승인으로 본다 | 사람 결정 (권장안) |
| 2026-11-30 | EXP-11 MVP: `EleutherAI/pythia-160m-deduped` step0 · 128 · 256 · 512 · 1000 · 2000 · 4000 · 16000 의 `model.safetensors` (Apache-2.0, pickle 형식 `.bin` 은 받지 않음)를 저장소 밖 `C:\exp11` 에 받는다. 패키지는 critconn 을 바꾸지 않는 venv(`--system-site-packages`)에 PyPI 로 설치. 실행은 P4 뒤 GPU | 사람 승인 — conda clone 은 defaults 채널 약관 검사에 걸려(T-002) venv 로 바꿈 |
| 2026-11-30 | lockbox 내용(열린 질문 4)은 P4 뒤 `prereg-v2` 초안 때 정한다 | 사람 결정 (권장안) |
| 2026-12-02 | prereg-v2 (`docs/preregistration-v2.md` 9절): 질문을 '구조 효과의 출처' 로, 주 가설 H8 (P3b Router 0 분배 강제 k ∈ {1, 2, 8}, 처음 1,000 스텝) · H5 (P6), 부가설 H9 · H2b (P5 rank 6개 × {Cross-Model, B-5} × 5, ρ 6.1%) · H7 (P7), P6 은 해시 Router 기반 · 되감기와 최종 체크포인트만, P7 은 p = 113 25회 먼저, lockbox 는 P7 외부 검증 자료 전체 | 사람 결정 (권장안 7개) |
| 2026-12-02 | 실험은 P5 까지만 하고 GPU 대기로 전환한다. P6 · P7 은 사람이 다시 정할 때까지 코드 작성 · 실행하지 않는다 | 사람 결정 — 본체 GPU 를 다른 프로젝트와 나눠 쓴다 |
| 2026-12-04 | P6 · P7 계획 (`docs/preregistration-v2.1.md` 9절): P6 기반 모델을 고정 무작위 Router 로, 판정 조건 L03 · L05 를 Seed 10 으로 (D-004), P7 의 H7 은 `prereg-v2.2` 에서 동등성 검정으로 다시 정의, 시작은 코드 동결 뒤 STRATA 와 GPU 시간을 맞춰서 | 사람 결정 (권장안 4개) — P1 ~ P5 종합 분석에서 해시 Router 가 ρ 에 반응하지 않음 |
| 2026-12-06 | P6 시작 (1단계 16:44, `C:\cc-dev` `record/p6-stage1`). P7 설계 (`docs/preregistration-v2.2.md` 9절): H7 을 log T 의 ρ 기울기 동등성 (TOST, δ = 0.9989) 으로, add mod 113 · 분할 비율 add97 과 같게, 학습 Router ρ 5단계 × Seed 5, lockbox 는 결과로 (D-005) | 사람 결정 (권장안 5개) |

## 열린 질문

| # | 정할 것 | 권장 | 막는 것 | 근거 |
| --- | --- | --- | --- | --- |
| 10 | EXP-11 MVP 실행 시점 | 다운로드 승인 · 완료 (11-30, safetensors FP32 8개 약 5.2GB — 기획서의 2.6GB 는 FP16 가정). 실행은 P4 뒤 | EXP-11 MVP | 기획서 v0.6 §22.1-9, §28.6 |

## 에이전트 사용

- `CLAUDE.md` 는 `@AGENTS.md` 한 줄. 지침은 `AGENTS.md` 에만 쓴다.
- 개인 기억(자동 메모리)은 공유되지 않는다. 다음 세션이 알아야 할 것은 이 파일과 `docs/` 에 쓴다.

## 최근 변경

- 2026-12-10 · Claude Code · **체크포인트 추가 정리** (`chore/checkpoint-retention-2`): `grok.pt` 45.7 GB · P6 체크포인트 17.1 GB 삭제 (사람 결정), 남은 것은 `t0.pt` · `final.pt` 110 GB
- 2026-12-10 · Claude Code · **체크포인트 정리** (`chore/checkpoint-retention`): `snap_*.pt` 389 GB · Hugging Face 와 같은 원본 8.1 GB 삭제 (사람 결정), GitHub 홈페이지 · 토픽 · 위키에 Hugging Face 링크, P7 체크포인트 9.0 GB 를 잘못 지움 (C-023)
- 2026-12-08 · Claude Code · **실험 로그 커밋** (`chore/experiment-logs`): `experiments/logs/` P2 ~ P7 22개 (라이브 · cc-dev · cc-dev2 에서 모음, 비밀값 · 개인 경로 없음 확인, 텍스트 18개는 줄바꿈만 LF, UTF-16 4개는 바이너리 그대로), 11-27 결정대로

- 2026-12-08 · Claude Code · **라이브 트리를 main 으로** (`docs/live-tree-main`): `C:\critical-connectivity` ae7cb43 → 2c69b5e, 백업 `C:\live_backup_20261208`, 정보 손실 없음 확인 (사람 결정)
- 2026-12-08 · Claude Code · **남은 연구 정리** (`analysis/t015-t014`): T-015 원인 연산 확인 (`index_add`, `scripts/diag_determinism.py`), T-014 기울기 진단 (`scripts/diag_grad_groups.py`, 갇힘 7회 중 6회), EXP-11 head mean ablation (`src/analysis/ablation.py` · `scripts/exp11_ablate.py`, 테스트 5개) · 그림 R1 ~ R3 (`scripts/exp11_figures.py`), Hugging Face 공개 (`scripts/hf_export.py` · `docs/hf/`): 모델 [haribomalibu/critical-connectivity-checkpoints](https://huggingface.co/haribomalibu/critical-connectivity-checkpoints) 16 run 8.7 GB (MIT), 데이터셋 [haribomalibu/critical-connectivity-runs](https://huggingface.co/datasets/haribomalibu/critical-connectivity-runs) (CC BY 4.0) — 사람 승인 (공개 · 라이선스). C-021 · C-022

- 2026-12-07 · Claude Code · **README 시각화** (`docs/readme-visuals`): `reports/figures/` 에 결과 차트 6장 (`plots.py`, 원장에서) · Excalidraw 구조도 3장, README 를 그림 중심으로 다시 씀 (strata-local-llm 형식), 위키 Portfolio-Guide 갱신
- 2026-12-07 · Claude Code · **문서 최신화** (`docs/refresh-final`): README 개요 · 결과 · 회고를 최종 결과로, AGENTS 지금 단계 · 사전등록 기준, STRUCTURE 트리, `docs/README` 에 사전등록 4판 · 처리량 · 보고서, `reports/README` 단계별 색인, configs · scripts · tests · experiments · src README 를 실제 파일에 맞춤, Gate 5 완료 · Gate 6~7 하지 않음. `experiments/logs/` 가 커밋되지 않은 것을 다음 할 일 17 에 올림
- 2026-12-07 · Claude Code · **최종 종합** (`reports/final/README.md`): P0 ~ P7 run 525회 · 확증 판정 8개 표 · 탐색에서 남은 것 7가지 · 기획서 §13 예상과 대조 · 한계. 새 판정 없음
- 2026-12-07 · Claude Code · **P7 완료 · H7 판정** (`record/p7`): add113 학습 Router Cross-Model 25회 (실패 0, 21/25 Grokking), 태그 `lockbox-opened` push, `reports/p7/` — H7 지지 안 됨 (정밀하지 않음): β(97) −1.998, β(113) −1.248, Δβ +0.765 (90% CI +0.123 ~ +1.475), δ 0.999. T-019 되돌리기
- 2026-12-07 · Claude Code · **P6 완료 · H5 판정** (`record/p6-stage1`): 1단계 L01 10회 (결정성 통과, 10/10 Grokking) · 마스크 (조작 확인 8/10) · 2단계 35회 (실패 0, 2단계 record 는 무인 스크립트), `reports/p6/` — H5 지지 안 됨 (×1.07, 95% CI ×0.72 ~ ×1.69, p 0.612), H8 Holm 마무리. T-019 · C-020
- 2026-12-06 · Claude Code · **prereg-v2.2 확정 · 동결**: P7 설계 (H7 ρ 기울기 동등성, D-005), `add113.yaml` · `p7.yaml` · `src/analysis/p7.py` · `scripts/analyze_p7.py` · 테스트 6개, `FROZEN_PATHS_V22`
- 2026-12-04 · Claude Code · **prereg-v2.1 확정 · 동결** (PR #45): P6 코드 (간선 중요도 · 함께 막기 조작 확인 · 마스크 · 대기열 · L02 가중치 싣기 · H5 분석, 테스트 16개), `FROZEN_PATHS_V21`
- 2026-12-04 · Claude Code · **P6 설계 초안** (`docs/preregistration-v2.1.md`, D-004): 고정 무작위 Router 기반 L01 ~ L06 45회, H5 = L03 대 L05 (Seed 10 짝), 간선 중요도 · 조작 확인 · 결정성 확인 규칙, P7 H7 재정의 방향
- 2026-12-04 · Claude Code · **T-018 수정** (`RECORD_OUTPUTS` 에 `ARTIFACTS.tsv`, D-003) · **P1 ~ P5 종합 분석과 교호작용** (`reports/p12345/`): ρ 효과는 학습 Router 에만 강함 (아키텍처 4종 × ρ Holm p 0.001), P4 · P5 안의 교호작용은 없음, P3b 는 강제 해제 뒤 분배 역전
- 2026-12-04 · Claude Code · **P3b · P5 완료** 기록 (`record/p3b-p5`): 75회 원장 · 산출물 · $C_{eff}$, prereg-v2 확증 판정 (`reports/v2/`: H8 · H9 · H2b 지지 안 됨), P5 뒤 GPU 대기 결정
- 2026-12-02 · Claude Code · **Gate 1 통과** (공식 처리량 `docs/throughput-20261202.md`, T-017 · C-018), T-015 확인 (B-5 는 실행마다 달라짐, Cross-Model 은 같음), EXP-11 측정 결과 (`results/exp11/`)
- 2026-12-02 · Claude Code · **prereg-v2 확정** (`docs/preregistration-v2.md`): Router 0 강제 분배 (`force_k`), `src/analysis/neff.py` · `v2.py` · `scripts/analyze_v2.py`, 대기열 P3b · P5, 커밋 훅에 v2 동결 파일
- 2026-12-02 · Claude Code · **P4 완료** 기록 (`record/p4-exp02`): 160회 원장 · 산출물 · $C_{eff}$, 확증 판정 (`reports/p4/`: H3 · H2 지지 안 됨, H1 판정 불가), P1 ~ P4 종합 탐색 (`reports/p1234/`), 그림 2묶음
- 2026-11-30 · Claude Code · EXP-11 측정 코드 (`src/analysis/rings.py` · `scripts/exp11_measure.py`), 본체 CPU 동작 확인
- 2026-11-30 · Claude Code · P3 열린 질문 탐색: ρ 0 에서 Router 가 바꾸는 것은 체인 분배 (`reports/p3/routing.md`)
- 2026-11-30 · Claude Code · 라이선스 (코드 MIT · 문서 CC BY 4.0), 보류 안건 결정 기록 (Gate 1 은 P4 뒤, EXP-11 다운로드, lockbox 는 prereg-v2 때)
- 2026-11-30 · Claude Code · P1 · P2 · P3 통합 분석 (`reports/p123/`, 204 run, 탐색), T-015 B-5 비결정성
- 2026-11-30 · Claude Code · **P3 완료** 기록 (`record/p3-exp04`): 60회 원장 · 산출물 · $C_{eff}$, H6 효과 크기 · 탐색 지표 (`reports/p3/`), 그림 2묶음. P2 요약 숫자 정정 (ρ ≤ 6% 9/18, C-015)
- 2026-11-29 · Claude Code · D-002 H2 입력 (`prediction.load_rows` · `param_counts`, 보고서 H2 · Holm 절, 테스트), 안건 다섯 가지 결정 기록, P3 → P4 자동 이어 띄우기
- 2026-11-29 · Claude Code · **P2 완료** 기록 (`record/p2-exp02`): 60회 원장 · 산출물 · $C_{eff}$, 사전등록 분석 중간 값 · 탐색 지표 (`reports/p2/`), 그림 2묶음, P4 대기열 160회, P3 시작
- 2026-11-28 · Claude Code · D-001 Router 붕괴 표시 (사용률 기준, `density.router_collapse`, 보고서 L2 열, 테스트). P1 탐색 분석 보고서 `reports/p1-eda/`
- 2026-11-28 · Claude Code · **사전등록 확정** (`docs/prereg-v1`): 8절 결정 반영, `Deviation:` 커밋 훅(`FROZEN_PATHS`), P3 대기열 60회, COMMIT_CONVENTION 트레일러
- 2026-11-28 · Claude Code · 사전등록 초안 (`feat/prereg`): 가설 위계 · L1 사건 · $t_0$ 설명 변수 · 분석 절차 · P4 밀도 선택 규칙, 분석 코드(생존 · Weibull AFT · 계단 변화점 + 모수 Bootstrap 우도비 · 군집 Bootstrap · TOST · Holm · LOCO C-index · $C_{eff}$ 측정), 결과 가림 장치, 합성 자료 테스트, `docs/deviation_log.md`
- 2026-11-28 · Claude Code · P2 시작 (16:55, `launch_detached.ps1`, 60회). Seed 짝짓기 · 결과 가림 결정, COLLAB-LOG C-012
- 2026-11-28 · Claude Code · P1 빈틈 보완 · P2 준비 (`fix/p1-gaps-p2-prep`): 지속 창 상한 · $S_{\max}$ 확인 연장(`early_stop.py` · `trainer.py`, summary `confirm_extended`), 판정 · 선택 규칙 코드(`src/analysis/selection.py` · `scripts/select_configs.py`, P1 선택 재현 · 출력 고정 4회 표시), 분리 실행 `scripts/launch_detached.ps1` (T-013 해결), 그림 `--unit`, P2 설계 · 대기열 60회
- 2026-11-28 · Claude Code · Gate 2.5 안건 다섯 가지 결정 (`docs/p1-pilot.md` 9절): 선택 규칙 수정 → B-1 h11 · B-2 h12 · B-4 h04 로 바뀜, 지속 창 상한 20K (P2 부터), B-6 예산 동일, B-5 붕괴 진단(T-014). 열린 질문 12 해소 (초기화는 아키텍처별 선택)
- 2026-11-28 · Claude Code · **P1 완료** (`exp/p1-b1`): 2단계 6종 72회 기록 · 그림 6묶음 · 선택, 산출물 모으기(run 100개, `experiments/ARTIFACTS.tsv`), 관찰과 Gate 2.5 안건 (`docs/p1-pilot.md` 8절)
- 2026-11-27 · Claude Code · 학습 중간 가중치 정책 (`feat/snapshots`): `SnapshotConfig`, `snap_<스텝>.pt` + `snapshots.json`, 재개 시 이어 감, 모으기가 `snapshots.json` 을 run 폴더로 복사
- 2026-11-27 · Claude Code · 산출물 모으기 (`feat/collect-outputs`): `scripts/collect_outputs.py` — run 마다 지표 Parquet 을 `experiments/runs/` 로 복사(커밋 · GitHub 백업), 가중치 목록 · sha256 `artifacts.json`, 전체 목록 `experiments/ARTIFACTS.tsv`. `run_queue.py` 가 화면 출력을 `experiments/logs/` 에 남기고 끝날 때 모으기를 자동 실행
- 2026-11-27 · Claude Code · P1 1단계 B-1 12회 기록 · 그림, 선택 h05. 2단계 72회 시작
- 2026-11-27 · Claude Code · P1 설계 (`docs/p1-pilot.md`): 격자 · 선택 규칙 · 단계 진행 결정, 대기열 `p1_b1.yaml`(12) · `p1_rest.yaml`(72), 열린 질문 12 를 P1 격자에 넣음
- 2026-11-27 · Claude Code · T-012 해결: 본체 사용자 환경 변수 `MKL_THREADING_LAYER=SEQUENTIAL`, `verify.ps1` 에 환경 단계, ENVIRONMENT §2
- 2026-11-27 · Claude Code · 학습 곡선 그림 (`feat/viz-curves`): `src/analysis/curves.py` · `scripts/plot_runs.py`, Gate 2 그림 3장(`results/figures/gate2/`), 지표 Parquet 을 `ckpt_every` 마다 저장(진행 중 run 도 그림). 본체 numpy 행렬곱 충돌 발견 · 우회(T-012)
- 2026-11-27 · Claude Code · **Gate 2 통과** (`exp/p0-gate2`): R1 10 Seeds 10/10 Grokking, R2 음성 우연 수준 · 양성 $T_{\mathrm{grok}}$ 200, 원장 16 run 기록. 대기열이 원장 쓰기로 `git_dirty` 를 1 로 만드는 문제 수정(T-011)
- 2026-11-27 · Claude Code · 원장 연결 (`feat/ledger-record`): LEDGER_SCHEMA v1 확정, run_id 자동 생성, `train.py` · `run_queue.py` 가 원장에 start · ok/fail 행을 씀. 열린 질문 2 · 3 해소
- 2026-11-27 · Claude Code · 학습 루프 (`feat/train-loop`): 조기 종료 판정 · CUDA Graph 학습 · 평가 · t0/grok/final 저장 · 재개 · Parquet 지표 · summary.json, `scripts/train.py` · `run_queue.py`, `configs/train/`. 본체 R1 진단으로 초기화 문제 발견 · 수정(T-010), 열린 질문 11 해소 · 12 추가
- 2026-11-27 · Claude Code · 처리량 문서에 모델별 자원 사용(VRAM 0.4~4.0GB · RAM 1.5~2.2GB · CPU 약 1코어 · GPU 포화) 추가
- 2026-11-26 · Claude Code · 학습 스텝 고속화 (`upgrade/fast-step`, T-009 해결): 블록 풀 묶음 계산 · 직접 어텐션 · Router 동기화 제거 → CUDA Graph. Cross-Model 237.7 → 34.4 ms(배치 512), 기본 설정(배치 256)에서 100K 스텝 34분. 동시 실행 · Seed 묶음 실측, 벤치 도구 3개, 기획서 §15.1 예비 실측 반영
- 2026-11-26 · Claude Code · 정돈: 문서의 기획서 참조를 v0.6 으로, README · AGENTS 현재 단계 · tests · configs · scripts README 갱신, TROUBLESHOOTING T-009(Cross-Model 스텝 시간) 추가, 본체 임시 파일 · 머지된 브랜치 정리
- 2026-11-26 · Claude Code · 교차 간선 Adapter 를 후보 392개 전부 사전 할당 (§27.2, 열린 질문 9 해소). 막힌 간선은 출력 · 기울기에 영향 없음을 테스트, 파라미터 표에 'Adapter (활성)' 열
- 2026-11-26 · Claude Code · 기획서 v0.6: 보조 실험 EXP-11 학습 나이테 (§28 — 파라미터 · 기능 · 행동 나이테, head 개입과 무작위 대조, 메시지 대 차단 비교, Pythia-160M MVP, 그림 R1 · R2, 지지 · 반박 표), 문헌 [62] · [63] 원문 확인 후 추가. 기획서 §27.2 와 Adapter 할당 구현의 차이를 열린 질문 9 로 올림
- 2026-11-26 · Claude Code · 연결 구조 (`feat/conn-cross`): 중첩 마스크 · 교차 간선 Adapter · Router(learned · random · hash, Router 0 포함) · B-5 Parallel-Mixing · Cross-Model Top-1 · B-6, 설정 4개, 파라미터 표에 Adapter · Router 열. 열린 질문 8 해소. 초기 Router 의 argmax 가 몇 블록에 몰리는 것 확인(확률은 거의 균등)
- 2026-11-26 · Claude Code · 문제 · 삽질 기록 체계 도입 (strata-local-llm 방식): `docs/TROUBLESHOOTING.md` T-001~008, `docs/COLLAB-LOG.md`(사람 + AI 에이전트) C-001~009 를 지금까지 일로 소급 작성, AGENTS §3 · §11 에 '생긴 날 바로 쓴다' 규칙
- 2026-11-26 · Claude Code · Dense 계열 모델 R1 · B-1~B-4 + 파라미터 계수 · 결정적 초기화 · FP32 로짓 · 인과 마스크 테스트 (`feat/model-dense`), CI 에 CPU PyTorch 추가, 본체 CUDA bf16 테스트 통과
- 2026-11-26 · Claude Code · **정정:** 지난 보고의 "CI 에서 분할 해시 재현"은 틀렸다. `.gitignore` 의 `data/` 가 `configs/data/` 를 숨겨 설정이 커밋되지 않았고 해시 테스트는 건너뛰어졌다. 6c71bf7 로 설정을 커밋하고 패턴을 루트 고정(`/data/` `/checkpoints/` `/runs/` `/build/`)으로 바꿨으며 회귀 테스트를 더했다
- 2026-11-26 · Claude Code · 데이터 생성 · 분할 · 해시 · 숫자 빈도 (`feat/data-modular`), verify 커밋 검사 수정 · 노트북 verify 통과(테스트 32)
- 2026-11-26 · Claude Code · 기획서 v0.5 (블록 구조 · 파라미터 계수 기준 · OS · 원본 위치 확정), STATE 반영
- 2026-11-25 · Claude Code · 측정 전 종료 목록 4개를 채움 (`-Apply` 는 아직 실행하지 않음)
- 2026-11-25 · Claude Code · 노트북 `critconn` 설치(.ps1 BOM 문제 수정) · `main` ruleset 2개 · `env/prep-measure.ps1` 과 본체 기록(기록만, `-Apply` 안 함) · 원격 실행 문서화 · 노트북 · 본체 `verify.ps1` 통과(테스트 16)
- 2026-11-25 · Claude Code · 본체 클론 · deploy key 등록 · `critconn` 설치(시도 3회: defaults 이용약관 → CPU torch → cu132 성공) · 하드웨어 실측 · 본체 `verify.ps1` 통과(ruff · 포맷 · 테스트 15 · 원장)
- 2026-11-25 · Claude Code · 저장소 기본 세팅(뼈대 · 훅 · CI · 템플릿 · 기획서 v0.4 이관) · 훅 단위 테스트 · ruff · 원장 검사 통과 (노트북, uv 임시 환경)
