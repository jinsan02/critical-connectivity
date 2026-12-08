# Critical Connectivity

작은 모델 8개를 잇는 연결 밀도 ρ 가 일반화 창발(Grokking) 시점을 설명하는지, 구조와 상관없는 임계 밀도가 있는지 검정했습니다. 사전등록한 확증 가설 8개를 run 525회로 판정했고, 지지된 가설은 없었습니다.

[최종 종합](reports/final/README.md) · [위키 · 설계와 검증](https://github.com/jinsan02/critical-connectivity/wiki/Portfolio-Guide) · [현재 상태](STATE.md) · Hugging Face [데이터셋](https://huggingface.co/datasets/haribomalibu/critical-connectivity-runs) · [체크포인트](https://huggingface.co/haribomalibu/critical-connectivity-checkpoints)

## 1. 팀 소개

개인 연구입니다. 사람이 연구 질문 · 판정 기준 · 채택 결정을 맡고, AI 코딩 에이전트가 구현 · 실행 운영 · 기록을 맡았습니다.

| <img src="https://github.com/jinsan02.png" width="90"> | <img src="https://img.shields.io/badge/Claude_Code-D97757?style=for-the-badge&logo=anthropic&logoColor=white" height="28"> |
| :---: | :---: |
| [**jinsan02**](https://github.com/jinsan02) | **Claude Code** |
| 연구 질문 · 대조군 · 사전등록 기준 결정, 단계별 채택 판단 | 모델 · 학습 · 분석 코드, 무인 실행 운영, 보고서 · 기록 |

## 2. 프로젝트 개요

| 항목 | 내용 |
| --- | --- |
| 프로젝트명 | **critical-connectivity** — 모델 사이 연결 밀도와 Grokking 시점 |
| 한 줄 소개 | 8M 모델 8개를 Router 와 교차 간선으로 잇는 Cross-Model 을 만들고, 교차 간선을 켜는 비율 ρ 를 바꿔 모듈러 덧셈(p = 97)에서 Grokking 시점이 어떻게 달라지는지 봅니다 |
| 필요성 (배경) | 모델이 정답을 외운 뒤 일반화하기까지 걸리는 시간은 실행마다 크게 흔들립니다. 조건마다 몇 번 돌려 본 인상으로는 '어느 밀도를 넘으면 켜진다' 는 그림이 쉽게 보입니다. 그래서 **대조군을 먼저 재현하고, 판정 기준과 분석 코드를 결과보다 먼저 묶는 실험 체계**가 필요했습니다 |
| 목표 | ① 파라미터 · 학습량 · 연산량을 맞춘 비교 ② 모든 run 을 원장 1행으로 남김 ③ 사전등록한 기준으로만 확증 판정 |
| 결과 | 확증 가설 8개 중 지지 0 (지지 안 됨 7 · 판정 불가 1). 임계 밀도 대신 학습 Router 에서만 강한 완만한 기울기 |

## 3. 기술 스택

| 영역 | 기술 | 쓰임 |
| --- | --- | --- |
| **모델 · 학습** | ![PyTorch](https://img.shields.io/badge/PyTorch_2.15-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA_13.2-76B900?style=flat-square&logo=nvidia&logoColor=white) | 블록 풀 묶음 계산 · fused AdamW · CUDA Graph, bf16 (로짓 FP32) |
| **분석** | ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) | 생존 분석 (KM · Weibull AFT) · 변화점 모형 · 군집 Bootstrap · TOST · Holm · C-index |
| **운영** | ![Windows](https://img.shields.io/badge/Windows_11-0078D6?style=flat-square&logo=windows&logoColor=white) ![PowerShell](https://img.shields.io/badge/PowerShell-5391FE?style=flat-square&logo=powershell&logoColor=white) ![conda](https://img.shields.io/badge/conda--forge-44A833?style=flat-square&logo=anaconda&logoColor=white) | 대기열 · SSH 와 분리 실행(WMI) · 환경 고정 |
| **기록 · 재현** | ![Git](https://img.shields.io/badge/Git_hooks-F05032?style=flat-square&logo=git&logoColor=white) ![TSV](https://img.shields.io/badge/LEDGER.tsv-append--only-1971C2?style=flat-square) | 원장 · 사전등록 동결 파일 검사 · 기록/코드 분리 |
| **시각화** | ![matplotlib](https://img.shields.io/badge/matplotlib-11557C?style=flat-square) ![Excalidraw](https://img.shields.io/badge/Excalidraw-6965DB?style=flat-square&logo=excalidraw&logoColor=white) | 결과 차트 · 구조도 ([`reports/figures/`](reports/figures/)) |

| 장비 · 설정 | 값 |
| --- | --- |
| GPU | RTX 5070 Ti 16GB 한 장 (본체), 노트북에서 SSH 로 운영 |
| 과제 | 모듈러 덧셈 a + b mod 97 (외부 검증 p = 113), 학습 비율 40%, 최대 100K 스텝 |
| 예산 | 블록 파라미터 64M (Cross-Model 은 활성 8M), 아키텍처마다 같은 탐색 예산으로 조율 |

## 4. WBS

11일 동안 커밋 109개 · PR 51개를 남겼습니다. 실험 기록은 `record` 커밋, 코드는 `feat` · `fix` 로 나눴습니다.

| 날짜 | 단계 | 주요 작업 |
| --- | --- | --- |
| 11-25 ~ 11-26 | 환경 · 구현 | 저장소 · 훅 · CI, conda 환경, 데이터 · 모델 · 연결 구조, 학습 스텝 고속화 (Cross-Model 237.7 → 34.4 ms) |
| 11-27 | Gate 2 | 학습 루프 · 원장, R1 10 Seeds 10/10 Grokking, 음성 대조 우연 수준 |
| 11-27 ~ 11-28 | P1 파일럿 | 7종 × 12회 = 84, 아키텍처별 학습 설정 선택 |
| 11-28 | 사전등록 v1 | 가설 · 분석 코드 동결, 태그 `prereg-v1` |
| 11-28 ~ 12-02 | P2 · P3 · P4 | 밀도 탐색 · Router 대조 · 정밀 밀도 (280회), H3 · H2 · H1 판정 |
| 12-02 ~ 12-04 | v2 · P3b · P5 | 분배 강제 · Adapter rank (75회), H8 · H9 · H2b 판정 |
| 12-04 ~ 12-07 | v2.1 · P6 | 중요 경로 마스크 (45회), H5 판정 |
| 12-06 ~ 12-07 | v2.2 · P7 | add113 외부 검증 (25회), H7 판정, 최종 종합 |

## 5. 요구사항 명세

| ID | 관점 | 요구사항 | 판정 기준 | 결과 |
| --- | --- | --- | --- | --- |
| R1 | 재현 | 비교 전에 Grokking 자체를 재현합니다 | R1 10 Seeds 중 8개 이상, 음성 대조 우연 ±2%p ([#12](https://github.com/jinsan02/critical-connectivity/issues/12)) | 10/10, 음성 0.0088 ~ 0.0093 |
| R2 | 공정한 비교 | 파라미터 · 학습량 · 탐색 예산을 맞춥니다 | 파라미터 수 설계값 ±1% pytest, 아키텍처마다 같은 격자 12회 | P1 84회로 설정 선택 |
| R3 | 사전등록 | 판정 기준 · 분석 코드는 결과를 보기 전에 묶습니다 | 태그 뒤 동결 파일을 고치면 커밋 훅이 `Deviation:` 을 요구 | 4판, 변경 D-001 ~ D-005 |
| R4 | 데이터 | 모든 run 은 원장 1행, 실패도 남깁니다 | 설정 · 환경 해시 · 결과, append-only | run 525회 (P2 이후 실패 0) |
| R5 | 외부 검증 | 마지막 검증 자료는 따로 둡니다 | lockbox, 태그 `lockbox-opened` 뒤에만 실행 | P7 25회 |
| R6 | 기록 | 문제와 협업 삽질은 생긴 날 남깁니다 | TROUBLESHOOTING · COLLAB-LOG | T-001 ~ T-019 · C-001 ~ C-020 |

## 6. 모델 구조

<img src="reports/figures/diagrams/01_architecture.png" width="900">

Router 0 이 입력을 체인 하나로 보내고, 층마다 Router 가 다음 체인을 고릅니다. 체인을 건너는 교차 간선은 후보 392개 중 ρ 만큼만 켜집니다. 비교 대상 B-5 Parallel-Mixing 은 같은 블록 · 같은 그래프에서 모든 경로를 동시에 씁니다.

## 7. 주요 프로시저

<img src="reports/figures/diagrams/02_phases.png" width="900">

판정 v1 에서 임계점이 보이지 않자, 탐색에서 나온 새 질문(구조 효과는 어디서 오나)을 사전등록 v2 · v2.1 · v2.2 로 다시 묶어 검정했습니다.

<img src="reports/figures/diagrams/03_run_dataflow.png" width="900">

run 한 번은 설정 해시에서 원장 1행 · 산출물까지 코드가 남기고, 판정은 동결된 분석 코드만 씁니다. 그림 원본(`.excalidraw`)은 [`reports/figures/diagrams/`](reports/figures/diagrams/)에 있어 [excalidraw.com](https://excalidraw.com) 에서 열어 고칠 수 있습니다.

## 8. 수행 결과

### 8-1. 확증 가설 8개: 지지 0

![확증 가설 8개](reports/figures/02_hypotheses.png)

주황은 추정치와 신뢰구간, 점선은 판정 기준선, 초록 띠는 동등성 범위입니다. 기준은 모두 결과를 보기 전에 사전등록으로 동결했습니다. 귀무가설 "파라미터 · 학습량 · 연산량을 통제하면 연결 구조는 일반화 창발을 설명하지 못한다" 를 기각하지 못했습니다.

### 8-2. 임계 밀도는 없었다

![P(Grokking) 과 ρ](reports/figures/03_density_pgrok.png)

조건마다 3회 돌린 P2 에서는 ρ 6% 와 10% 사이에 문턱이 있어 보였습니다. 사전등록 규칙이 그 구간에 밀도 4개를 골랐고, 20회씩 다시 돌린 P4 에서 Grokking 비율은 15 · 13 · 15 · 17/20 으로 거의 평평했습니다. 변화점 모형은 선형보다 나을 것이 없었습니다 (ΔAIC −3.50).

### 8-3. ρ 가 시점을 크게 바꾸는 것은 학습 Router (탐색)

![Router 종류별 시점](reports/figures/04_router_slopes.png)

log $T_{grok}$ 의 ρ 기울기는 학습 Router −2.00, 고정 무작위 Router −0.85, 해시 Router −0.04, B-5 +0.02 였습니다 (P2 ∪ P3 ∪ P4 280회, 교호작용 Holm p 0.001). 같은 ρ 에서 B-5 는 학습 Router Cross-Model 보다 약 6배 빨랐습니다. 아키텍처 차이가 밀도 효과보다 큽니다.

### 8-4. 관찰 상관은 개입에서 사라졌다

![개입 실험](reports/figures/05_interventions.png)

처음 1,000 스텝의 Router 분배는 관찰에서 시점과 강하게 묶였고 새 자료에서도 재현됐습니다. 분배를 직접 강제하자 순서가 없었습니다 (H8). 다 배운 모델에서 고른 '중요 간선' 은 Seed 사이에 무작위 수준으로만 겹쳤고, 새 run 에 옮겨도 무작위 마스크와 차이가 없었습니다 (H5). 학습이 끝난 뒤 잰 구조 지표는 그 run 의 결과를 요약할 뿐, 다른 run 의 학습을 바꾸는 손잡이는 아니었습니다.

### 8-5. 외부 검증: 방향은 남았지만 크기는 다르다

![P7 외부 검증](reports/figures/06_p7_external.png)

lockbox 로 남겨 둔 p = 113 에서도 ρ 가 높을수록 빨랐지만 (기울기 −1.25), add97 (−2.00) 과 같다고 말할 만큼 정밀하지 않았습니다 (Δβ 90% CI +0.123 ~ +1.475, 동등성 범위 ±0.999).

### 8-6. 실험 운영

![run 누적](reports/figures/01_runs_timeline.png)

11일 동안 run 525회, 원장 wall 합 약 170시간입니다. 긴 대기열은 SSH 와 분리해 띄우고(WMI), 노트북을 덮어도 본체에서 계속 돌았습니다. 12-04 ~ 12-06 의 빈칸은 GPU 를 다른 프로젝트에 넘긴 기간입니다. 그림은 원장에서 [`reports/figures/plots.py`](reports/figures/plots.py) 로 다시 그립니다.

## 9. 회고

조건당 3회에서 또렷했던 계단이 20회에서는 비탈이 됐습니다.  
관찰에서 강했던 상관 두 개는 직접 바꾸자 사라졌습니다.  
가설은 지지되지 않았지만, 미리 정한 규칙이 탐색 범위와 판정을 정했기 때문에 '임계점을 못 찾았다' 가 아니라 '이 범위에는 없다' 고 말할 수 있습니다.  
과제는 모듈러 덧셈 하나, 파라미터 예산은 64M 하나라서 다른 과제 · 규모로 일반화하지 않습니다.

---

<details>
<summary><b>저장소 구조 · 규칙</b></summary>

| 경로 | 내용 |
| --- | --- |
| [`STATE.md`](STATE.md) | 현재 위치 · 결정 기록 · 다음 할 일 |
| [`experiments/LEDGER.tsv`](experiments/LEDGER.tsv) | 원장 (append-only, 스키마 [`docs/LEDGER_SCHEMA.md`](docs/LEDGER_SCHEMA.md)) |
| [`docs/`](docs/README.md) | 사전등록 4판 · 변경 기록 · 설계 · [`TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) · [`COLLAB-LOG.md`](docs/COLLAB-LOG.md) |
| [`reports/`](reports/README.md) | 단계별 보고서 · [최종 종합](reports/final/README.md) · [그림](reports/figures/) |
| [`src/`](src/README.md) · [`scripts/`](scripts/README.md) · [`configs/`](configs/README.md) | 연구 코드 · 실행 진입점 · 설정 |

규칙 본문은 [`docs/RULES.md`](docs/RULES.md) 한 곳에만 있습니다. 원장 행은 고치거나 지우지 않고, `record` 커밋에 코드를 섞지 않습니다. 사전등록 뒤 판정 기준을 약하게 바꿔 통과시키지 않습니다.

코드는 [MIT](LICENSE), 문서 · 보고서 · 결과(그림 · 원장 · run 산출물)는 [CC BY 4.0](LICENSE-docs.md) 입니다. 그림 글꼴 나눔손글씨 펜은 [OFL](reports/figures/fonts/OFL.txt) 입니다.
</details>
