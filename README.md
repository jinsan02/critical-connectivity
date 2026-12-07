# Critical Connectivity

모듈러 덧셈에서 학습 후 뒤늦게 일반화가 나타나는 시점과 모델 간 연결 구조의 관계를 연구합니다.

## 1. 팀 소개

개인 연구

| [노진산](https://github.com/jinsan02) |
|---|
| 실험 설계·대조군과 단계별 채택 판단 |

## 2. 프로젝트 개요

모델이 정답을 외운 뒤 일반화하기까지 걸리는 시간이 실행마다 다릅니다.  
작은 모델 8개를 잇는 연결 밀도 ρ 를 바꾸면 이 시점이 어떻게 달라지는지, 구조와 상관없이 일반화가 '켜지는' 임계 밀도가 있는지를 검정했습니다.  
파라미터 · 학습량 · 연산량을 맞춘 대조군을 먼저 재현하고, 판정 기준은 결과를 보기 전에 사전등록으로 묶었습니다.

**목표** 사전등록한 확증 가설로 '연결 구조가 일반화 창발 시점을 설명한다' 는 주장을 검정합니다.

**상태** 2026-11-24 ~ 12-07 에 P0 ~ P7 실험을 모두 마쳤습니다 (run 525회, GPU 약 170시간). 종합은 [`reports/final/`](reports/final/README.md) 입니다.

## 3. 기술 스택

<img src="https://raw.githubusercontent.com/tandpfun/skill-icons/main/icons/Python-Dark.svg" height="28" alt=""> **Python** <img src="https://raw.githubusercontent.com/tandpfun/skill-icons/main/icons/PyTorch-Dark.svg" height="28" alt=""> **PyTorch**

## 4. WBS

| 작업 | 산출물 |
|---|---|
| 데이터 생성 | [scripts/generate_dataset.py](scripts/generate_dataset.py) |
| 학습 · 대기열 | [scripts/train.py](scripts/train.py) · [scripts/run_queue.py](scripts/run_queue.py) |
| 실험 원장 | [experiments/LEDGER.tsv](experiments/LEDGER.tsv) |
| 사전등록 (4판) | [docs/preregistration.md](docs/preregistration.md) · [v2](docs/preregistration-v2.md) · [v2.1](docs/preregistration-v2.1.md) · [v2.2](docs/preregistration-v2.2.md) |
| 단계별 보고서 | [reports/](reports/README.md) |
| 최종 종합 | [reports/final/README.md](reports/final/README.md) |
| 단계 판정 | [STATE.md](STATE.md) |

## 5. 요구사항 명세

- Gate 2: 재현 앵커 R1 이 Seed 10개 중 8개 이상에서 Grokking 하고, 음성 대조는 우연 수준이어야 합니다. ([#12](https://github.com/jinsan02/critical-connectivity/issues/12))
- 사전등록 뒤 판정 기준 · 분석 코드를 바꾸면 `Deviation:` 트레일러와 [변경 기록](docs/deviation_log.md)을 남깁니다. 커밋 훅이 동결 파일을 검사합니다.
- 확증 판정은 동결 코드 출력만 씁니다. 탐색 결과는 '판정 아님' 으로 따로 적습니다.

## 6. 데이터 구조

```mermaid
flowchart LR
    N0["실험 조건과 시드"] --> N1["학습 실행"] --> N2["실행 원장"] --> N3["Gate 판정"]
```

[Wiki · 데이터 구조](https://github.com/jinsan02/critical-connectivity/wiki/Portfolio-Guide#데이터-구조)

## 7. 주요 프로시저

```mermaid
flowchart LR
    N0["모듈러 덧셈"] --> N1["조건별 학습"] --> N2["실행 원장"] --> N3["사전등록 판정"]
```

[Wiki · 기능 하나의 데이터 흐름](https://github.com/jinsan02/critical-connectivity/wiki/Portfolio-Guide#데이터-흐름)

## 8. 수행 결과

**확증 가설 8개 중 지지된 것은 없습니다** (지지 안 됨 7, 판정 불가 1).

| 가설 | 내용 | 결과 | 판정 |
|---|---|---|---|
| H3 | 학습 Router 군집에 임계 밀도가 있다 | ΔAIC −3.50 (기준 ≥ 4) | 지지 안 됨 |
| H2 | 유효 연결량 $C_{eff}$ 가 시점 예측을 낫게 한다 | Δ C-index −0.022 | 지지 안 됨 |
| H1 | 두 아키텍처의 임계점이 같다 | 정의 안 된 반복 33.4% | 판정 불가 |
| H8 | 첫 Router 분배를 넓히면 늦다 | 단측 p 0.649 | 지지 안 됨 |
| H9 | Adapter rank 가 작으면 늦다 | 단측 p 0.098 | 지지 안 됨 |
| H2b | $C_{eff}$ 가 다른 지표를 넘어 예측을 더한다 | Δ +0.155 (CI −0.104 ~ +0.369) | 지지 안 됨 |
| H5 | 중요 경로 마스크가 무작위 마스크보다 빠르다 | 시간 비 ×1.07 | 지지 안 됨 |
| H7 | p = 113 에서도 ρ 기울기가 같다 | Δβ +0.765 (90% CI +0.123 ~ +1.475) | 지지 안 됨 (정밀하지 않음) |

- 임계 밀도 대신 완만한 기울기가 보였습니다. ρ 가 시점을 크게 바꾸는 것은 학습 Router 였고, 고정 무작위 Router 는 약하게, 해시 Router · B-5 는 거의 반응하지 않았습니다 (탐색).
- 같은 ρ 에서 B-5 Parallel-Mixing 이 학습 Router 군집보다 약 6배 빨랐습니다. 아키텍처 차이가 밀도 효과보다 큽니다.
- 관찰에서 보인 구조 지표(Router 분배 · 중요 간선)는 직접 바꾸는 실험에서 효과가 재현되지 않았습니다.

![P2 학습 Router 군집의 ρ 별 Grokking 시점입니다. 저밀도에서 늦고 실패가 많지만, 뚜렷한 문턱 없이 완만하게 변합니다.](https://raw.githubusercontent.com/jinsan02/critical-connectivity/fbe4ed6/results/figures/p2_cross/tgrok.png)

P2 학습 Router 군집의 ρ 별 Grokking 시점입니다. 조건마다 3회일 때는 6% 와 10% 사이에 문턱이 있어 보였지만, 그 구간을 20회씩 다시 돌린 P4 에서 문턱은 보이지 않았습니다.

자세한 수치와 한계는 [최종 종합](reports/final/README.md)에 있습니다.

## 9. 회고

학습한 모델이 뒤늦게 일반화하는 모습을 한 번 관찰해도, 연결 구조 때문인지 그 실행의 초기값 때문인지 구분하기 어렵습니다.  
그래서 대조군을 여러 Seed 로 먼저 재현했고, 판정 기준은 결과를 보기 전에 묶었습니다.  
조건당 3회에서 보인 계단은 20회에서 비탈이 됐고, 관찰에서 강했던 상관 두 개는 직접 바꾸자 사라졌습니다.  
가설은 지지되지 않았지만, 미리 정한 규칙이 탐색 범위와 판정을 정했기 때문에 '임계점을 못 찾았다' 가 아니라 '이 범위에는 없다' 고 말할 수 있습니다.  
과제는 모듈러 덧셈 하나, 파라미터 예산은 64M 하나라서 다른 과제 · 규모로 일반화하지 않습니다.

## 10. 라이선스

코드는 [MIT](LICENSE), 문서 · 보고서 · 결과(그림 · 원장 · run 산출물)는 [CC BY 4.0](LICENSE-docs.md) 입니다. 범위는 `LICENSE-docs.md` 표를 따릅니다.
