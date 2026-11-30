# Critical Connectivity

모듈러 덧셈에서 학습 후 뒤늦게 일반화가 나타나는 시점과 모델 간 연결 구조의 관계를 연구합니다.

## 1. 팀 소개

개인 연구

| [노진산](https://github.com/jinsan02) |
|---|
| 실험 설계·대조군과 단계별 채택 판단 |

## 2. 프로젝트 개요

모델이 정답을 외운 뒤 일반화하기까지 걸리는 시간이 실행마다 다릅니다.  
구조가 달라도 통하는 임계 연결 밀도가 있는지 보려면 대조군부터 재현해야 합니다.  
이 저장소는 파일럿과 본실험을 구분합니다.

**목표** 반복 실험과 대조군으로 연결 밀도 가설을 검정할 조건을 정합니다.

## 3. 기술 스택

<img src="https://raw.githubusercontent.com/tandpfun/skill-icons/main/icons/Python-Dark.svg" height="28" alt=""> **Python** <img src="https://raw.githubusercontent.com/tandpfun/skill-icons/main/icons/PyTorch-Dark.svg" height="28" alt=""> **PyTorch**

## 4. WBS

| 작업 | 산출물 |
|---|---|
| 데이터 생성 | [scripts/generate_dataset.py](https://github.com/jinsan02/critical-connectivity/blob/1cd5b5814afd2287880e491cfd220bdc63301cf8/scripts/generate_dataset.py) |
| 실험 원장 | [experiments/LEDGER.tsv](https://github.com/jinsan02/critical-connectivity/blob/1cd5b5814afd2287880e491cfd220bdc63301cf8/experiments/LEDGER.tsv) |
| 단계 판정 | [STATE.md](https://github.com/jinsan02/critical-connectivity/blob/1cd5b5814afd2287880e491cfd220bdc63301cf8/STATE.md) |

## 5. 요구사항 명세

Gate 2의 양성·음성 대조를 점검하고 파일럿 관찰과 본실험 결론을 구분합니다.

[#12 Gate 2: R1 재현 앵커 10 Seeds + R2 음성 · 양성 대조](https://github.com/jinsan02/critical-connectivity/issues/12)

## 6. 데이터 구조

```mermaid
flowchart LR
    N0["실험 조건과 시드"] --> N1["학습 실행"] --> N2["실행 원장"] --> N3["Gate 판정"]
```

[Wiki · 데이터 구조](https://github.com/jinsan02/critical-connectivity/wiki/Portfolio-Guide#데이터-구조)

## 7. 주요 프로시저

```mermaid
flowchart LR
    N0["모듈러 덧셈"] --> N1["조건별 학습"] --> N2["실행 원장"] --> N3["대조군 판정"]
```

[Wiki · 기능 하나의 데이터 흐름](https://github.com/jinsan02/critical-connectivity/wiki/Portfolio-Guide#데이터-흐름)

## 8. 수행 결과

11월 28일 원장 기준 Gate 2를 통과했습니다. R1 시드 10개 모두에서 Grokking을 관찰했고, P1 파일럿 7종×12회도 마쳤습니다. 임계 연결 밀도 가설은 아직 판정 전입니다.

![P1 파일럿 보고서의 시간별 곡선입니다. 임계 밀도는 후속 실험에서 검정합니다.](https://raw.githubusercontent.com/jinsan02/critical-connectivity/1cd5b5814afd2287880e491cfd220bdc63301cf8/reports/p1-eda/km.png)

P1 파일럿 보고서의 시간별 곡선입니다. 임계 밀도는 후속 실험에서 검정합니다.

[기존 상세 문서](https://github.com/jinsan02/critical-connectivity/blob/1cd5b5814afd2287880e491cfd220bdc63301cf8/README.md)

## 9. 회고

학습한 모델이 뒤늦게 일반화하는 모습을 한 번 관찰해도, 연결 구조 때문인지 그 실행의 초기값 때문인지 구분하기 어렵습니다.  
그래서 대조군에서 현상이 재현되는지 여러 시드로 먼저 확인했습니다.  
파일럿에서 찾은 조건은 후속 실험의 후보로 남겼고, 임계 연결 밀도에 대한 결론은 열어 두었습니다.

## 10. 라이선스

코드는 [MIT](LICENSE), 문서 · 보고서 · 결과(그림 · 원장 · run 산출물)는 [CC BY 4.0](LICENSE-docs.md) 입니다. 범위는 `LICENSE-docs.md` 표를 따릅니다.
