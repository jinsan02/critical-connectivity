# reports/

결과 보고서와 그림. `record` 커밋이 건드릴 수 있는 경로다. 수치는 원장에서 코드로 뽑는다 — 손으로 옮겨 적지 않는다.

**처음 읽을 문서는 [`final/`](final/README.md)** — P0 ~ P7 확증 판정과 탐색 결과를 한곳에 모은 최종 종합 (새 판정 없음).

| 폴더 | 단계 · 기간 | 내용 | 성격 |
| --- | --- | --- | --- |
| [`final/`](final/README.md) | P0 ~ P7, 11-24 ~ 12-07 | 실행 규모 · 확증 판정 8개 · 탐색에서 남은 것 · 한계 | 종합 |
| [`p1-eda/`](p1-eda/README.md) | P1, 11-28 | 아키텍처 7종 × 학습 설정 12개 EDA · 상관 · 모형 | 탐색 |
| [`p2/`](p2/README.md) | P2, 11-28 ~ 11-29 | 1차 밀도 탐색 (학습 Router · B-5 × ρ 10개 × 3) | 사전등록 중간 값 · 탐색 |
| [`p3/`](p3/README.md) | P3, 11-29 ~ 11-30 | Router 대조 (해시 · 고정 무작위), `routing.md` ρ 0 분배 | 탐색 (H6) |
| [`p4/`](p4/README.md) | P4, 11-30 ~ 12-02 | 정밀 밀도 탐색 · **H3 · H2 · H1 확증 판정** (`density.md`) | 확증 (v1) |
| [`p123/`](p123/README.md) | P1 ~ P3, 11-30 | 통합 분석 | 탐색 |
| [`p1234/`](p1234/README.md) | P1 ~ P4, 12-02 | 종합 분석 | 탐색 |
| [`v2/`](v2/README.md) | P3b · P5, 12-02 ~ 12-04 | Router 분배 강제 · Adapter rank, **H8 · H9 · H2b 판정** (`confirm.md`) | 확증 (v2) |
| [`p12345/`](p12345/README.md) | P1 ~ P5, 12-04 | 파트별 결과와 교호작용 (Router 종류 × ρ) | 탐색 |
| [`p6/`](p6/README.md) | P6, 12-06 ~ 12-07 | 중요 경로 마스크, **H5 판정** (`confirm.md`) | 확증 (v2.1) |
| [`p7/`](p7/README.md) | P7, 12-07 | add113 외부 검증, **H7 판정** (`confirm.md`) | 확증 (v2.2) |

학습 곡선 그림은 [`../results/figures/`](../results/figures/) (`gate2` · `p1_*` · `p2_*` · `p3_*` · `p4_*`) 에 있다.
요약 차트 6장과 구조도 3장 (README · 위키용) 은 [`figures/`](figures/README.md) 에 있다. 원장에서 `figures/plots.py` 로 다시 그린다.
