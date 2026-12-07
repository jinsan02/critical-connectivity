# reports/figures/

README · 위키에 쓰는 결과 그림과 구조도. 톤은 strata-local-llm 과 같다 (종이색 바탕 · Open Color · 나눔손글씨 펜 · Lucide 아이콘).

| 파일 | 내용 | 수치 출처 |
| --- | --- | --- |
| `01_runs_timeline.png` | run 525회 누적 · 사전등록 동결 시점 | 원장 |
| `02_hypotheses.png` | 확증 가설 8개 추정치 · 신뢰구간 · 판정 기준 | 각 단계 `confirm.md` · `density.md` (동결 코드 출력) |
| `03_density_pgrok.png` | ρ 별 Grokking 비율 (P2 · P4, Wilson 95%) | 원장 |
| `04_router_slopes.png` | Router 종류별 $T_{grok}$ 과 ρ (탐색) | 원장, 기울기는 `reports/p12345/` |
| `05_interventions.png` | H8 분배 강제 · H5 중요 경로 짝 비교 | 원장, 통계는 `reports/v2/` · `reports/p6/` |
| `06_p7_external.png` | add97 대 add113 기울기 | 원장, 통계는 `reports/p7/` |
| `diagrams/01_architecture` | Cross-Model 구조 · 비교 아키텍처 | 기획서 §5 |
| `diagrams/02_phases` | 사전등록 4판과 단계 흐름 | STATE · 보고서 |
| `diagrams/03_run_dataflow` | run 한 번이 판정까지 가는 길 | WORKFLOW |

## 다시 그리기

```powershell
# 차트 (본체 또는 노트북 critconn)
python reports/figures/plots.py
# 구조도: .excalidraw 생성 → 로컬 서버 → 브라우저에서 http://localhost:5178 를 열면 PNG · .excalidraw 를 diagrams/ 에 저장
node reports/figures/diagrams/src/gen.mjs
node reports/figures/diagrams/src/server.mjs
```

`diagrams/*.excalidraw` 는 아이콘까지 들어간 완성본이라 [excalidraw.com](https://excalidraw.com) 에서 바로 열어 고칠 수 있다. 렌더 페이지는 unpkg 에서 Excalidraw 0.17.6 · Lucide 아이콘을 받는다.

글꼴 `fonts/NanumPenScript-Regular.ttf` 는 SIL OFL 1.1 (`fonts/OFL.txt`). 아이콘은 Lucide (ISC).
