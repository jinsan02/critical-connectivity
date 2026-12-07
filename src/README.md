# src/

연구 코드. 구성은 기획서 §16 을 따른다.

| 폴더 | 내용 | 커밋 scope |
| --- | --- | --- |
| `datasets/` | 모듈러 연산 생성 · 분할 (§7) — 구현됨 | `data` |
| `models/` | Dense · MoE · Cross-Model · Parallel-Mixing (§5) — MoE 외 구현됨 | `model` |
| `connectivity/` | Router · Adapter · 마스크 · 가지치기 (§5.6, §6) — 가지치기 외 구현됨 | `conn` |
| `training/` | 학습 루프 · 조기 종료 · 체크포인트 · 재개 (§10.2, §14, §15.2) — 구현됨 | `train` |
| `analysis/` | 판정 · 통계 · 유효 연결량 · $n_{eff}$ · P6 간선 중요도 · P7 동등성 (§10, §12B, 사전등록 5절) — 사전등록 판마다 동결 (`tools/check_commit_msg.py` `FROZEN_PATHS*`) | `analysis` |
