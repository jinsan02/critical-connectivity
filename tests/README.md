# tests/

pytest. GPU·네트워크 없이 도는 것만 CI 에서 돈다.

| 파일 | 대상 |
| --- | --- |
| `test_hooks.py` | 훅 본체 (커밋 메시지 · pre-commit · 원장), `.gitignore` 가 커밋 대상을 숨기지 않는지 |
| `test_datasets.py` | Gate 1 데이터: 분할 무결성 · 비율 · 해시 재현 · 숫자 빈도 (§7.1.1, §12B-7) |
| `test_models.py` | Gate 1 모델: 파라미터 수 ±1% · FP32 로짓 · 결정적 초기화 · 인과 마스크, CUDA bf16 순전파 · 역전파 (CUDA 있을 때만) |
| `test_connectivity.py` | 중첩 마스크 · Adapter(후보 392개 사전 할당) · Router · Parallel-Mixing · Cross-Model (§5.4~§5.7, §6.2) |
| `test_training.py` | Grokking 사건 판정 · 조기 종료, CPU 학습 · 재개가 끊김 없는 실행과 같음, 대기열, CUDA Graph 학습 = 그래프 없는 학습 |
| `test_fast_paths.py` | 빠른 구현 = 기준 구현: 직접 어텐션 = SDPA, 묶음 계산 = 블록별 계산(출력 · 경로 · 기울기), CUDA Graph 캡처 (T-009) |
| `test_ledger.py` | run_id 규칙 · 원장 쓰기 (STRUCTURE 5절, LEDGER_SCHEMA v1) |
| `test_collect_outputs.py` | 산출물 모으기 (`scripts/collect_outputs.py`) |
| `test_curves.py` | 학습 곡선 그림 (`src/analysis/curves.py`) |
| `test_selection.py` | P1 판정 · 설정 선택 규칙 (`docs/p1-pilot.md` 9.1) |
| `test_stats.py` | 사전등록 v1 통계 (`stats.py` · `density.py`) — 합성 자료 |
| `test_ceff.py` | 유효 연결량 $C_{eff}$ 측정 — 작은 모델, CPU |
| `test_force_route.py` | Router 0 분배 강제 `force_k` (P3b, H8) |
| `test_v2.py` | prereg-v2 분석 (`v2.py` · `neff.py`) — 합성 자료로 방향 · 판정 |
| `test_lottery.py` | P6 간선 중요도 · 마스크 · 2단계 대기열 (prereg-v2.1) |
| `test_p6.py` | prereg-v2.1 H5 분석 — 합성 자료 |
| `test_p7.py` | prereg-v2.2 H7 분석 — 합성 자료로 TOST 방향 · 판정 |
| `test_rings.py` | EXP-11 학습 나이테 지표 — 합성 텐서, CPU |
| `test_ablation.py` | EXP-11 head 선택 · 평균 대체 훅 · 무작위 대조 — 작은 모듈, CPU |

통과 보고에는 skip 수를 같이 적는다 (COLLAB-LOG C-007). 빈 입력으로 조용히 넘어가는 테스트는 실패하게 만든다.
