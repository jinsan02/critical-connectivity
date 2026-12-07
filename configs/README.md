# configs/

실험 설정 YAML. 파일 하나가 run 하나를 완전히 정한다. 설정 해시가 원장의 `config_sha256` 이다.

| 폴더 | 내용 | 확인 |
| --- | --- | --- |
| `data/` | 데이터 · 분할 (p, 분할 방식, seed, 비율, 분할 해시). 본 과제 `add97`, 외부 검증 `add113` (P7), 민감도 `add97_comm`, Gate 2 `r1_add113` · `r2neg_add113` · `r2pos_add113` | `scripts/generate_dataset.py` |
| `model/` | 아키텍처 (폭 · 층 · 헤드 · FFN · 정규화 · 활성 함수, 설계값 12d²L). 군집 모델은 `density` · `mask_seed` · `adapter_rank` · `router` 도 정한다. Router 대조 `cross_model_hash` · `cross_model_random` | `scripts/count_params.py` |
| `train/` | 학습 설정 (`base.yaml` = 기획서 §14 초기값, `r1.yaml` = [8] 설정) · 조기 종료 | `scripts/train.py` |
| `queue/` | 단계별 대기열: `p0_gate2` · `p1_b1` · `p1_rest` · `p2` · `p3` · `p4` · `p3b` · `p5` · `p6a` · `p6b` · `p7` (`example.yaml` 은 형식 예) | `scripts/run_queue.py --dry-run` |

사전등록 뒤 동결된 설정 (`train/base.yaml`, `queue/p3b` · `p5` · `p6a` · `p7`, `data/add113`) 을 바꾸면 `Deviation:` 트레일러가 필요하다 (`tools/check_commit_msg.py`).
