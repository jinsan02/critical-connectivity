# EXP-11 MVP 환경 · 체크포인트 (저장소 밖)

기획서 v0.6 §28.6. 사람 승인 2026-11-30 (STATE 결정 기록). 측정은 P4 뒤 GPU 로 한다.

| 항목 | 값 |
| --- | --- |
| 체크포인트 | `EleutherAI/pythia-160m-deduped` (Apache-2.0) `step0 · 128 · 256 · 512 · 1000 · 2000 · 4000 · 16000` 의 `model.safetensors` (FP32, 각 649,308,728 바이트) + `config.json`, 토크나이저는 `step16000` 것 |
| 위치 | 본체 `C:\exp11\hf` (HF 캐시 구조, 합계 4.84 GiB). git 에 넣지 않는다 |
| 무결성 | [`manifest-20261130.json`](manifest-20261130.json): 파일마다 크기 · sha256 · HF LFS sha256 대조 결과(모두 일치) · revision 커밋 |
| 환경 | 본체 `C:\exp11\venv` = critconn Python 의 `--system-site-packages` venv. critconn 패키지(torch 2.15.0+cu132 등)는 읽기만 하고, venv 에만 transformers 5.24.1 · tokenizers · safetensors · huggingface_hub 를 PyPI 에서 설치 (critconn `pip freeze` 를 제약으로 걸어 기존 버전 고정). 목록 [`venv-freeze-20261130.txt`](venv-freeze-20261130.txt) |
| 다시 만들기 | 본체에서 `powershell -NoProfile -ExecutionPolicy Bypass -File env\exp11\setup.ps1` (스크립트가 `C:\exp11\download.py` 를 부른다 — 이 폴더의 `download.py` 를 그 자리에 복사) |

- critconn 자체를 바꾸지 않는 이유: P4 가 run 마다 `env_sha256` 을 기록한다.
- conda `--clone` 은 defaults 채널 이용약관 검사에 걸려 쓰지 않았다 (T-016). 약관은 에이전트가 대신 수락하지 않는다.
- pickle 형식 `pytorch_model.bin` 은 받지 않는다.
