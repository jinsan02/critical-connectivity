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

## 측정 (P4 뒤 GPU)

지표 코드는 `src/analysis/rings.py` (테스트 `tests/test_rings.py`), 실행은 `scripts/exp11_measure.py` 다. 본체에서:

```powershell
$env:HF_HUB_OFFLINE = '1'
C:\exp11\venv\Scripts\python.exe scripts\exp11_measure.py --hf-root C:\exp11\hf --out results\exp11\pythia160m-deduped
```

- 고정 입력: 길이 50 무작위 토큰열을 한 번 반복한 1,000 개 (§28.4). 토큰 ID 는 1,000 ~ 49,999 에서 고르게 뽑는다 (특수 · 짧은 토큰 쪽을 피하려는 선택, 측정 전에 정함). 탐색 집합 A (seed 0), 개입 검증 집합 B (seed 1, 토큰 · 해시만 저장), 반복 없는 대조 (seed 2). sha256 은 `inputs.json` 에 남는다.
- 반복 패턴 탐지 점수: 두 번째 복사본의 $r_i$ 위치에서 첫 복사본의 $r_{i+1}$ 위치로 가는 어텐션 가중치, $i = 1..49$ 평균. 행동 지표는 두 번째 복사본에서 $r_2..r_{50}$ 예측 (로짓 차이 · 손실 · top-1). 출력층 50,304 칸 중 토크나이저 밖 27 칸은 뺀다.
- Pythia-160M-deduped 는 선형층 · LayerNorm 모두 bias 가 있다 (텐서 148 개 전부 측정, N/A 없음). 회전 위치 임베딩은 파라미터가 없다.
- 개입(head mean ablation, §28.5)과 그림 R1 · R2 는 다음 단계다.

**동작 확인 (2026-11-30, 본체 CPU 2 스레드, P4 진행 중이라 GPU 는 쓰지 않음).** `--n 40 --steps 0 1000` 로 돌렸고 체크포인트당 약 11 초가 걸렸다. step0 의 최고 탐지 점수는 0.016 이고 반복 정확도는 0 이다. step1000 은 최고 탐지 점수 0.964 (4층 head 10), 반복 정확도 0.478 이다. 반복 없는 대조에서는 점수가 0.02 아래다. induction head 가 약 1,000 스텝에 나타난다는 [63] 의 보고와 같은 경향이다 (표본 40 개의 점검이고 결과로 쓰지 않는다).

**결과 (2026-12-02):** 본체 GPU 로 8개 체크포인트를 모두 쟀다 → [`results/exp11/pythia160m-deduped/`](../../results/exp11/pythia160m-deduped/README.md).
