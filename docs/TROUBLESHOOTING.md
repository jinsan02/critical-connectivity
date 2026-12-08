# 트러블슈팅 기록

연구 · 실험 중 생긴 **시스템 문제**를 한 건씩 남깁니다. 해결 방향은 사용자와 토의해서 정하고, 정해지기 전에는 상태를 `토의 필요`로 둡니다.
사람과 AI 에이전트가 같이 일하다 생긴 헛수고 · 착각 · 소통 문제는 [`COLLAB-LOG.md`](COLLAB-LOG.md)에 씁니다.

다른 문서와 나누는 기준:

- 수치 결과는 원장(`experiments/LEDGER.tsv`), 결정은 `STATE.md`에 둡니다.
- 버그가 기존 run 을 무효화하면 `fix` 커밋의 `Invalidates:` 트레일러에 run_id 를 적습니다. 여기에는 그 경위를 씁니다.
- 기획서에서 벗어난 결정은 `docs/deviation_log.md`(예정)에 씁니다.
- 여기에는 **무엇이 왜 잘못됐고 어떻게 고쳤는지**만 씁니다.

상태: `토의 필요` · `조치 중` · `해결` · `보류`
영역: `env` · `infra` · `data` · `model` · `conn` · `train` · `analysis` (커밋 scope 와 같음)
단계: `S0` 저장소 · `E0` 환경 · `G1`~ Gate (STATE.md 진행표와 같음)

## 목록

| # | 날짜 | 제목 | 영역 | 상태 |
| --- | --- | --- | --- | --- |
| T-019 | 12-06 | worktree(`C:\cc-dev`)에서 돈 P6 1단계 대기열이 끝나며 기존 run 455개의 `artifacts.json` · `ARTIFACTS.tsv` 행을 '체크포인트 없음' 으로 다시 씀, 첫 실행은 `experiments\logs` 가 없어 시작도 못 함 | infra | 해결 (P6 행만 남기고 되돌림, 기록 전 확인) |
| T-018 | 12-04 | P4 · P5 run 이 모두 `git_dirty 1` 로 기록됨 — 앞 대기열의 산출물 모으기가 `experiments/ARTIFACTS.tsv` 를 고침 | train · infra | 조치 중 (코드 변경 없음 확인, 검사 제외 목록 수정은 사람 결정) |
| T-017 | 12-02 | Gate 1 측정 전 정리(`prep-measure -Apply`)가 SSH 계정과 데스크톱 계정이 달라 `Stop-Process` 확인 대기로 25분 멈춤 | infra · env | 해결 (정리 단계만 끊고 측정, 조건 기록) |
| T-016 | 11-30 | EXP-11 용 `conda create --clone critconn` 이 defaults 채널 이용약관 검사에서 멈춤 (T-002 재발) | env | 해결 (venv `--system-site-packages`) |
| T-015 | 11-30 | B-5 Parallel-Mixing 은 같은 Seed · 같은 학습 설정이어도 첫 100 스텝부터 곡선이 달라짐 (Cross-Model 은 비트 단위로 같음) | conn · train | 보류 (12-08 원인 확인: `_mix` 의 `index_add` atomic 덧셈. 고치면 학습 경로가 바뀌어 코드는 그대로) |
| T-014 | 11-28 | B-5 Parallel-Mixing 이 wd 0.1 에서 몸통 기울기를 잃고 출력이 정답 분포 평균에 고정됨 | conn · train | 보류 (12-08 진단: 갇힘은 확률적 6/7, wd 0.1 은 몸통 가중치를 거의 줄이지 못함. 인과는 추정. 고른 설정에는 없음) |
| T-013 | 11-27 | 노트북 SSH 가 끊기자 그 안에서 띄운 P1 대기열의 노트북 작업이 exit 4 로 끝남 (본체 프로세스는 생존) | infra | 해결 (`scripts/launch_detached.ps1`, WMI) |
| T-012 | 11-27 | 본체 critconn 에서 numpy 행렬곱이 0xC06D007F 로 프로세스째 죽음 (MKL · OpenMP) | env | 해결 (본체 사용자 환경 변수 SEQUENTIAL) |
| T-011 | 11-27 | 대기열의 원장 쓰기 때문에 이후 run 이 모두 `git_dirty 1` 로 기록됨 | train · infra | 해결 (기록 출력 경로를 검사에서 제외) |
| T-010 | 11-27 | R1 이 [8] 설정으로 100K 스텝 안에 Grokking 하지 않음 — 초기화 스케일 | train · model | 해결 (R1 init_std 1/√d) |
| T-009 | 11-26 | Cross-Model 학습 스텝이 Dense-64M 보다 약 8배 느림 (간이 측정) | conn · model | 해결 (묶음 계산 · CUDA Graph, 6.9×) |
| T-008 | 11-26 | `.gitignore` 의 `data/` 가 `configs/data/` 까지 숨겨 분할 설정이 커밋되지 않음, CI 해시 테스트는 건너뜀 | data · infra | 해결 (6c71bf7, PR #2) |
| T-007 | 11-26 | verify 가 멀쩡한 커밋 메시지를 거부 (PowerShell 파이프가 한국어를 깨뜨림) | infra | 해결 (ca35298) |
| T-006 | 11-25 | 노트북 PowerShell 5.1 이 BOM 없는 `.ps1` 을 CP949 로 읽어 구문 오류 | env · infra | 해결 (a9a6fdf, 테스트) |
| T-005 | 11-25 | `*>>` 로 남긴 설치 로그가 UTF-16 이라 읽으면 깨짐 | infra | 해결 (Out-File utf8) |
| T-004 | 11-25 | verify 가 `python -m ruff` 로 ruff 를 못 찾음 | infra | 해결 (fce0999) |
| T-003 | 11-25 | PyTorch 가 CPU 빌드(2.15.0+cpu)로 설치됨 | env | 해결 (f22277b) |
| T-002 | 11-25 | conda 기본 채널 이용약관 단계에서 환경 생성이 멈춤 | env | 해결 (9faa3b3) |
| T-001 | 11-24 | 노트북에 Python 이 없음 (WindowsApps 별칭만 있음) | env · infra | 해결 (훅 `-c` 확인, 노트북 critconn) |

## 양식 (새 항목은 목록 맨 위와 아래 본문 맨 위에 추가)

```
## T-NNN 제목
- 날짜 · 단계 · 영역:
- 상태:
### 발생 로그
(오류 메시지 · 명령 · 출력 원문, 관련 run_id · 커밋)
### 상황 분석
(원인 가설 → 확인한 근거. 확인 안 된 것은 '추정' 으로 표시)
### 영향
(무효가 된 run · 결과, 다시 할 것)
### 개선 · 조치
(한 일, 남은 선택지. 토의 결과와 날짜)
### 재발 방지
```

---

## T-019 worktree 에서 돈 대기열이 기존 run 455개의 산출물 기록을 '체크포인트 없음' 으로 다시 씀
- 날짜 · 단계 · 영역: 2026-12-06 · P6 1단계 · infra
- 상태: 해결 — P6 run 10개의 행만 남기고 나머지는 `git restore` 로 되돌렸다. 기록 커밋 전에 확인한다

### 발생 로그
- 16:43 첫 실행: 띄우는 스크립트가 출력을 `C:\cc-dev\experiments\logs\launch-p6a-*.log` 로 보냈는데 그 폴더가 없어 PowerShell 리디렉션이 실패했고, 대기열은 시작되지 않았다 (GPU 0%, 프로세스 없음). 폴더를 만드는 줄을 넣어 16:44 에 다시 띄웠다.
- 18:32 대기열 끝: `산출물 모으기: run 465개, 빠진 것 있는 run 455개`. `git status` 에 기존 run 455개의 `artifacts.json` 과 `ARTIFACTS.tsv` 455행 변경 (+10행 P6).

### 상황 분석
- P6 는 P6 코드가 있는 worktree `C:\cc-dev` 에서 돌렸다 (라이브 트리 `C:\critical-connectivity` 는 ae7cb43). worktree 에는 git 이 추적하는 파일만 있다. 체크포인트 · 지표 Parquet · `experiments/logs` 는 추적하지 않으므로 없다.
- `run_queue.py` 의 산출물 모으기는 대기열의 run 만이 아니라 `experiments/runs` 의 **모든** run 을 다시 훑어 `artifacts.json` 과 `ARTIFACTS.tsv` 를 고쳐 쓴다. worktree 에서는 기존 run 의 체크포인트가 없으니 '빠짐' 으로 적혔다 (예: P0 R1 `checkpoint_mb` 1.3 → 0.0, `missing checkpoints`). 파일 해시 · 줄바꿈도 바뀌었다.

### 영향
무효가 된 run 없음. 커밋 전이라 기존 기록은 바뀌지 않았다. 그대로 record 커밋을 했다면 기존 run 455개의 산출물 기록이 틀린 값으로 덮였을 것이다.

### 개선 · 조치
- `ARTIFACTS.tsv` 에서 P6 10행만 따로 두고, `git restore experiments/ARTIFACTS.tsv experiments/runs` 뒤 그 10행을 끝에 더했다 (변경: ARTIFACTS +10, LEDGER +20).
- 띄우는 스크립트에 `New-Item -ItemType Directory -Force ...\experiments\logs` 를 넣었다.

### 재발 방지
- worktree 에서 대기열을 돌린 뒤 record 커밋 전에 `git diff --stat` 으로 기존 run 이 바뀌지 않았는지 본다. P6 2단계 · P7 도 같은 worktree 라 같은 일이 생긴다.
- `run_queue.py --no-collect` 는 새 run 의 산출물 행도 만들지 않아 쓰지 않는다. 모으기를 대기열의 run 으로 좁히는 것은 코드 변경이라 사람 결정으로 남긴다 (`run_queue.py` 는 동결 대상 아님). 그때까지는 위 되돌리기 절차를 쓴다.

## T-018 P4 · P5 run 이 모두 `git_dirty 1` 로 기록됨 — 앞 대기열의 산출물 모으기가 `experiments/ARTIFACTS.tsv` 를 고침
- 날짜 · 단계 · 영역: 2026-12-04 · P5 기록 · train · infra
- 상태: 해결 — 2026-12-04 `RECORD_OUTPUTS` 에 `ARTIFACTS.tsv` 를 더했다 (D-003). 코드는 바뀌지 않았음을 확인했다

### 발생 로그
원장 `ok` 행의 `git_dirty`: P0 16/16 · P1 0/84 · P2 0/60 · P3 0/60 · **P4 160/160** · P3b 0/15 · **P5 60/60** 이 1. P4 · P5 의 `git_commit` 은 각각 49df915 · ae7cb43 하나다.

### 상황 분석
- `trainer._git` 은 `git status --porcelain --untracked-files=no` 에서 `RECORD_OUTPUTS` (`experiments/LEDGER.tsv` · `experiments/runs`) 만 뺀다 (T-011). `experiments/ARTIFACTS.tsv` 는 빠져 있다.
- 대기열이 끝나면 `run_queue.py` 가 산출물 모으기(`collect_outputs`)로 `ARTIFACTS.tsv` 에 행을 더한다. P3 → P4, P3b → P5 처럼 **record 커밋 전에 다음 대기열이 이어 뜨면** 그 대기열의 모든 run 이 `ARTIFACTS.tsv` 변경 때문에 dirty 가 된다. P2 → P3, P3 앞의 record 는 다음 대기열 전에 커밋돼 0 이었다 (추정, 시점 기준).
- 12-04 본체 라이브 트리에서 `experiments/` 밖의 추적 파일 변경은 없다. P5 Cross-Model rank 16 의 s = 0 ~ 3 은 같은 설정인 P4 run 과 $T_{grok}$ · 스텝 수가 같다 (Cross-Model 은 결정적, T-015) — 학습 코드가 같았다는 근거다.

### 영향
무효가 된 run 없음. `git_dirty` 는 P4 · P5 에서 정보가 없다 (위 근거로 코드 변경 없음).

### 개선 · 조치
- 선택지: `RECORD_OUTPUTS` 에 `experiments/ARTIFACTS.tsv` 를 더한다. `trainer.py` 가 `prereg-v1` 동결 파일이라 `Deviation:` 이 필요하고, 판정 코드가 아니어서 결과에는 영향이 없다. P6 를 띄우기 전에 정한다.
- 그 전까지는 대기열을 이어 띄울 때 앞 대기열의 `ARTIFACTS.tsv` 변경을 record 커밋으로 먼저 넣거나, 기록에 이 항목을 적는다.
- **2026-12-04 조치:** 사람 결정('수정할 것 수정')으로 `RECORD_OUTPUTS` 에 `experiments/ARTIFACTS.tsv` 를 더했다 (`Deviation: D-003`). 회귀 테스트가 `ARTIFACTS.tsv` 변경을 dirty 로 치지 않는지 본다.

### 재발 방지
record 커밋 본문에 `git_dirty` 분포를 적는다. 대기열 연쇄 스크립트에 위 확인을 넣는다.

---

## T-017 Gate 1 측정 전 정리(`prep-measure -Apply`)가 SSH 계정과 데스크톱 계정이 달라 `Stop-Process` 확인 대기로 25분 멈춤
- 날짜 · 단계 · 영역: 2026-12-02 · G1 · infra · env
- 상태: 해결 — 정리 단계만 끊고 측정했다. 조건은 `docs/throughput-20261202.md` 에 적었다
### 발생 로그
- 11:08:59 분리 실행한 측정 작업이 `env\prep-measure.ps1 -Apply` 를 불렀다. `before` 기록과 전원 구성표 적용까지 되고, 11:33 까지 `after` 기록이 나오지 않았다. 프로세스(`powershell … -Apply`)는 살아 있었다.
- 종료 목록 4개(`RadeonSoftware` · `AMDRSSrcExt` · `KakaoTalk` · `PhoneExperienceHost`)는 모두 데스크톱 계정(AzureAD, session 1) 소유였다. SSH · WMI 로 띄운 작업은 로컬 계정 `jinsan` (session 0) 으로 돈다.
### 상황 분석
- 다른 사용자의 프로세스에 `Stop-Process` 를 하면 PowerShell 이 확인을 묻는다. 창 없는 분리 실행이라 답할 수 없어 멈춘 것으로 본다 (확인 프롬프트 자체는 보지 못함, 추정).
- STATE 결정(11-30)에 '종료 목록 비어 있음' 이라고 적혀 있었지만, 파일에는 11-25 에 사람이 정한 4개가 있었다. 이 차이를 측정 전에 보지 못했다.
### 개선 · 조치
- 11:34 멈춘 `-Apply` 프로세스만 끝냈다. 다른 계정의 앱은 끄지 않았다. 측정 작업은 이어서 돌았다 (11:34 ~ 11:56).
- 전원 구성표는 적용 전부터 '고성능' 이었다. 앱 4개는 GPU 를 거의 쓰지 않고, 수치는 예비 측정과 1% 안에서 같다.
### 재발 방지
- `prep-measure.ps1` 의 `Stop-Process` 를 원격에서 쓰려면 같은 계정에서 돌리거나 `-Force` 를 써야 한다. 다른 계정의 앱을 강제로 끄는 것은 사람 결정이므로 고치지 않고 남긴다. 원격 측정에서는 종료 단계를 사람이 직접 하거나 건너뛴다.
- 분리 실행한 작업은 시작 직후 1 ~ 2분 안에 진행 기록이 다음 단계로 넘어갔는지 확인한다 (C-018).

## T-016 EXP-11 용 `conda create --clone critconn` 이 defaults 채널 이용약관 검사에서 멈춤 (T-002 재발)
- 날짜 · 단계 · 영역: 2026-11-30 · EXP-11 MVP 준비 · env
- 상태: 해결 — conda 대신 venv (`env/exp11/README.md`)
### 발생 로그
- `conda create -y -p C:\exp11\env --clone critconn --offline` → `CondaToSNonInteractiveError: Terms of Service have not been accepted` (repo.anaconda.com 의 main · r · msys2).
- `--override-channels -c conda-forge` 와 conda-forge 만 적은 `CONDARC` 를 더해도 같은 오류가 났다.
### 상황 분석
- critconn 을 만들 때(T-002)는 `create -n … --override-channels -c conda-forge <패키지>` 로 피했다. `--clone` 경로는 이 옵션과 상관없이 시스템 설정의 defaults 채널 약관을 검사하는 것으로 보인다 (conda 코드는 확인하지 않음).
- 약관 수락은 사람의 결정이라 에이전트가 하지 않는다.
### 해결
- critconn 의 Python 으로 `python -m venv --system-site-packages C:\exp11\venv` 를 만들고, 새 패키지 4개만 PyPI 에서 venv 에 설치했다. critconn 의 `pip freeze` 를 제약(`-c`)으로 걸어 기존 패키지 버전이 바뀌지 않게 했다. critconn 은 바뀌지 않는다 (P4 의 `env_sha256` 보존).

## T-015 B-5 Parallel-Mixing 은 같은 Seed · 같은 학습 설정이어도 첫 100 스텝부터 곡선이 달라짐
- 날짜 · 단계 · 영역: 2026-11-30 · P1 ~ P3 통합 분석 · conn · train
- 상태: 보류 — 12-02 확인: 같은 커밋 · 같은 설정에서도 실행마다 달라진다 (실행 간 비결정성). 12-08 원인 연산 확인: `ParallelMixing._mix` 의 `index_add` (CUDA atomic 덧셈). 코드는 고치지 않는다 (아래 영향). 판정 run 을 무효로 하지 않는다
### 발생 로그
- `reports/p123/analyze.py` 2절: P1 선택 시도와 뒤 단계의 같은 조건(ρ 100% · init · mask Seed 0)을 비교했다.
  - `p1_exp01_cross_r1-h05_i0m0o0` (8c167b1) 대 `p2_exp02_cross_r1_i0m0o0` (08e2409): 지표 253행이 모두 같고 $T_{grok}$ 5,200 도 같다.
  - `p1_exp01_crosshash_r1-h12_i0m0o0` 대 `p3_exp04_crosshash_r1_i0m0o0`: $T_{grok}$ 49,100 로 같다.
  - `p1_exp01_pmix_r1-h11_i0m0o0` 대 `p2_exp02_pmix_r1_i0m0o0`: **첫 평가(100 스텝)부터 Train · Val 정확도가 다르다.** $T_{grok}$ 은 3,300 대 6,200 이다.
- 두 run 의 `config.json` 차이는 `train.early_stop.max_window` · `confirm_extension` 과 `train.snapshots.*` 뿐이다. P1 → P2 사이 `src/` 변경(354eb2d · 1dbc386)은 조기 종료 · 스냅샷 · 분석 코드다. 학습 경로를 바꾸는 변경이 아니다. 같은 변경을 거친 Cross-Model 은 비트 단위로 같다.
### 상황 분석
- B-5 만 다르므로, B-5 의 섞기 연산에 비결정적인 GPU 연산(예: atomic 덧셈을 쓰는 scatter · index_add 류)이 있을 가능성이 가장 크다. 확인하지 않았다. `torch.use_deterministic_algorithms` 는 저장소 어디에서도 켜지 않는다.
- 확인 방법 (P4 를 방해하지 않을 때): 같은 B-5 설정으로 200 스텝을 저장소 밖(`--out` 임시 폴더)에서 2회 돌려 비교한다. 같으면 커밋 사이의 다른 차이를 찾는다. 다르면 `use_deterministic_algorithms(True)` 로 어느 연산인지 찾는다.
- **확인 (2026-12-02, 커밋 6389c9b, Gate 1 측정 뒤):** ρ 100% · init · mask Seed 0 · lr 3e-4 · wd 1.0 으로 200 스텝을 저장소 밖(본체 `C:\t015\`)에서 2회씩 돌렸다.
  - B-5 (init 0.0589): 0 스텝 평가는 같고, 100 스텝부터 다르다 (train loss 3.7588 대 3.7692, Val 0.00106 대 0). 최종 가중치 1,558 텐서가 모두 다르다.
  - Cross-Model (init 0.02): 지표 3행과 최종 가중치 1,574 텐서가 모두 같다.
  - 그래서 P1 → P2 의 차이는 커밋 차이가 아니라 B-5 실행 자체의 비결정성이다.
- **원인 연산 확인 (2026-12-08, 8e7a1f5, `scripts/diag_determinism.py`):** 같은 B-5 설정(위와 같음, 200 스텝)을 조건마다 2회씩 돌려 최종 가중치 1,558 텐서를 비교했다 (본체 `C:\t015\diag\`).

  | 조건 | 다른 텐서 |
  | --- | ---: |
  | 그대로 | 1,558 |
  | `CUBLAS_WORKSPACE_CONFIG=:4096:8` 만 | 1,558 |
  | `torch.use_deterministic_algorithms(True)` + 위 설정 | **0** (오류 없음) |
  | `_mix` 의 모으기 `x[src]` 만 one-hot 행렬곱으로 | 1,558 |
  | `_mix` 의 더하기 `zeros_like(x).index_add(0, dst, msg)` 만 one-hot 행렬곱으로 | **0** |
  | 둘 다 | 0 |

  - 원인은 `src/models/parallel_mixing.py` `_mix` 의 순전파 `index_add` 다. CUDA 에서 도착 체인별 메시지를 atomic 덧셈으로 더해, 더하는 순서가 실행마다 달라지고 bf16 반올림 차이가 생긴다. 역전파 쪽 `x[src]` 는 원인이 아니다.
  - 결정론 모드에서 오류가 나지 않은 것은 `index_add` 에 결정적 구현이 있어서 모드가 그쪽으로 바꿔 돌기 때문이다. 그래서 '오류가 나는 연산' 으로는 찾을 수 없었고, 연산을 하나씩 바꿔 찾았다.
  - Cross-Model 은 이 연산을 쓰지 않아 결정적이다.
### 영향
- 무효 run 없음. B-5 의 Seed 간 변동에 실행 간 변동이 더해진다 (편향이 아니라 잡음). 'Seed 를 고정하면 다시 돌려도 같다' 는 재현 주장은 B-5 에는 성립하지 않는다. P4 보고서의 한계에 적는다.
- 결정론을 켜면 결과가 바뀌므로, 사전등록 뒤에는 고치더라도 deviation 으로 다룬다 (P2 · P4 의 B-5 는 지금 코드로 끝까지 간다).
- prereg-v2 의 P5 (B-5 30회) 도 지금 코드로 돌리고, 실행 간 잡음은 Seed 반복으로 흡수한다 (prereg-v2 6절).
- 고치는 방법은 있다: `index_add` 를 one-hot 행렬곱(도착 × 간선) 으로 바꾸면 결정적이다. 다만 덧셈 순서가 바뀌어 같은 Seed 의 곡선이 지금 run 들과 달라진다 (위 진단에서 eval 정확도도 달랐다). 확증 분석이 모두 끝난 지금 고치면 기록된 B-5 run 을 같은 코드로 다시 만들 수 없게 되므로, 코드는 그대로 둔다. 바꾸려면 사람이 정하고 `Deviation:` 으로 남긴다.
### 개선 · 조치
- ~~어느 연산인지 찾기~~ (12-08 완료, 위 표). 진단 스크립트 `scripts/diag_determinism.py` (`--deterministic` · `--patch`) 를 남긴다. 학습 코드는 바꾸지 않았다.
### 재발 방지
- 새 아키텍처는 같은 설정 200 스텝 2회 비교(`scripts/diag_determinism.py`) 를 테스트와 함께 돌려 결정성을 PR 에 적는다. 결정적이지 않으면 그 연산을 문서에 남긴다.

## T-014 B-5 Parallel-Mixing 이 wd 0.1 에서 몸통 기울기를 잃고 출력이 정답 분포 평균에 고정됨
- 날짜 · 단계 · 영역: 2026-11-28 · P1 · conn · train
- 상태: 보류 — 고른 설정(h11, wd 1.0)에는 없음 (사람 결정, 11-28 Gate 2.5 안건 5). 12-08 진단: 갇힘은 확률적이고(7회 중 6회), wd 0.1 은 몸통 가중치를 거의 줄이지 못한다. 인과는 추정
### 발생 로그
- P1 B-5 의 wd 0.1 6회 중 4회가 Train · Val 모두 우연 수준으로 끝났고 회복하지 않았다.
  끝 상태는 4회가 같다: Train 0.0128 · Val 0.0074 · train loss 4.5665 (ln 97 = 4.5747 보다 조금 낮음 = 정답 빈도만 맞힘). NaN 없음.
- `p1_exp01_pmix_r1-h03_i0m0o0` (lr 1e-3 · init 0.02) · `h09` (lr 1e-3 · init 1/√d): 첫 평가(100 스텝)부터 이 상태.
- `h02` (lr 3e-4 · 0.02): Val 최고 0.919 (17,200) 직후 17,300 에 무너짐. `h08` (3e-4 · 1/√d): 26,100 에 무너짐.
### 상황 분석
- 재현: h03 설정으로 2,000 스텝을 저장소 밖(`--out` 임시 폴더, 원장 기록 없음)에서 다시 돌렸다. bf16 · fp32 모두 같은 끝값(Val 0.0106)으로 실패 → **정밀도 문제가 아니고 결정적으로 재현된다.**
- 1,000 → 2,000 스텝 사이 가중치: 체인 · 임베딩 · Adapter 는 거의 weight decay 만큼만 줄었다 (노름 비 0.905, 순수 감쇠 0.9999¹⁰⁰⁰ = 0.9048, 감쇠 외 변화 노름의 0.1~3%). 출력층(`head.unembed` · `head.ln.bias`)만 크게 바뀌었다 (감쇠 외 변화 45% · 168%).
  AdamW 는 기울기 크기와 상관없이 스텝당 약 lr 만큼 움직이므로, 몸통이 거의 안 움직였다는 것은 **몸통으로 가는 기울기가 사실상 0** 이라는 뜻이다. 출력층만 입력과 무관한 정답 분포를 배운다.
- 같은 lr 1e-3 이라도 wd 1.0 (h06 · h12) 은 정상이었다. 첫 100 스텝에서 weight decay 차이는 작아(감쇠 1% 대 10%) 왜 갈리는지 설명되지 않는다. 원인 미확인.
- **기울기 진단 (2026-12-08, 8e7a1f5, `scripts/diag_grad_groups.py`, 본체 `C:\t014\`):** h03 (lr 1e-3 · init 0.02 · wd 0.1) 과 h06 (같고 wd 1.0) 을 CUDA Graph 없이 돌리며 영역별 기울기 노름(자르기 전)과 가중치 노름을 쟀다.
  - **첫 10 스텝에 몸통 기울기가 사라지는 것은 두 설정이 같다.** 체인 기울기 3.16 → 0.04, 임베딩 1.19 → 0.006 이고 출력층만 약 1 로 남는다. 두 곡선은 300 스텝까지 거의 겹친다. `grad_clip` 을 꺼도(h03) 첫 300 스텝은 거의 같다 → 자르기는 주된 원인이 아니다.
  - **갈리는 것은 그 뒤 회복이다.** h06 은 체인 가중치 노름이 250 → 193 (300 스텝) → 144 (700 스텝) 로 줄면서 체인 기울기가 0.06 (500) → 0.11 (700) → 0.54 (1,000) 로 돌아오고, 1,300 스텝에 배치 정확도 0.90 이다. h03 은 체인 노름이 3,000 스텝까지 250 → 244 에 머문다.
  - **h03 의 갇힘은 확률적이다.** 같은 설정 7회 중 6회가 3,000 스텝까지 갇혔다 (기울기 진단 3회 중 2회, `train.py` 경로 CUDA Graph 켜고 · 끄고 각 2회, 모두 Val 0.0074). 기울기 진단 1회는 1,600 스텝 무렵 빠져나와 3,000 스텝에 배치 정확도 0.62 였다. 11-28 의 '결정적으로 재현된다' 는 '대부분 갇힌다' 로 고친다. 갇힌 끝 상태가 같은 것은 같은 고정점(정답 빈도)에 닿기 때문이고, 실행 사이 차이는 T-015 의 비결정성이 만든다.
  - 해석 (추정): 초기 몇 스텝의 큰 갱신이 몸통을 기울기가 거의 흐르지 않는 영역으로 보내고, weight decay 가 가중치를 줄여야 빠져나온다. wd 0.1 은 그 속도가 10배 느려 대부분 100K 안에 못 나온다. weight decay 만 바꾼 통제나 가중치를 직접 줄이는 개입으로 확인하지 않았다.
### 영향
- 무효 run 없음. 기록대로 '학습 실패 · 붕괴' 로 남긴다 (모든 run 보고).
- 고른 설정 B-5 h11 (wd 1.0) 은 정상. P2 에서 Seed · 밀도가 바뀌면 다시 나올 수 있다.
### 개선 · 조치
- 짧은 진단까지만 했다 (사람 결정). ~~첫 100 스텝의 층별 기울기 노름, `grad_clip` 1.0 의 영향~~ (12-08, 위). 남은 것: 첫 10 스텝에 몸통 기울기가 사라지는 지점(LayerNorm · 섞기 출력 분산), weight decay 만 바꾼 통제.
### 재발 방지
- P2 대기열이 끝날 때 '출력 고정' (train loss ≈ ln p, Train 정확도 우연 수준) run 을 따로 센다.

## T-013 노트북 SSH 가 끊기자 P1 대기열의 노트북 작업이 exit 4 로 끝남
- 날짜 · 단계 · 영역: 2026-11-27 · P1 · infra
- 상태: 해결 (11-28) — `scripts/launch_detached.ps1` 이 WMI 로 띄우고 출력은 `experiments/logs/` 파일. DryRun 으로 SSH 종료 뒤 동작 확인
### 발생 로그
- P1 2단계 대기열(`configs/queue/p1_rest.yaml`)을 노트북의 백그라운드 SSH 명령 안에서 직접 띄웠다
  (`ssh 본체 → cmd → powershell → python scripts/run_queue.py ... | Select-String`), 11:13 시작.
- 저녁(22시 전)에 노트북 쪽 작업이 `exit code 4` 로 끝남. 화면 출력은 버퍼 때문에 비어 있었다.
- 22:06 본체 확인: `python.exe`(PID 24492, 11:13 시작)가 그대로 돌고, 원장에 이후 run 이 계속 `ok` 로 쌓임
  (`p1_exp01_crosshash_r1-h03` 21:44 → `h04` 22:24 → `h05` 23:04).
### 상황 분석
- 원인: 노트북이 잠들거나 꺼지면서 SSH 연결이 끊김. 사람은 노트북을 껐다 켜고 본체만 계속 켜 둔다.
- 본체 프로세스 체인 `cmd(13340) → powershell(17292) → python(24492)` 은 부모 sshd 가 사라진 뒤 고아로 남아
  계속 돌았다. Windows OpenSSH 가 세션 종료 때 자식 프로세스를 죽이지 않은 덕분이다.
- 위험(추정): 표준 출력이 끊긴 SSH 채널을 가리킨다. 출력 쓰기가 실패하는 경우 대기열이 run 사이에서 죽을 수 있다.
  끊긴 뒤 run 이 2개 이상 끝나며 출력이 있었는데도 살아 있어 당장은 문제없다.
### 영향
- 잃은 run · 결과 없음. 노트북 작업의 화면 출력(대기열 로그)은 처음부터 비어 있어 보존할 것이 없다.
  run 별 기록(원장 · summary · metrics)은 본체에 그대로 있다.
- 끝남 알림을 노트북 SSH 에 기대던 방식은 노트북이 꺼지면 동작하지 않는다.
### 개선 · 조치
- 지금 도는 대기열은 그대로 둔다. 다시 띄우면 도는 run 의 마지막 체크포인트 이후를 잃고, 끊긴 뒤에도 정상 동작이 확인됐다.
  대기열은 끝난 run 을 건너뛰고 중단된 run 을 `resume.pt` 로 재개하므로, 죽더라도 다시 띄우면 이어 간다.
- 다음 대기열부터: 본체에서 SSH 세션과 분리해 띄운다(출력은 `experiments/logs/` 파일). SSH 는 띄우고 바로 끊고, 진행 확인은 짧은 SSH 명령으로 원장 · 로그를 읽는다.
- 11-28 확인 (T-014 진단 run 을 띄우며):
  - `Start-Process -WindowStyle Hidden` 으로 띄운 프로세스는 SSH 명령이 정상 종료되자 바로 사라졌다. 분리되지 않는다.
  - `schtasks /sc once` + `/run` 은 실행되지 않았다 (Last Result 267011, '대화형만' 로그온 모드. 본체에 대화형 로그온이 없어서로 추정).
  - `Invoke-CimMethod Win32_Process -MethodName Create` (WMI) 로 띄운 프로세스는 SSH 종료 뒤에도 끝까지 돌았다 → 이 방법을 쓴다.
  - 11-27 의 고아 프로세스가 살아남은 것은 연결이 비정상으로 끊긴 경우였다. 정상 종료 때와 다르게 동작한 것으로 추정한다.
### 재발 방지
- 긴 작업을 SSH 명령 안에서 직접 실행하지 않는다. 대기열은 `scripts/launch_detached.ps1 <대기열>` 로 띄운다.

## T-012 본체 critconn 에서 numpy 행렬곱이 0xC06D007F 로 프로세스째 죽음 (MKL · OpenMP)
- 날짜 · 단계 · 영역: 11-27 · G2 · env
- 상태: 해결 — 본체 사용자 환경 변수 `MKL_THREADING_LAYER=SEQUENTIAL` (사람 승인, 11-27). 코드 진입점의 `setdefault` 는 다른 PC · 새 환경용으로 남긴다
### 발생 로그
학습 곡선 그림(`scripts/plot_runs.py`)이 출력 없이 종료 코드 -1066598273(`0xC06D007F`, 지연 로드 심볼 없음)으로 끝났다.
`python -X faulthandler` 로 보면 matplotlib `transforms.get_affine` 안에서 죽는다. 더 줄이면 `np.eye(3) @ np.eye(3)` · `np.linalg.inv` 도 같은 코드로 죽는다.
### 상황 분석
`MKL_THREADING_LAYER` 를 바꿔 확인했다 (64×64 행렬곱):

| 값 | 결과 |
| --- | --- |
| (없음) · INTEL · GNU | 0xC06D007F |
| SEQUENTIAL · TBB | 정상 |

conda-forge `mkl 2026.2.1` 의 INTEL 계층이 쓰는 `libiomp5md.dll` 이 `llvm-openmp 23.1.6` 의 호환 DLL 이고, 여기에 MKL 이 찾는 심볼이 없는 것으로 **추정**한다 (어느 심볼인지는 확인하지 않음).
값은 numpy 를 처음 불러오기 전에 정해야 한다. 불러온 뒤에 바꾸거나 torch 를 먼저 불러오면 그대로 죽는다.
### 영향
- 기록된 run 은 영향 없다. 학습 · 데이터 · 마스크 코드는 numpy 행렬곱을 쓰지 않고(pytest 138 통과), 학습 연산은 PyTorch 가 한다.
- 앞으로 분석 코드(CKA · 행렬 연산 · 그림)는 모두 이 문제에 걸린다. 노트북 · CI(pip numpy, OpenBLAS)는 확인 범위 밖이다.
### 개선 · 조치
- `tests/conftest.py`, `scripts/plot_runs.py`, `src/analysis/curves.py` 맨 앞에서 `os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")`.
- 선택지 ① 본체 사용자 환경 변수 고정 ② BLAS 를 OpenBLAS 로 바꿔 환경 재생성 ③ `intel-openmp` 설치 중 ①을 골랐다 (사람 결정 11-27, 패키지는 그대로라 재현성 영향 없음). 새 SSH 세션에서 torch 를 먼저 불러와도 256×256 행렬곱 · `linalg.inv` 정상.
### 재발 방지
- `verify.ps1` 첫 단계에서 numpy 행렬곱을 사용자 환경 그대로 확인한다 (pytest 는 conftest 가 가린다). 이번에는 그림을 그리기 전까지 아무도 몰랐다.

## T-011 대기열의 원장 쓰기 때문에 이후 run 이 모두 `git_dirty 1` 로 기록됨
- 날짜 · 단계 · 영역: 11-27 · G2 · train · infra
- 상태: 해결 — `_git()` 이 `experiments/LEDGER.tsv` · `experiments/runs/` 를 빼고 검사한다
### 발생 로그
Gate 2 대기열(`configs/queue/p0_gate2.yaml`, 16 run, 커밋 d6b4f19, 브랜치 `exp/p0-gate2`)의 원장 32행 중 첫 run 의 start 행만 `git_dirty 0`, 나머지 31행은 `1`.
대기열이 끝난 뒤 `git diff --stat` 은 `experiments/LEDGER.tsv | 32 +` 한 줄뿐이었다 (추적 파일 중 코드 변경 없음).
### 상황 분석
`_git()` 이 `git status --porcelain --untracked-files=no` 로 저장소 전체를 봤다. `run_job` 이 첫 run 을 시작하며 원장(추적 파일)에 start 행을 쓰므로, 그 뒤의 모든 행이 dirty 로 찍혔다.
`experiments/runs/` 는 추적하지 않는 새 파일이라 `--untracked-files=no` 에 걸리지 않았다. 원인은 위 diff 로 확인했다.
### 영향
- 무효가 된 run 은 없다. 16 run 모두 코드는 d6b4f19 그대로였다 (위 diff).
- 원장은 추가만 하므로 행을 고치지 않는다. 이 16 run 의 `git_dirty 1` 은 이 항목으로 해석한다.
### 개선 · 조치
- 기록 출력 경로(`RECORD_OUTPUTS`)를 git 검사에서 뺐다. 코드 변경은 그대로 dirty 로 잡는다. 회귀 테스트 `test_git_dirty_ignores_record_outputs`.
### 재발 방지
- record 커밋 전에 첫 행만이 아니라 대기열 전체 행의 기록 필드(`git_commit` · `git_dirty` · `config_sha256`)를 훑는다.

## T-010 R1 이 [8] 설정으로 100K 스텝 안에 Grokking 하지 않음 — 초기화 스케일
- 날짜 · 단계 · 영역: 11-27 · G1 · train · model
- 상태: 해결 — `configs/model/r1.yaml` 의 `init_std` 를 0.02 → 0.0884(1/√128)
### 발생 로그
학습 루프 첫 실행(본체, `smoke_r1_i0`, [8] 설정: full-batch · AdamW lr 1e-3 · wd 1.0 · betas (0.9, 0.98) · p=113 · Train 30%):
`steps_done 100000 · t_mem 29300 · t_grok null · censored 1 · eval_acc 0.951`. 4만 스텝 무렵 Train 정확도가 0.81 로 다시 떨어졌다.
### 상황 분석
[8] 은 암기가 빨리 끝나고 수천~1만 스텝에 Grokking 한다. 우리 실행은 Train · Test 정확도가 같이 천천히 올랐다. 원인 후보 두 개(정밀도, 초기화 스케일)를 2×2 로 나눴다 (각 30K 스텝):

| 정밀도 | init_std | T_mem | T_grok | 결과 |
| --- | --- | ---: | ---: | --- |
| bf16 | 0.02 | 14,000 | — | 중도절단 (Test 0.79) |
| bf16 | 0.0884 | 200 | 3,300 | 조기 종료 23,300 |
| fp32 | 0.02 | — | — | 중도절단 (Test 0.48) |
| fp32 | 0.0884 | 200 | 3,200 | 조기 종료 23,200 |

초기화 스케일이 결정적이고 정밀도는 거의 상관없다. Omnigrok [16] 의 "초기 가중치 노름이 Grokking 을 좌우한다" 와 맞는다. 0.0884(1/√d) 는 [8] 공개 코드에서 직접 확인한 값이 아니라, [8] 의 결과(빠른 암기 → 수천 스텝 Grokking)를 재현하는 값으로 고른 것이다.
### 영향
- 기록된 run 은 없다 (진단 실행은 저장소 밖 임시 폴더, 원장에 쓰지 않음).
- 8M · 64M 계열의 기본 초기화 0.02 도 같은 문제를 낼 수 있다 → STATE 열린 질문 12 (파일럿에서 정함).
### 개선 · 조치
- R1 설정을 1/√d 로 바꿨다. 초기화 결정(STATE 2026-11-26)에 R1 예외를 기록했다.
- 같은 진단에서 조기 종료가 설계대로 동작함을 확인했다 ($T_{grok}$ + 20,000 에서 종료).
### 재발 방지
- 재현 앵커는 결과 모양(암기 시점 · Grokking 시점)까지 선행연구와 맞는지 먼저 본다. 초기화 스케일은 학습률 · weight decay 와 같은 급의 설정으로 기록한다 (§9 EXP-01).

## T-009 Cross-Model 학습 스텝이 Dense-64M 보다 약 8배 느림 (간이 측정)
- 날짜 · 단계 · 영역: 11-26 · G1 · conn · model
- 상태: 해결 — `upgrade/fast-step` (블록 풀 묶음 계산 · 직접 어텐션 · fused AdamW · CUDA Graph). 측정은 `docs/throughput-20261126.md`
### 발생 로그
PR #4 검증 중 본체(RTX 5070 Ti)에서 잰 간이 측정. B=512, bf16 autocast, AdamW, 워밍업 5 스텝 뒤 20 스텝 평균, 측정 준비(`prep-measure`) 없음:
`dense_64m 33.5 · ensemble_8x8m 65.4 · parallel_mixing 140.2 · cross_model 257.2 ms/step`
### 상황 분석
- Cross-Model 은 표본마다 다른 블록을 고르므로 층마다 블록별로 표본을 모아 계산한다. `torch.unique(...).tolist()` 와 `nonzero` 가 층마다 GPU 동기화를 부르고, 작은 블록 호출이 층당 최대 8번, 교차 Adapter 호출이 층당 최대 56번 생긴다.
- Parallel-Mixing 은 ρ=100% 에서 간선 392개의 Adapter 를 하나씩 순서대로 계산한다.
- 둘 다 계산량보다 커널 호출 · 동기화가 시간을 쓰는 것으로 보인다(프로파일링 전 추정).
### 영향
- 기획서 §15.1 의 Cross-Model 실행 시간 추정이 낙관적일 수 있다. Core 503회 일정과 동시 실행 수가 바뀔 수 있다.
- 정확도 · 결과에는 영향이 없다 (테스트 95개 통과).
### 개선 · 조치
사람이 "병렬로 줄일 방법, 쾌적한 실험환경 먼저" 로 방향을 정했다 (11-26).
- 프로파일링: Cross-Model 은 GPU 71 ms 대 CPU 345 ms (스텝당 행렬곱 약 2,200 번, 커널 실행 병목). Dense 계열은 3 토큰 flash attention 역전파가 GPU 시간의 약 44%.
- 블록 풀 묶음 계산(`src/models/pool.py`): 같은 층 블록 8개의 가중치를 매 순전파 쌓아 `baddbmm` 한 번으로 계산. Cross-Model 은 블록 8개를 모든 표본에 계산한 뒤 고른 출력만 쓰고(연산 8배, 커널 수 · 동기화는 거의 없음), Adapter 는 표본별로 골라 묶음 행렬곱. Parallel-Mixing 은 층별 허용 간선을 쌓아 묶음 행렬곱.
- 어텐션 직접 계산(`causal_attention`), Router 의 `one_hot`(동기화) 제거 → 스텝 전체를 CUDA Graph 로 캡처.
- 결과 (배치 512): Cross-Model 237.7 → 34.4 ms (6.9×), Parallel-Mixing 194.9 → 45.3 ms (4.3×), Dense-64M 33.5 → 17.9 ms.
- 기준 구현(`impl: loop`)을 남기고 출력 · 경로 · 기울기 동치를 테스트(`tests/test_fast_paths.py`).
- 확인한 한계: Windows 에서 프로세스 동시 실행은 합이 늘지 않는다(약 0.92×). Seed 묶음은 작은 모델만 이득.
- 바뀐 점: 묶음 계산에서는 배치에 안 쓰인 블록의 기울기가 None 이 아니라 0 이다 → AdamW 가 weight decay · 모멘트 감쇠를 적용한다 (STATE 결정 기록).
- Gate 1 벤치마크에서 `torch.profiler` 로 원인을 나눈다.
- 후보: 블록 풀 가중치를 쌓아 묶음 행렬곱(`bmm`) · 정렬 후 분배로 동기화 줄이기, Adapter 를 층별로 쌓아 한 번에 계산, `torch.compile`.
- 바꾼 뒤에는 현재 구현과 출력이 같은지 테스트로 묶는다 (`upgrade` 커밋).
### 재발 방지
- 새 아키텍처는 테스트 통과와 함께 1 스텝 시간을 같이 재서 PR 에 적는다.

## T-008 `.gitignore` 의 `data/` 가 `configs/data/` 까지 숨겨 분할 설정이 커밋되지 않음
- 날짜 · 단계 · 영역: 11-26 · G1 · data · infra
- 상태: 해결 — 6c71bf7 (PR #2 로 main 에 머지)
### 발생 로그
PR #1 머지 뒤 본체에서 verify 를 돌리니 `29 passed, 1 skipped`. `pytest -rs` 로 보니
`SKIPPED [1] tests\test_datasets.py:79: got empty parameter set for (path)`.
노트북에서 `git check-ignore -v configs/data/add97.yaml` → `.gitignore:2:data/`.
### 상황 분석
`.gitignore` 의 `data/` 는 슬래시로 시작하지 않아 **모든 깊이의** `data/` 폴더에 걸린다. 생성 데이터를 막으려던 줄이 `configs/data/*.yaml` 까지 막았다.
노트북 작업 트리에는 파일이 있어 노트북 테스트는 통과했다. 커밋된 트리(본체 클론 · CI)에는 없어 `glob` 이 빈 목록을 냈고, pytest 는 빈 parametrize 를 실패가 아니라 skip 으로 처리했다.
같은 방식으로 `runs/` 는 `experiments/runs/` 전체를, `build/` 는 모든 `build/` 폴더를 숨기고 있었다.
### 영향
- PR #1 에 분할 설정 3개(add97 · add97_comm · r1_add113)가 빠졌다. 해시값은 STATE 와 PR 본문에만 있었다.
- "Ubuntu CI 에서 해시가 재현됐다" 는 보고는 틀렸다. 실제로는 그 테스트가 돌지 않았다 (COLLAB-LOG C-007).
- 아직 run 이 없어 무효화할 결과는 없다.
### 개선 · 조치
`data/` `checkpoints/` `runs/` `build/` 를 루트 고정 패턴(`/data/` 등)으로 바꾸고 설정 3개를 커밋했다. 본체에서 34 passed (skip 0).
### 재발 방지
- `test_data_configs_present`: 설정이 3개 미만이면 실패한다. 해시 테스트가 조용히 건너뛰지 않는다.
- `test_gitignore_hides_only_root_artifact_dirs`: 커밋해야 하는 경로가 `git check-ignore` 에 걸리면 실패한다.
- 테스트 결과를 보고할 때 skip 수를 같이 적는다.

## T-007 verify 가 멀쩡한 커밋 메시지를 거부
- 날짜 · 단계 · 영역: 11-26 · G1 · infra
- 상태: 해결 (ca35298)
### 발생 로그
새 브랜치에서 `verify.ps1` 의 '커밋 메시지' 단계가 훅을 통과해 들어온 커밋들을 "제목과 본문 사이에 빈 줄이 있어야 한다" 등으로 거부했다.
### 상황 분석
두 가지가 겹쳤다.
1. verify 가 `git log --format=%B` 출력을 PowerShell 5.1 파이프로 임시 파일에 옮겼다. 이때 한국어가 시스템 코드 페이지로 바뀌어 깨졌고, 깨진 메시지를 검사기가 읽었다.
2. upstream 이 없는 새 브랜치에서는 기준점을 못 찾아 저장소 전체 이력을 검사했다.
### 영향
검증 단계만 틀렸다. 커밋 자체와 CI(리눅스, bash 로 메시지를 넘김)는 정상이었다.
### 개선 · 조치
`check_commit_msg.py --commit <SHA>` 를 더해 검사기가 git 에서 UTF-8 로 직접 읽는다. 기준점은 upstream → `origin/main` → 전체 이력 순으로 고른다.
### 재발 방지
`test_check_commit_by_sha_reads_from_git`. 한국어가 든 텍스트는 PowerShell 파이프로 넘기지 않고, 파일이나 프로그램이 직접 읽게 한다.

## T-006 노트북 PowerShell 5.1 이 BOM 없는 `.ps1` 을 CP949 로 읽어 구문 오류
- 날짜 · 단계 · 영역: 11-25 · E0 · env · infra
- 상태: 해결 (a9a6fdf)
### 발생 로그
```
At C:\critical-connectivity\env\create-critconn.ps1:14 char:27
    + CategoryInfo          : ParserError: (:) [], ParentContainsErrorRecordException
    + FullyQualifiedErrorId : UnexpectedToken
```
### 상황 분석
Windows PowerShell 5.1 은 BOM 없는 스크립트를 시스템 코드 페이지로 읽는다. 노트북은 CP949 라서 UTF-8 한국어 주석 · 문자열의 바이트가 다른 글자로 읽혀 따옴표 짝이 어긋났다.
### 영향
노트북 환경 설치가 시작되지 않았다. 결과에는 영향 없음.
### 개선 · 조치
모든 `.ps1` 을 UTF-8 BOM 으로 저장했다. 같은 커밋에서 설치 스크립트가 노트북 conda 경로(`$HOME\anaconda3`)도 찾게 했다.
### 재발 방지
`test_ps1_have_utf8_bom` 이 BOM 없는 `.ps1` 을 잡는다. `docs/ENVIRONMENT.md` §6 에 규칙을 적었다.

## T-005 `*>>` 로 남긴 설치 로그가 UTF-16 이라 읽으면 깨짐
- 날짜 · 단계 · 영역: 11-25 · E0 · infra
- 상태: 해결
### 발생 로그
- 본체 1차 설치 로그 `env/install-critconn-20261125-try1.log`: 첫 줄은 UTF-8(BOM)인데, 그 뒤 conda 출력은 `c\0o\0n\0d\0a\0...` 처럼 UTF-16LE 로 섞여 있다 (`file` 판정: `data`).
- 노트북 설치 로그를 읽으니 `믯炿睯牥桳汥⁬›瑁䌠尺...` 처럼 한자 비슷한 글자로 나왔다. 풀어 보니 T-006 의 ParserError 원문이었다.
### 상황 분석
PowerShell 5.1 의 `*>>` · `>>` 리디렉션은 기본 인코딩이 UTF-16LE 다. 머리줄만 `Out-File -Encoding utf8` 로 쓰고 본문을 `*>>` 로 붙여 한 파일에 두 인코딩이 섞였다.
### 영향
로그를 바로 읽지 못해 T-002 · T-006 원인 파악이 늦어졌다. 결과에는 영향 없음. try1 로그는 기록으로 그대로 둔다 (`iconv -f utf-16le` 로 본문을 읽을 수 있다).
### 개선 · 조치
로그는 `2>&1 | ForEach-Object { "$_" } | Out-File -Append -Encoding utf8` 로 남긴다 (`docs/ENVIRONMENT.md` §6, b45f47c).
### 재발 방지
원격 실행 규칙에 적어 두었다. 새 원격 스크립트는 이 형태를 복사해 쓴다.

## T-004 verify 가 `python -m ruff` 로 ruff 를 못 찾음
- 날짜 · 단계 · 영역: 11-25 · E0 · infra
- 상태: 해결 (fce0999)
### 발생 로그
`C:\ProgramData\anaconda3\envs\critconn\python.exe: No module named ruff` (conda list 에는 ruff 0.17.6 이 있음)
### 상황 분석
conda-forge 의 ruff 는 Python 모듈이 아니라 `Library\bin\ruff.exe` 실행 파일만 설치한다. pip 로 받은 ruff 와 달라 `python -m ruff` 가 안 된다.
### 영향
verify 의 린트 단계가 실패했다. 결과에는 영향 없음.
### 개선 · 조치
verify 가 `ruff.exe` 를 먼저 찾고, 없으면 `python -m ruff` 를 쓴다 (`$ruffExe` / `$ruffPre` 배열 splatting).
### 재발 방지
verify 첫 줄에 쓰는 python · ruff 경로를 출력한다.

## T-003 PyTorch 가 CPU 빌드(2.15.0+cpu)로 설치됨
- 날짜 · 단계 · 영역: 11-25 · E0 · env
- 상태: 해결 (f22277b)
### 발생 로그
설치 확인 출력: `2.15.0+cpu None False` (버전 · `torch.version.cuda` · `torch.cuda.is_available()`)
### 상황 분석
설치 명령이 `--extra-index-url https://download.pytorch.org/whl/cu128` 였다. pip 는 PyPI 와 추가 인덱스를 함께 보고 **버전이 높은 쪽**을 고른다. cu128 인덱스의 최고 버전은 2.11.0 이고 PyPI 에는 CPU 빌드 2.15.0 이 있어 CPU 빌드가 골라졌다.
### 영향
GPU 를 못 쓰는 환경이 만들어졌다. 측정 전이라 결과에는 영향 없음.
### 개선 · 조치
`--index-url https://download.pytorch.org/whl/cu132` 만 쓰고 `torch==2.15.0+cu132` 로 고정했다. 본체 드라이버 616.92 가 CUDA 13.4 까지 지원하는 것을 확인한 뒤 골랐다.
### 재발 방지
설치 스크립트 마지막에 `assert torch.cuda.is_available()` 를 두어 CPU 빌드면 실패하게 했다.

## T-002 conda 기본 채널 이용약관 단계에서 환경 생성이 멈춤
- 날짜 · 단계 · 영역: 11-25 · E0 · env
- 상태: 해결 (9faa3b3)
### 발생 로그
본체 `conda env create -f env\critconn.yml` (try1 로그, UTF-16 본문):
```
CondaToSNonInteractiveError: Terms of Service have not been accepted for the following channels. Please accept or remove them before proceeding:
    - https://repo.anaconda.com/pkgs/main
    - https://repo.anaconda.com/pkgs/r
    - https://repo.anaconda.com/pkgs/msys2
```
yml 에 `nodefaults` 를 넣은 cd0f8ac 로도 바뀌지 않았다.
### 상황 분석
본체 conda 의 전역 설정이 `defaults` 채널을 포함하고 있었다. `env create` 는 yml 의 `nodefaults` 를 지켜도 전역 채널 목록을 먼저 읽어 약관 검사를 한다(추정, conda 버전에 따라 다름).
### 영향
본체 환경 설치가 멈췄다. 약관은 사용자 대신 동의하지 않았다.
### 개선 · 조치
`env/create-critconn.ps1` 을 만들었다. yml 을 읽어 `conda create --override-channels -c conda-forge` 로 만들고, 환경 안 `.condarc` 도 conda-forge 로 고정한 뒤 pip 패키지를 설치한다.
### 재발 방지
환경 설치는 이 스크립트로만 한다 (`AGENTS.md` §7, `docs/ENVIRONMENT.md` §2).

## T-001 노트북에 Python 이 없음 (WindowsApps 별칭만 있음)
- 날짜 · 단계 · 영역: 11-24 · S0 · env · infra
- 상태: 해결
### 발생 로그
```
Exit code 49
Python was not found; run without arguments to install from the Microsoft Store, or disable this shortcut from Settings > Apps > Advanced app settings > App execution aliases.
```
### 상황 분석
노트북의 `python` 은 Microsoft Store 설치 안내를 띄우는 WindowsApps 별칭뿐이었다. `command -v python` 은 성공하기 때문에, 존재 여부만 보는 훅은 이것을 진짜 인터프리터로 착각한다.
### 영향
조사 단계의 XML 파싱과 훅 실행이 막혔다 (COLLAB-LOG C-001).
### 개선 · 조치
- 훅은 critconn 경로(본체 → 노트북)를 먼저 보고, 그 밖의 python 은 `-c "import sys"` 가 성공할 때만 쓴다. 없으면 sh 로 제목 형식 · 경로 규칙만 검사한다.
- 노트북에도 `create-critconn.ps1` 로 critconn 을 설치했다 (T-006 뒤).
### 재발 방지
CI 가 백스톱이다. 훅이 sh 로 대체 검사를 하면 그렇다고 출력한다 (`(python 없음 — 제목 형식만 검사한다)`).
