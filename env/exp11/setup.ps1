$ErrorActionPreference = 'Continue'
$log = 'C:\exp11\setup.log'
function Write-Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File -Append -Encoding utf8 $log }
$base = 'C:\ProgramData\anaconda3\envs\critconn\python.exe'
$py = 'C:\exp11\venv\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'; $env:MKL_THREADING_LAYER = 'SEQUENTIAL'

# critconn 은 읽기만 한다: --system-site-packages venv 에 새 패키지만 넣는다.
# conda clone 은 defaults 채널 이용약관 검사에 걸린다 (T-002) — 약관은 대신 수락하지 않는다.
Write-Log 'venv 만들기 (critconn 패키지를 읽기 전용으로 상속)'
& $base -m venv --system-site-packages C:\exp11\venv 2>&1 | ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 $log
Write-Log "venv 끝: exit $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) { Write-Log '중단: venv 실패'; Write-Log 'DONE'; exit 1 }

# 이미 있는 패키지 버전을 바꾸지 않도록 critconn 의 목록을 제약으로 건다
& $base -m pip freeze 2>$null | Where-Object { $_ -match '==' } | Out-File -Encoding ascii C:\exp11\constraints.txt
Write-Log 'PyPI 에서 transformers · tokenizers · safetensors · huggingface_hub 설치'
& $py -m pip install --disable-pip-version-check -c C:\exp11\constraints.txt transformers tokenizers safetensors huggingface_hub 2>&1 | ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 $log
Write-Log "설치 끝: exit $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) { Write-Log '중단: 설치 실패'; Write-Log 'DONE'; exit 1 }
& $py -m pip freeze --local 2>&1 | ForEach-Object { "$_" } | Out-File -Encoding utf8 C:\exp11\venv-freeze.txt
& $py -c "import torch, transformers, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'numpy', numpy.__version__)" 2>&1 | ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 $log

$env:HF_HUB_DISABLE_TELEMETRY = '1'
Write-Log '다운로드 시작'
& $py C:\exp11\download.py 2>&1 | ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 $log
Write-Log "다운로드 끝: exit $LASTEXITCODE"
Write-Log 'DONE'
