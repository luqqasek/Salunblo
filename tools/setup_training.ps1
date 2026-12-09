param([string]$Python = 'python', [switch]$CpuOnly)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root '.venv-training'
& $Python -c "import sys; assert sys.version_info[:2] == (3,12), 'Use Python 3.12 for this verified native-Windows training environment'"
if ($LASTEXITCODE -ne 0) { throw 'Unsupported Python' }
if (!(Test-Path (Join-Path $Venv 'Scripts/python.exe'))) {
    & $Python -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
}
$Exe = Join-Path $Venv 'Scripts/python.exe'
& $Exe -m pip install --no-cache-dir 'pip>=24' 'setuptools>=77,<81' wheel
if ($LASTEXITCODE -ne 0) { throw 'pip bootstrap failed' }
$Index = if ($CpuOnly) { 'https://download.pytorch.org/whl/cpu' } else { 'https://download.pytorch.org/whl/cu121' }
# cu121/PyTorch 2.5 retains Pascal support for the GTX 1080 Ti as well as Ampere.
& $Exe -m pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url $Index
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
& $Exe -m pip install --no-cache-dir -r (Join-Path $PSScriptRoot 'requirements-training-windows-py312.txt') -e "${Root}[training,dev]"
if ($LASTEXITCODE -ne 0) { throw 'Package installation failed' }
& $Exe -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency verification failed' }
& $Exe -c "import torch; print('Torch',torch.__version__); print([(i,torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())])"
if ($LASTEXITCODE -ne 0) { throw 'Environment verification failed' }
Write-Host "Training interpreter: $Exe"
