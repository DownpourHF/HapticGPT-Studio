[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv-studio/Scripts/python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Run Setup_HapticGPT.bat first.' }
& $python -c 'import platform, struct; print(platform.python_version(), struct.calcsize(''P'') * 8, ''bit Studio Python'')'
foreach ($dir in '.venv-sound2hap', '.venv-hapticgen', '.venv-hapticgen-gpu', '.venv-reward6') {
    $worker = Join-Path $root "$dir/Scripts/python.exe"
    if (Test-Path -LiteralPath $worker -PathType Leaf) {
        Write-Host "$dir PyTorch check"
        & $worker -c 'import torch; print(torch.__version__, ''CUDA available'', torch.cuda.is_available())'
        if ($LASTEXITCODE) { Write-Warning "$dir could not import PyTorch." }
    } else { Write-Host "$dir is absent (optional)." }
}
$smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if ($smi) {
    & $smi.Source --query-gpu=name,driver_version,memory.total,memory.free --format=csv
    if ($LASTEXITCODE) { Write-Warning 'nvidia-smi did not report a working CUDA device.' }
} else { Write-Host 'nvidia-smi unavailable. Quick Demo and the Sound2Hap CPU path can run without it.' }
