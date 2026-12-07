[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $logs = Join-Path $PSScriptRoot 'runs/setup'
    New-Item -ItemType Directory -Path $logs -Force | Out-Null
    $log = Join-Path $logs ('setup-{0:yyyyMMdd-HHmmss-fff}-{1}.log' -f (Get-Date), $PID)
    function Write-SetupLog([string]$Message) {
        $Message | Tee-Object -FilePath $log -Append | Out-Host
    }
    function Invoke-SetupStep([string]$Name, [string]$Program, [string[]]$Arguments) {
        Write-SetupLog $Name
        # Native stderr must be logged without turning progress messages into terminating errors.
        $ErrorActionPreference = 'Continue'
        & $Program @Arguments 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $log -Append | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "$Name failed with exit code $LASTEXITCODE." }
    }

    $env:PYTHONUTF8 = '1'
    $studioPython = Join-Path $PSScriptRoot '.venv-studio/Scripts/python.exe'
    $check = 'import struct, sys; raise SystemExit(not (sys.version_info[:2] == (3, 13) and struct.calcsize(''P'') == 8))'
    if (!(Test-Path -LiteralPath $studioPython -PathType Leaf)) {
        $prefix = @()
        if (!$Python) {
            $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
            $candidate = Get-Command python.exe -ErrorAction SilentlyContinue
            $ErrorActionPreference = 'Continue'
            if ($launcher) {
                & $launcher.Source -3.13 -c $check 2>$null
                if ($LASTEXITCODE -eq 0) { $Python = $launcher.Source; $prefix = @('-3.13') }
            }
            if (!$Python -and $candidate) {
                & $candidate.Source -c $check 2>$null
                if ($LASTEXITCODE -eq 0) { $Python = $candidate.Source }
            }
            $ErrorActionPreference = 'Stop'
        }
        if (!$Python) { throw 'Install 64-bit Python 3.13 from python.org, then rerun Setup_HapticGPT.bat.' }
        Invoke-SetupStep 'Checking 64-bit Python 3.13' $Python ($prefix + @('-c', $check))
        Invoke-SetupStep 'Creating the isolated Studio environment' $Python ($prefix + @('-m', 'venv', '.venv-studio'))
    }
    Invoke-SetupStep 'Checking the Studio interpreter' $studioPython @('-c', $check)

    $requirements = Join-Path $PSScriptRoot 'envs/studio-web-windows.txt'
    Invoke-SetupStep 'Checking and installing pinned Studio dependencies' $studioPython @(
        '-m', 'pip', '--isolated', '--disable-pip-version-check', 'install', '--no-input',
        '--index-url', 'https://pypi.org/simple', '--only-binary=:all:', '--timeout', '30', '--retries', '3', '-r', $requirements
    )
    Invoke-SetupStep 'Checking installed dependencies' $studioPython @('-m', 'pip', '--disable-pip-version-check', 'check')

    $env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
    $frontendCheck = 'from hapticgpt_web.launcher import check_resources; from hapticgpt_web.lifecycle import DEFAULT_CONFIG; check_resources(DEFAULT_CONFIG)'
    $frontendReady = $false
    if (Test-Path -LiteralPath 'studio/dist/index.html') {
        & $studioPython -c "try:`n $frontendCheck`nexcept RuntimeError:`n raise SystemExit(1)"
        $frontendReady = $LASTEXITCODE -eq 0
    }
    if (!$frontendReady) {
        $npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
        if (!$npm) { throw 'Frontend assets are missing. Use the complete Windows Team Preview ZIP, or install Node.js 22 LTS (22.12+) with npm to build a source checkout.' }
        Invoke-SetupStep 'Installing frontend packages from package-lock.json' $npm.Source @('--prefix', 'studio', 'ci', '--no-audit', '--no-fund')
        Invoke-SetupStep 'Building Studio' $npm.Source @('--prefix', 'studio', 'run', 'build')
    }
    Invoke-SetupStep 'Verifying Studio startup resources' $studioPython @('-c', $frontendCheck)
    Write-SetupLog 'Quick Demo is ready. Double-click Launch_HapticGPT.vbs. For optional models, see INSTALLATION.md.'
    Write-SetupLog "Install log: $log"
} catch {
    $message = "Setup failed. $($_.Exception.Message) Correct the reported cause and rerun Setup_HapticGPT.bat."
    if ($log) { Write-SetupLog $message; Write-Host "Install log: $log" } else { Write-Host $message }
    exit 1
} finally {
    Pop-Location
}
