[CmdletBinding()]
param(
    [int]$Port = 8765,
    [string]$Workspace = '',
    [string]$Python = '',
    [switch]$NoBrowser,
    [switch]$Build,
    [switch]$Showcase,
    [switch]$Stop
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (!$Python) {
        $Python = if (Test-Path '.venv-studio/Scripts/python.exe') { '.venv-studio/Scripts/python.exe' } else { 'python' }
    }
    $env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
    $env:PYTHONUTF8 = '1'
    if ($Stop) {
        $closeArgs = @('-m', 'hapticgpt_web', '--stop')
        if ($Workspace) { $closeArgs += @('--workspace', $Workspace) }
        & $Python @closeArgs
        if ($LASTEXITCODE) { throw "Studio stop exited with code $LASTEXITCODE." }
        return
    }
    if ($Build -or !(Test-Path 'studio/dist/index.html')) {
        $npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
        if ($npm) {
            & $npm.Source --prefix studio ci --no-audit --no-fund
            if ($LASTEXITCODE) { throw 'Studio dependency installation failed.' }
            & $npm.Source --prefix studio run build
        } elseif (Test-Path 'studio/node_modules/vite/bin/vite.js') {
            Push-Location studio
            try {
                & node node_modules/typescript/bin/tsc --noEmit
                if ($LASTEXITCODE) { throw 'Studio type check failed.' }
                & node node_modules/vite/bin/vite.js build
            } finally { Pop-Location }
        } else {
            throw 'Install Node.js with npm, then rerun start_studio.ps1.'
        }
        if ($LASTEXITCODE) { throw 'Studio frontend build failed.' }
    }
    $launch = @('-m', 'hapticgpt_web', '--port', $Port)
    if ($Workspace) { $launch += @('--workspace', $Workspace) }
    if (!$NoBrowser) { $launch += '--open' }
    if ($Showcase) { $launch += '--showcase' }
    Write-Host "HapticGPT Studio · http://127.0.0.1:$Port · Ctrl+C to stop"
    & $Python @launch
    if ($LASTEXITCODE) { throw "Studio exited with code $LASTEXITCODE. See the startup or worker error above." }
} finally {
    Pop-Location
}
