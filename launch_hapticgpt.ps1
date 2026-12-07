[CmdletBinding()]
param(
    [string]$Workspace = $env:HAPTICGPT_STUDIO_WORKSPACE,
    [int]$Port = 0,
    [switch]$NoBrowser,
    [switch]$Stop,
    [switch]$Desktop
)

$ErrorActionPreference = 'Stop'
$action = if ($Stop) { 'stop' } else { 'start' }
Push-Location -LiteralPath $PSScriptRoot
try {
    if (!$Workspace) { $Workspace = Join-Path $PSScriptRoot 'runs/studio' }
    $Workspace = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Workspace)
    $log = Join-Path $Workspace 'launcher.log'
    $python = Join-Path $PSScriptRoot '.venv-studio/Scripts/python.exe'
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
        throw 'Studio Python is missing. Run Setup_HapticGPT.bat first.'
    }
    $env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
    $env:PYTHONUTF8 = '1'
    $arguments = @('-m', 'hapticgpt_web.launcher', $action, '--workspace', $Workspace)
    if ($Port) { $arguments += @('--port', $Port) }
    if ($NoBrowser) { $arguments += '--no-browser' }
    # Error traces may contain private settings. The Python launcher emits only reviewed status messages.
    $lines = @(& $python @arguments 2>$null)
    if ($LASTEXITCODE) {
        $failure = $lines | Where-Object { $_ -match '^Failed: ' } | Select-Object -Last 1
        if (!$failure) { $failure = 'The Studio interpreter could not run the launcher. Check the Studio environment and port.' }
        throw $failure
    }
    if (!$Desktop) { $lines | Write-Output }
} catch {
    $message = $_.Exception.Message
    if ($log -and $message -notmatch '^Failed: ') {
        try {
            New-Item -ItemType Directory -Path $Workspace -Force | Out-Null
            Add-Content -LiteralPath $log -Value "$(Get-Date -Format o) Launcher $action failed: $message" -Encoding UTF8
        } catch { }
    }
    $message = "$message`r`n`r`nLog: $log"
    if ($Desktop) {
        $shell = New-Object -ComObject WScript.Shell
        $null = $shell.Popup($message, 0, 'HapticGPT', 16)
    } else {
        [Console]::Error.WriteLine($message)
    }
    exit 1
} finally {
    Pop-Location
}
