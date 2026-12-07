[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$desktop = [Environment]::GetFolderPath([Environment+SpecialFolder]::DesktopDirectory)
if (!(Test-Path -LiteralPath $desktop -PathType Container)) { throw 'Windows desktop directory is unavailable.' }
$icon = Join-Path $PSScriptRoot 'assets/HapticGPT.ico'
if (!(Test-Path -LiteralPath $icon -PathType Leaf)) { throw 'Missing assets/HapticGPT.ico.' }
$shell = New-Object -ComObject WScript.Shell
$entries = [ordered]@{ 'HapticGPT' = 'Launch_HapticGPT.vbs'; 'Stop HapticGPT' = 'Stop_HapticGPT.vbs' }
foreach ($name in $entries.Keys) {
    $path = Join-Path $desktop "$name.lnk"
    $script = Join-Path $PSScriptRoot $entries[$name]
    if (!(Test-Path -LiteralPath $script -PathType Leaf)) { throw "Missing $script." }
    $link = $shell.CreateShortcut($path)
    $link.TargetPath = Join-Path $env:SystemRoot 'System32/wscript.exe'
    $link.Arguments = '"' + $script + '"'
    $link.WorkingDirectory = $PSScriptRoot
    $link.IconLocation = "$icon,0"
    $link.WindowStyle = 7
    $link.Description = "$name | HapticGPT Studio"
    $link.Save()
    Write-Output $path
}
