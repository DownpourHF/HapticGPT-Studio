[CmdletBinding()]
param(
    [string]$Workspace = $env:HAPTICGPT_STUDIO_WORKSPACE,
    [switch]$Desktop
)

& "$PSScriptRoot/launch_hapticgpt.ps1" -Stop -Workspace $Workspace -Desktop:$Desktop
