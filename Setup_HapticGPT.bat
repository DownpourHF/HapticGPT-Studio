@echo off
setlocal
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_hapticgpt.ps1"
set "setup_exit=%errorlevel%"
if /I not "%~1"=="--no-pause" pause
exit /b %setup_exit%
