@echo off
setlocal EnableDelayedExpansion

set "touchstone=%~1"
if "%touchstone%"=="" (
    set /p "touchstone=Enter Touchstone (.s4p) path: "
)
set "touchstone=%touchstone:"=%"

set "board="
set /p "board=Enter board or part name of report (Enter for report+timelog): "
set "board=%board:"=%"

if "%board%"=="" (
    for /f %%T in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "ts=%%T"
    set "board=report_!ts!"
)

set "PYTHONPATH=src"
python -u src\channel_check\run_check.py "%touchstone%" "%board%"
endlocal

pause