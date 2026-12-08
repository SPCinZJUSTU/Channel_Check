@echo off
setlocal enableextensions

rem Always run from the folder containing this .bat file
cd /d "%~dp0"

set "SCRIPT_PATH=src\channel_check\run_check.py"
set "CONFIG_PATH=config.yml"

if not exist "%SCRIPT_PATH%" (
    echo [ERROR] Missing script: %SCRIPT_PATH%
    exit /b 1
)

if not exist "%CONFIG_PATH%" (
    echo [ERROR] Missing config file: %CONFIG_PATH%
    exit /b 1
)

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH.
    exit /b 1
)

rem If a Touchstone file path is passed as the first argument, verify it exists
if not "%~1"=="" (
    if not exist "%~1" (
        echo [ERROR] Touchstone file not found: "%~1"
        exit /b 1
    )
)

rem Ensure src/ is on Python's import path for this command
set "PYTHONPATH=%~dp0src"

if "%~1"=="" (
    echo Running interactive check using %CONFIG_PATH%...
    python "%SCRIPT_PATH%"
) else if "%~2"=="" (
    echo Running check on "%~1" with default report name...
    python "%SCRIPT_PATH%" "%~1"
) else (
    echo Running check on "%~1" for part "%~2"...
    python "%SCRIPT_PATH%" "%~1" "%~2"
)

if errorlevel 1 (
    echo [ERROR] Channel check failed with exit code %errorlevel%.
    exit /b %errorlevel%
)

echo [OK] Channel check completed successfully.
exit /b 0