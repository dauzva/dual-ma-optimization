@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -B run_all_symbols_optimization_dir_split.py
set "DUAL_MA_EXIT=%ERRORLEVEL%"
pause
exit /b %DUAL_MA_EXIT%
