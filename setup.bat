@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
py -3.12 -m venv .venv
if errorlevel 1 goto failed
:install
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -B verify_installation.py
if errorlevel 1 goto failed
echo Setup complete. Run demo.py to check the workflow or run.bat with your market data.
pause
exit /b 0
:failed
echo Setup failed. Check the error above. Python 3.12 and internet access are required.
pause
exit /b 1
