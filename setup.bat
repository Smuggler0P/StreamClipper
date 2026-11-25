@echo off
rem One-time setup: Python virtual env in .venv, packages, models. Nothing is installed system-wide.
cd /d "%~dp0"
echo == StreamClipper setup ==
set "PY="
py -3.12 -c "import sys" >nul 2>nul && set "PY=py -3.12"
if not defined PY python -c "import sys; assert sys.version_info[:2] == (3, 12)" >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3.12 was not found. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^), then run setup.bat again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating .venv ...
  %PY% -m venv .venv || goto :fail
)
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
".venv\Scripts\python.exe" backend\setup_models.py || goto :fail
echo.
echo Setup done. Start StreamClipper with run.bat
pause
exit /b 0
:fail
echo.
echo Setup failed - see the messages above.
pause
exit /b 1
