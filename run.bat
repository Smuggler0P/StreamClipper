@echo off
cd /d "%~dp0"
rem project-local tools (ffmpeg, deno, yt-dlp) live in .venv\Scripts - nothing system-wide
if not exist ".venv\Scripts\python.exe" (
  echo StreamClipper is not set up yet. Run setup.bat first.
  pause
  exit /b 1
)
set "PATH=%~dp0.venv\Scripts;%PATH%"
rem open via "localhost", not 127.0.0.1: YouTube's embedded player can refuse pages on a bare IP address
echo Starting StreamClipper at http://localhost:18400
start "" http://localhost:18400
".venv\Scripts\python.exe" -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 18400
