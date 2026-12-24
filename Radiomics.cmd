@echo off
setlocal
if exist "%~dp0kit.json" (
  python -E -s -X utf8 "%~dp0examples\wizard\bootstrap.py" %*
) else if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" "%~dp0examples\wizard\app.py" %*
) else (
  python "%~dp0examples\wizard\app.py" %*
)
if errorlevel 1 (
  echo See README.zh-CN.md for installation and interpreter requirements.
  pause
  exit /b 1
)
