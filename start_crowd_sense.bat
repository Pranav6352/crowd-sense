@echo off
setlocal
set "ROOT=%~dp0"

set "BACKEND=%ROOT%backend"
if not exist "%BACKEND%\app\main.py" set "BACKEND=%ROOT%crowd-sense\backend"

set "FRONTEND=%ROOT%frontend"
if not exist "%FRONTEND%\package.json" (
  echo [ERROR] Could not find frontend\package.json under "%ROOT%"
  pause
  exit /b 1
)
if not exist "%BACKEND%\app\main.py" (
  echo [ERROR] Could not find backend\app\main.py under "%ROOT%"
  pause
  exit /b 1
)

set "PY=C:\Users\Pranav\AppData\Local\Programs\Python\Python314\python.exe"
if not exist "%PY%" set "PY=%BACKEND%\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo Launching Crowd Sense from: %ROOT%
start "Crowd Sense Backend" /min /D "%BACKEND%" "%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
start "Crowd Sense Frontend" /min /D "%FRONTEND%" cmd /k npm run dev