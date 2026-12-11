@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Preparing Python 3.12 environment...
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo Python 3.12 was not found. Install it and run Start.bat again.
    pause
    exit /b 1
  )
  ".venv\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"
  if errorlevel 1 (
    echo Could not install the required libraries.
    pause
    exit /b 1
  )
)
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0translate_app.py"
