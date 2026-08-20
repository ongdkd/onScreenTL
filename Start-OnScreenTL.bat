@echo off
cd /d "%~dp0"
set "OSTL_PYTHON="
set "OSTL_PYTHONW="

if exist ".venv\Scripts\pythonw.exe" (
  ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>&1
  if not errorlevel 1 (
    set "OSTL_PYTHON=.venv\Scripts\python.exe"
    set "OSTL_PYTHONW=.venv\Scripts\pythonw.exe"
  )
)

if not defined OSTL_PYTHON if exist ".runtime\python312\pythonw.exe" (
  ".runtime\python312\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>&1
  if not errorlevel 1 (
    set "OSTL_PYTHON=.runtime\python312\python.exe"
    set "OSTL_PYTHONW=.runtime\python312\pythonw.exe"
  )
)

if not defined OSTL_PYTHON (
  echo OnScreenTL is not installed or its Python environment is invalid.
  echo Run Install.bat to repair it.
  pause
  exit /b 1
)

start "" "%OSTL_PYTHONW%" -m onscreentl
