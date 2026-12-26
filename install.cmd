@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if /i "%~d0"=="%SystemDrive%" (
  echo Please extract CFAM-Sim to a writable local non-system drive.
  exit /b 2
)
set "REQ=requirements.txt"
if /i "%~1"=="native" set "REQ=requirements-native.txt"
if not "%~1"=="" if /i not "%~1"=="native" (
  echo Usage: install.cmd [native]
  exit /b 2
)
if exist ".venv\Scripts\python.exe" goto check
if defined CFAM_PYTHON (
  "%CFAM_PYTHON%" -I -m venv .venv
) else (
  py -3.12 -I -m venv .venv
)
if errorlevel 1 goto failed
:check
".venv\Scripts\python.exe" -I -B -c "import sys,struct,tkinter; assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -I -m pip install --disable-pip-version-check --no-cache-dir -r "%REQ%"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -I -m pip check
if errorlevel 1 goto failed
call cfam.cmd --version
if errorlevel 1 goto failed
echo Installation complete. Use start.cmd or cfam.cmd --help.
exit /b 0
:failed
echo Installation incomplete. Check 64-bit Python 3.12 with Tcl/Tk, Python launcher or CFAM_PYTHON, and pip access.
exit /b 1
