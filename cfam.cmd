@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Run install.cmd from the CFAM-Sim folder first.
  exit /b 2
)
"%~dp0.venv\Scripts\python.exe" -I -B -X utf8 "%~dp0scripts\cfam.py" %*
exit /b %errorlevel%
