@echo off
rem Bring datasets, models and settings from an older OpenMimic folder into this one.
rem Double-click, or drag the old folder onto this file. The old folder is only read.
cd /d "%~dp0"
if not exist "%~dp0python\python.exe" (
  echo This is for the zip version. For a git install use: OpenMimic.bat update
  pause
  exit /b 1
)
"%~dp0python\python.exe" -X utf8 "%~dp0tools_import.py" %*
pause
