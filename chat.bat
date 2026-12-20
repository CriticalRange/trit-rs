@echo off
rem Chat with the model. You can also drag a .trit file onto this file.
chcp 65001 >nul
cd /d "%~dp0"
if not exist "build\release\trit-gpu.exe" (
  echo Run setup.bat first.
  pause
  exit /b 1
)
"build\release\trit-gpu.exe" %*
pause
