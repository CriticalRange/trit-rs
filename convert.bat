@echo off
rem Make the model file yourself:  convert.bat e2b   or   convert.bat e4b
cd /d "%~dp0"
where python >nul 2>nul || (echo Python is not installed:  winget install Python.Python.3.13 & pause & exit /b 1)
set MODEL=%1
if "%MODEL%"=="" set MODEL=e2b
python -c "import numpy" >nul 2>nul || python -m pip install numpy
python converter\convert.py %MODEL%
pause
