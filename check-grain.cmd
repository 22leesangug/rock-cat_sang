@echo off
rem Readiness check for the grain RL pipeline (about 2-4 minutes, produces no results).
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\check_setup.py --source-root vendor\openMotor %*
exit /b %ERRORLEVEL%
