@echo off
rem openMotor GUI로 .ric 파일을 연다.  사용법: open-gui.cmd results\<run>\designs\episode0_final.ric
rem GUI용 사본(vendor\openMotor_gui)과 PyQt6가 필요하다 (README_env.md "openMotor GUI로 보기" 참고).
setlocal
set "ROOT=%~dp0.."
set "RIC=%~f1"
cd /d "%ROOT%\vendor\openMotor_gui"
"%ROOT%\.venv\Scripts\python.exe" -W ignore main.py "%RIC%"
