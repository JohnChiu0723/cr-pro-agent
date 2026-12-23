@echo off
chcp 65001 >nul
cd /d "%~dp0"
if "%~1"=="文字" goto text
where pyw.exe >nul 2>nul
if errorlevel 1 goto text
start "" pyw.exe -3.12 "%~dp0scripts\launcher_ui.py" --desktop
if errorlevel 1 goto text
exit /b 0
:text
py -3.12 scripts\start.py
pause
