@echo off
cd /d "%~dp0"
echo Starting LIVE camera ISL detector...
.\venv310\Scripts\python.exe isl_detection.py
pause
