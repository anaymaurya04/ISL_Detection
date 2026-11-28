@echo off
cd /d "%~dp0"
echo Starting recorded ISL demo (real model output, no camera needed)...
.\venv310\Scripts\python.exe demo_replay.py
pause
