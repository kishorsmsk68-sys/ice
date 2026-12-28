@echo off
title Ice AI - Autonomous Desktop Assistant
cd /d "D:\ice"
call .venv\Scripts\activate.bat
set PYTHONIOENCODING=utf-8
echo Starting Ice AI with Floating UI and Voice Agent...
python -m ice.agent %*
pause
