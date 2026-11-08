@echo off
cd /d D:/Dev/maybe-useful/recognition
set PYTHONPATH=code
.venv\Scripts\python.exe code\experiments\servo_gui.py
if errorlevel 1 pause
