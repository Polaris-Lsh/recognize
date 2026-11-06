@echo off
cd /d D:\Dev\maybe-useful\recognition
.venv\Scripts\python.exe experiments\servo_gui.py
if errorlevel 1 pause
