@echo off
cd /d "%~dp0"
title Indian Traffic Signal Detection using RF-DETR Nano and YOLO26 Nano
".venv\Scripts\python.exe" realtime_detection.py %*
if errorlevel 1 pause
