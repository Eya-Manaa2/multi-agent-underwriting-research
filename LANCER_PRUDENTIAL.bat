@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" experiments\underwriting\prudential_decision.py > experiments\final\prudential_log.txt 2>&1
echo ===FIN=== >> experiments\final\prudential_log.txt
echo Termine. Tu peux fermer cette fenetre.
pause
