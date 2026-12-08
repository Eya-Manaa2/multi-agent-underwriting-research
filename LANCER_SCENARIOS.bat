@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" -m experiments.final.run_all --only benchmark,scenarios > experiments\final\run_log2.txt 2>&1
echo ===FIN=== >> experiments\final\run_log2.txt
echo Termine. Tu peux fermer cette fenetre.
pause
