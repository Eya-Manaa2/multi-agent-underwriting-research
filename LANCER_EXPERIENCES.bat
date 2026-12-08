@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
echo Installation de pytest et scipy si besoin... > experiments\final\run_log.txt
".venv\Scripts\python.exe" -m pip install -q pytest scipy >> experiments\final\run_log.txt 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -Command "& .\run_final.ps1 %* *>&1 | Out-File -Append -Encoding utf8 experiments\final\run_log.txt"
echo ===FIN=== >> experiments\final\run_log.txt
echo Termine. Tu peux fermer cette fenetre.
pause
