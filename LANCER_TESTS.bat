@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider > experiments\final\tests_log.txt 2>&1
echo ===FIN=== >> experiments\final\tests_log.txt
echo Tests termines. Tu peux fermer cette fenetre.
pause
