@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
set LLM_PROVIDER=ollama
set OLLAMA_MODEL=qwen2.5:3b
".venv\Scripts\python.exe" -m experiments.final.run_all --only benchmark,collaboration --with-llm --llm-sample 100 --collab-sample 30 > experiments\final\llm_log.txt 2>&1
echo ===FIN=== >> experiments\final\llm_log.txt
echo Termine. Tu peux fermer cette fenetre.
pause
