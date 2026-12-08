@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo Lancement de l application sur http://localhost:8501 ...
echo (laisse cette fenetre ouverte ; ferme-la pour arreter l application)
".venv\Scripts\python.exe" -m streamlit run streamlit\app.py --server.port 8501 --server.headless true > experiments\final\app_log.txt 2>&1
