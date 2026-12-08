@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "OLLAMA_EXE=ollama"
where ollama >nul 2>&1 || set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not "%OLLAMA_EXE%"=="ollama" if not exist "%OLLAMA_EXE%" (echo Ollama introuvable : installe-le depuis ollama.com puis relance ce fichier. > experiments\final\ollama_log.txt & type experiments\final\ollama_log.txt & pause & exit /b 1)
echo Ollama : %OLLAMA_EXE% > experiments\final\ollama_log.txt
echo Telechargement du modele local qwen2.5:3b (environ 2 Go)... >> experiments\final\ollama_log.txt
"%OLLAMA_EXE%" pull qwen2.5:3b >> experiments\final\ollama_log.txt 2>&1
"%OLLAMA_EXE%" list >> experiments\final\ollama_log.txt 2>&1
echo ===FIN=== >> experiments\final\ollama_log.txt
echo Termine. Tu peux fermer cette fenetre.
pause
