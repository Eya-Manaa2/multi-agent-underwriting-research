@echo off
chcp 65001 >nul
echo.
echo Colle ton NOUVEAU jeton Kaggle (il commence par KGAT_) puis appuie sur Entree.
echo Il sera enregistre uniquement sur ce PC, dans %%USERPROFILE%%\.kaggle\access_token
echo.
set /p KTOKEN=Jeton : 
if "%KTOKEN%"=="" (echo Aucun jeton saisi. & pause & exit /b 1)
if not exist "%USERPROFILE%\.kaggle" mkdir "%USERPROFILE%\.kaggle"
<nul set /p ="%KTOKEN%" > "%USERPROFILE%\.kaggle\access_token"
set KTOKEN=
echo Jeton enregistre.
pause
