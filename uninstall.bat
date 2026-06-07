@echo off
rem WhisperStenograff uninstaller launcher.
rem Hands off to uninstall.ps1, which shows a confirmation dialog and then
rem removes the entire project folder and shortcuts from outside the folder.
start "" powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0uninstall.ps1"
exit /b 0
