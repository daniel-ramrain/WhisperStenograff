@echo off
rem WhisperStenograff uninstaller launcher.
rem Stage 1 (this window) shows the confirmation dialog and a tiny console so
rem the user always sees something happening even if the dialog assemblies
rem fail to load. Stage 2 (the actual deletion) is relaunched hidden from %TEMP%.
title WhisperStenograff - Удаление
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall.ps1"
exit /b 0
