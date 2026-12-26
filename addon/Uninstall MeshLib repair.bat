@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0meshlib_repair\setup.ps1" -Action uninstall
