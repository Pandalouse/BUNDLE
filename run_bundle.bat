@echo off
REM Start the SAXS/WAXS BUNDLE launcher (Windows).
cd /d "%~dp0"
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
%PY% saxs_bundle.py %*
if errorlevel 1 pause
