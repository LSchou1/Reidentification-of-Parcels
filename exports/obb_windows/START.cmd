@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist "runtime\python.exe" (
  echo Pak hele ZIP-filen ud foerst. runtime\python.exe mangler.
  pause
  exit /b 1
)
echo Starter batch 16-modellen. Vent venligst...
"runtime\python.exe" -X utf8 "app\run.py"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" (
  echo.
  echo Se output\seneste_fejl.txt eller fejlbeskeden ovenfor.
  echo Ved DLL-fejl: koer den medfoelgende VC_redist.x64.exe og proev igen.
)
echo.
pause
exit /b %RESULT%
