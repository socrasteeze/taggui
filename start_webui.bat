@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONPATH=%~dp0taggui"
"%~dp0venv\Scripts\python.exe" -m webui %*
set "webui_exit=%ERRORLEVEL%"
popd
exit /b %webui_exit%
