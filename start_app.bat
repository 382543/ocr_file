@echo off
setlocal
cd /d "%~dp0"
rem Keep the active environment. On multi-Python systems prefer an OCR-ready installation.
set "APP_PYTHON=python"
if not defined VIRTUAL_ENV if not defined CONDA_PREFIX (
    python -c "import importlib.util as u, sys; sys.exit(u.find_spec('rapidocr_onnxruntime') is None)" >nul 2>&1
    if errorlevel 1 (
        py -3.12 -c "import importlib.util as u, sys; sys.exit(u.find_spec('rapidocr_onnxruntime') is None)" >nul 2>&1
        if not errorlevel 1 set "APP_PYTHON=py -3.12"
    )
)
echo Starting Document OCR ^& Excel Feedback AI server with %APP_PYTHON%...
echo Web UI will open at http://127.0.0.1:8000/excel-ai
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000/excel-ai"
%APP_PYTHON% -m src.cli serve
pause
