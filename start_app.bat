@echo off
cd /d "%~dp0"
echo Starting Document OCR & Excel Feedback AI server...
echo Web UI will open at http://127.0.0.1:8000/excel-ai
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000/excel-ai"
python -m src.cli serve
pause
