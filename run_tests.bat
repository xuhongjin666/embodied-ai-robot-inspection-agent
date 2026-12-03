@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python test_scratch_path.py || goto :failed
python test_continuous_scan.py || goto :failed
python test_pipeline.py || goto :failed
python benchmark.py || goto :failed

echo.
echo All offline tests passed.
exit /b 0

:failed
echo.
echo A test failed. Check the traceback and logs\app.log.
pause
exit /b 1
