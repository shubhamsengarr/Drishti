@echo off
setlocal
rem ============================================================================
rem  Drishti - one-click start (Windows)
rem  Starts the API + frontend on http://localhost:8000 and opens the workspace.
rem  Close the "Drishti server" window (or press Ctrl+C in it) to stop.
rem ============================================================================
cd /d "%~dp0"
title Drishti launcher

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Create it first:
    echo         py -3.12 -m venv .venv
    echo         .venv\Scripts\activate
    echo         pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
    echo         pip install -r requirements\phase4-api.txt -r requirements\phase14-hinglish.txt
    pause & exit /b 1
)

if not exist ".env" (
    echo [ERROR] .env not found. Run:  copy .env.example .env   and set GROQ_API_KEY
    pause & exit /b 1
)
findstr /b /c:"GROQ_API_KEY=" ".env" | findstr /v /c:"GROQ_API_KEY=$" >nul || (
    echo [WARNING] GROQ_API_KEY looks empty in .env - questions will fail with "not_configured".
)

rem romanized-Hindi models (Hinglish detection). Without them the app falls back to the short word list.
if not exist "backend\data\models\indiclid\indiclid-ftr\model_baseline_roman.bin" (
    echo [INFO] Hinglish models not found. Downloading once ^(about 270 MB^)...
    ".venv\Scripts\python.exe" -m backend.app.nlp.romanized_hindi
)

rem already running?
curl -s -o nul http://localhost:8000/health && (
    echo Drishti is already running - opening the workspace.
    start "" http://localhost:8000/workspace.html
    exit /b 0
)

echo Starting the Drishti server ^(models load in about 30-60 seconds^)...
set PYTHONUTF8=1
start "Drishti server" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000"

echo Waiting for the server to be ready...
set /a tries=0
:wait
set /a tries+=1
if %tries% gtr 90 (
    echo [ERROR] The server did not come up in 3 minutes. Check the "Drishti server" window for errors.
    echo         Common causes: port 8000 in use, GPU memory taken by another app.
    pause & exit /b 1
)
ping -n 3 127.0.0.1 >nul
curl -s -o nul http://localhost:8000/health || goto wait

echo.
echo Drishti is ready:  http://localhost:8000/workspace.html
start "" http://localhost:8000/workspace.html
exit /b 0
