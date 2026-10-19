@echo off
rem Stops the Drishti server started by start_all.bat (whatever is listening on port 8000).
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8000 " ^| findstr "LISTENING"') do (
    echo Stopping process %%p ...
    taskkill /PID %%p /F >nul 2>&1
)
taskkill /FI "WINDOWTITLE eq Drishti server*" /F >nul 2>&1
echo Done.
