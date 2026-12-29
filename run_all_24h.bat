@echo off
chcp 65001 >nul
cd /d "%~dp0"

if "%~1"=="" (
    set "AVATAR_ID=mai"
) else (
    set "AVATAR_ID=%~1"
)

if exist "%~dp0venv\Scripts\activate.bat" (
    call "%~dp0venv\Scripts\activate.bat"
) else (
    echo [CANH BAO] Khong tim thay venv\Scripts\activate.bat - se dung python he thong.
)

set "OMP_NUM_THREADS=%NUMBER_OF_PROCESSORS%"
set "MKL_NUM_THREADS=%NUMBER_OF_PROCESSORS%"
set "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1"
set "COQUI_TOS_AGREED=1"
set "WEBRTC_WIDTH=512"
set "WEBRTC_HEIGHT=512"

rem Tu dong giai phong tien trinh app.py cu dang chiem cong 8030 de luon nap code moi
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":8030 " ^| findstr "LISTENING"') do (
    echo [Khoi dong] Dang dong tien trinh cu PID %%P tren cong 8030...
    taskkill /F /PID %%P >nul 2>&1
)
timeout /t 1 /nobreak >nul

echo ============================================================================
echo   LIVETALKING DIGITAL HUMAN - ALL-IN-ONE PORT 8030 (24/7 WATCHDOG)
echo ============================================================================
echo   Giao dien Web  : http://localhost:8030
echo   Voice Cloning  : viXTTS IN-PROCESS (ngay ben trong app.py, khong can cong phu)
echo   Avatar mac dinh: %AVATAR_ID% (data/avatars/%AVATAR_ID%/ref_voice.wav)
echo   Watchdog 24/7  : Tu khoi dong lai sau 5 giay neu app.py loi
echo ============================================================================

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\watchdog_247.ps1" -AvatarId "%AVATAR_ID%" -Model ultralight -Transport webrtc -ListenPort 8030 -Width 512 -Height 512 -Fps 25 -BatchSize 2 -Tts xtts -Bitrate 3000000 -RestartDelaySec 5
if %errorlevel% neq 0 (
    echo.
    echo [LOI] Watchdog ket thuc voi ma loi %errorlevel%.
    pause
)
