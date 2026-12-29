@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ==============================================================
echo   LiveTalking Digital Human - LIVE 24/7 WATCHDOG MODE
echo   WebRTC DTLS-Patched (VP8 3Mbps) + Auto Lip-Sync + XTTS 8020
echo ==============================================================

:: Toi uu da luong CPU cho PyTorch / OpenCV
set OMP_NUM_THREADS=%NUMBER_OF_PROCESSORS%
set MKL_NUM_THREADS=%NUMBER_OF_PROCESSORS%
set WEBRTC_WIDTH=512
set WEBRTC_HEIGHT=512
set XTTS_URL=http://127.0.0.1:8020
set ULTRALIGHT_OFFSET_MS=20
set WAV2LIP_OFFSET_MS=30

:: Mo san trinh duyet sau 6 giay
start "" cmd /c "timeout /t 6 /nobreak >nul && start http://localhost:8030"

:: Khoi chay Watchdog 24/7 (tu dong bat XTTS 8020 neu da cai coqui-tts, giam sat /health va restart neu loi/treo)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\watchdog_247.ps1" -AvatarId phuongloan -Model ultralight -Port 8030 -Width 512 -Height 512 -Fps 25 -BatchSize 2 -Tts xtts -XttsUrl http://127.0.0.1:8020 -Bitrate 3000000 -AutoStartXtts $true

endlocal
