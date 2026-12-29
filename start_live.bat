@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ==============================================================
echo   LiveTalking Digital Human - Windows CPU Full Stack Launcher
echo   WebRTC (VP8) + Wav2Lip (phuongloan) + TTS + LLM + Record
echo ==============================================================

:: Toi uu da luong CPU cho PyTorch / OpenCV & bitrate WebRTC 3 Mbps
set OMP_NUM_THREADS=%NUMBER_OF_PROCESSORS%
set MKL_NUM_THREADS=%NUMBER_OF_PROCESSORS%
set WEBRTC_WIDTH=512
set WEBRTC_HEIGHT=512

:: Cau hinh TTS (Edge TTS vi-VN-HoaiMyNeural, co the dat OMNI_TTS_URL neu bat server 8091)
set WAV2LIP_OFFSET_MS=30

:: Kich hoat moi truong ao venv neu co
if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
)

:: Mo san trinh duyet sau 4 giay (cho server prewarm xong phuongloan)
start "" cmd /c "timeout /t 4 /nobreak >nul && start http://localhost:8030"

:: Khoi chay full tinh nang: WebRTC (3Mbps VP8) + Wav2Lip (batch=2, 512x512, 25fps) + TTS + LLM + Record + Audiotype
python app.py --host 0.0.0.0 --port 8030 --model wav2lip --avatar_id phuongloan --W 512 --H 512 --fps 25 --batch_size 2 --tts edgetts --REF_FILE vi-VN-HoaiMyNeural --bitrate 3000000 --llm

pause
endlocal
