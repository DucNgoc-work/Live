@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Hop nhat toan bo dich vu ve DUY NHAT cong 8030 (viXTTS in-process + Wav2Lip + WebRTC + LLM)
call "%~dp0run_all_24h.bat" %*
