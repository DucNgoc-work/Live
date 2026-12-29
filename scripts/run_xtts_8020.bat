@echo off
chcp 65001 >nul
title LiveTalking viXTTS Server (Port 8020)
cd /d "%~dp0.."

if "%~1"=="" (
    set "SPEAKER_WAV=data\avatars\chinh\ref_voice.wav"
) else (
    set "SPEAKER_WAV=%~1"
)
if "%~2"=="" (
    set "XTTS_PORT=8020"
) else (
    set "XTTS_PORT=%~2"
)
title LiveTalking viXTTS Server (Port %XTTS_PORT%)

set "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1"
set "COQUI_TOS_AGREED=1"
set "OMP_NUM_THREADS=%NUMBER_OF_PROCESSORS%"
set "MKL_NUM_THREADS=%NUMBER_OF_PROCESSORS%"

set "XTTS_PY=%~dp0..\venv_xtts\Scripts\python.exe"
if not exist "%XTTS_PY%" (
    set "XTTS_PY=%~dp0..\venv\Scripts\python.exe"
)

echo ============================================================================
echo   viXTTS Voice Cloning Server - http://127.0.0.1:%XTTS_PORT%
echo   Python  : %XTTS_PY%
echo   Ref WAV : %SPEAKER_WAV%
echo   Model   : capleaf/viXTTS (models\vixtts\)
echo ============================================================================
echo.

"%XTTS_PY%" -u "%~dp0xtts_server.py" --host 127.0.0.1 --port %XTTS_PORT% --model vixtts --model_dir models/vixtts --speaker_wav "%SPEAKER_WAV%"
echo.
echo [CANH BAO] viXTTS Server da dung (ma loi: %errorlevel%). Cua so giu nguyen de xem log!
pause
