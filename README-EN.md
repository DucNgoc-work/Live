# LiveTalking Avatar

Real-time interactive digital human streaming system supporting WebRTC, Edge-TTS, and Wav2Lip / MuseTalk / Ultralight avatars.

## Quick Start

    pip install -r requirements.txt
    python app.py

Open `http://localhost:8030` in Chrome or Edge to connect via WebRTC.

## Structure
- `app.py`, `config.py`, `config.yaml`: Application entrypoint and configuration
- `avatars/`: Avatar engines (`wav2lip`, `musetalk`, `ultralight`) and audio feature extractors
- `tts/`: Text-to-speech providers (`edge`, `azure`, `doubao`, `omnitts`, `qwentts`, `sovits`, `tencent`, `xtts`)
- `server/` & `streamout/`: HTTP/WebRTC signaling, session management, and media output tracks
- `web/`: Browser frontend and ASR/TTS consoles
