import os
import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

CONFIG_PATH = os.getenv("CONFIG_PATH", "config.yaml")

def load_config(path: str = CONFIG_PATH) -> dict:
    if not os.path.exists(path):
        return {
            "server": {"host": "0.0.0.0", "port": 8030, "transport": "webrtc"},
            "avatar": {"default_id": "phuongloan", "model": "wav2lip", "batch_size": 2, "fps": 25, "img_size": 256},
            "tts": {"engine": "edgetts", "voice": "vi-VN-HoaiMyNeural", "ref_text": ""},
            "stream": {"push_url": "", "virtualcam": False},
        }
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

CFG = load_config()

if "CFG" not in globals():
    CFG = load_config()
CONFIG = CFG

CONFIG.setdefault("project", {"name": "LiveTalking"})
