import json
import os
import yaml
from dotenv import load_dotenv

load_dotenv()

def load_config(yaml_path: str = "config.yaml", custom_path: str = "data/custom_config.json") -> dict:
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if os.path.exists(custom_path):
        with open(custom_path, "r", encoding="utf-8") as f:
            cfg["custom"] = json.load(f)
    else:
        cfg["custom"] = {}

    return cfg

CONFIG = load_config()
