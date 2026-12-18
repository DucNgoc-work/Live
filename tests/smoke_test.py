import urllib.request
import json

BASE = "http://localhost:8030"
URLS = [
    "/",
    "/avatars",
    "/dashboard",
    "/admin",
    "/tts/index.html",
    "/api/avatars",
    "/api/tasks",
]

for path in URLS:
    url = BASE + path
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            print(f"[OK {resp.status}] {path}")
    except Exception as exc:
        print(f"[FAIL] {path} -> {exc}")

# Kiểm tra POST /set_audiotype
try:
    req = urllib.request.Request(
        BASE + "/set_audiotype",
        data=json.dumps({"sessionid": "test", "audiotype": 1}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        print(f"[OK {resp.status}] POST /set_audiotype -> {resp.read().decode('utf-8')}")
except Exception as exc:
    print(f"[FAIL] POST /set_audiotype -> {exc}")
