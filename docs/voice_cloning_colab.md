# Hướng dẫn nhân bản giọng nói tiếng Việt (ViXTTS) từ `ref.wav` miễn phí trên Google Colab GPU

Dự án `Live` đã tự động tách giọng gốc của từng nhân vật thành `data/avatars/<avatar_id>/ref.wav` và nối sẵn cổng `XTTS_URL`.
Khi chạy **ViXTTS trên Google Colab GPU (T4 miễn phí)**, máy tính CPU của bạn không bị nặng và nhân vật sẽ nói đúng giọng trong video với độ trễ chỉ ~1–2 giây/câu.

## Bước 1: Mở Google Colab (chọn Runtime -> Change runtime type -> T4 GPU) và chạy 1 ô sau

```python
!pip install -q fastapi uvicorn python-multipart huggingface_hub TTS
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared

import os, io, tempfile, subprocess, re, time, threading
import torch, torchaudio
from huggingface_hub import snapshot_download
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import Response
import uvicorn
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

model_dir = snapshot_download("capleaf/viXTTS", local_dir="/content/viXTTS")
config = XttsConfig()
config.load_json(os.path.join(model_dir, "config.json"))
model = Xtts.init_from_config(config)
model.load_checkpoint(config, checkpoint_dir=model_dir, use_deepspeed=False)
model.cuda().eval()

app = FastAPI()

@app.post("/tts_clone")
async def tts_clone(
    text: str = Form(...),
    language: str = Form("vi"),
    speaker_wav: UploadFile = File(...),
):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tf.write(await speaker_wav.read())
        ref_path = tf.name
    try:
        gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=[ref_path])
        out = model.inference(
            text=text,
            language=language if language in ("vi", "en", "zh") else "vi",
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
        )
        wav = torch.tensor(out["wav"]).unsqueeze(0)
        buf = io.BytesIO()
        torchaudio.save(buf, wav, 24000, format="wav")
        return Response(content=buf.getvalue(), media_type="audio/wav")
    finally:
        os.remove(ref_path)

threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8020), daemon=True).start()
time.sleep(2)
proc = subprocess.Popen(["./cloudflared", "tunnel", "--url", "http://127.0.0.1:8020"], stderr=subprocess.PIPE, text=True)
for line in proc.stderr:
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
    if m:
        print("DÁN DÒNG NÀY VÀO TỆP .env CỦA MÁY BẠN:")
        print(f"XTTS_URL={m.group(0)}")
        break
```

## Bước 2: Gắn vào dự án `~/Desktop/Live/.env`

Tạo (hoặc mở) tệp `C:\Users\Le DucNgoc\Desktop\Live\.env` và thêm dòng:
```env
XTTS_URL=https://xxxx.trycloudflare.com
```
Sau đó khởi động lại `python app.py`. Từ lúc này, mỗi khi bạn gửi văn bản cho bất kỳ nhân vật nào (`chinh`, `mai`, `minhthu`, `ngoclinh`, `phuongloan`, `thu`, `tam`), server sẽ tự gửi `data/avatars/<avatar_id>/ref.wav` sang ViXTTS để nói đúng giọng nhân vật đó; nếu tắt Colab, server tự dự phòng về EdgeTTS.
