# Live Talking Avatar

Hệ thống nhân vật ảo tương tác thời gian thực (WebRTC + LLM + EdgeTTS + Wav2Lip), thiết kế theo bố cục **LiveTalking-vi**.

- **Tác giả:** Lê Đức Ngọc
- **GitHub:** https://github.com/DucNgoc-work/Live
- **Email:** leducngoc.work@gmail.com

## Cấu trúc chính
- `app.py`, `config.py`, `config.yaml`, `registry.py`, `llm.py`
- `server/` — routes, avatar_routes, webrtc, rtc_manager, session_manager, task_manager, admin_db, asr_server
- `avatars/` — wav2lip (cùng audio_features)
- `tts/` — base_tts, edge (`vi-VN-HoaiMyNeural`, `vi-VN-NamMinhNeural`)
- `streamout/` — webrtc, rtmp (FFmpeg), virtualcam (`pyvirtualcam`)
- `web/` — index, avatars, avatar, admin, dashboard, virtualcam, tts, asr, webrtcapi, rtmpapi
- `docs/` — api.md, avatar_api.md, admin_api.md, virtualcam_guide.md

## Chạy nhanh
```bash
source venv/Scripts/activate
python app.py
### 2. Bổ sung các trang `web/` còn thiếu để đủ bố cục file zip (Light Mode)

Tạo **`web/avatar.html`**, **`web/webrtcapi.html`**, **`web/rtmpapi.html`** và **`web/client.js`** cùng tông màu xanh dương–tím:

```bash
cat << 'EOF' > web/avatar.html
<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Chi tiết nhân vật - Live Talking Avatar</title>
  <style>
    :root { --bg: #eef2f9; --card: #fff; --border: #e2e8f0; --text: #1e293b; --muted: #64748b; --primary: #4353d8; --shadow: 0 4px 16px rgba(15,23,42,0.06); }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg); color: var(--text); }
    header { background: linear-gradient(90deg, #3b5bdb 0%, #4c51bf 100%); color: #fff; padding: 12px 28px; display: flex; justify-content: space-between; align-items: center; }
    header a { color: #fff; text-decoration: none; font-size: 13px; margin-left: 14px; }
    .container { max-width: 820px; margin: 24px auto; padding: 0 18px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; box-shadow: var(--shadow); }
    .meta { font-size: 13px; color: var(--muted); line-height: 1.8; }
    code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; }
  </style>
</head>
<body>
  <header>
    <div style="font-weight:700; font-size:17px;">LiveTalking · Chi tiết nhân vật</div>
    <nav>
      <a href="/">← Phòng điều khiển</a>
      <a href="/avatars">Quản lý nhân vật</a>
      <a href="/admin">Trang quản trị</a>
    </nav>
  </header>
  <div class="container">
    <div class="card">
      <h3 style="margin-top:0;">Thông tin nhân vật (Lê Đức Ngọc)</h3>
      <div class="meta">
        <div>Nhân vật mặc định: <code>ngoclinh</code>, <code>phuongloan</code></div>
        <div>Đường dẫn video gốc: <code>data/avatars/&lt;avatar_id&gt;/source.mp4</code></div>
        <div>Mô hình nhép môi: <code>wav2lip</code> (25 FPS)</div>
      </div>
    </div>
  </div>
</body>
</html>

## Cấu trúc dự án

```text
Live/
├── server/                        # Signaling, quản lý phiên, ASR WS và preview nhân vật
│   ├── routes.py                  # Đăng ký HTTP/WebRTC routes và singletons đầu ra
│   ├── webrtc.py                  # Xử lý SDP offer/answer và vòng đời kết nối RTC
│   ├── avatar_preview.py          # API /api/avatar_previews, ảnh xem trước và JS picker
│   └── asr_server.py              # WebSocket ASR (/ws/asr), VAD năng lượng và Whisper
├── streamout/                     # Các bộ xuất luồng video/âm thanh
│   ├── webrtc.py                  # Audio/Video tracks cho aiortc
│   ├── rtmp.py                    # Đẩy luồng FLV/H.264 tới máy chủ RTMP qua FFmpeg
│   └── virtualcam.py              # Xuất khung hình sang OBS Virtual Camera (pyvirtualcam)
├── avatars/                       # Engine lip-sync và trích xuất đặc trưng âm thanh
│   ├── audio_features/            # Trích xuất đặc trưng (hubert.py, whisper.py)
│   ├── musetalk/                  # Pipeline MuseTalk (genavatar.py, models/, utils/)
│   └── ultralight/                # Nhánh nhân vật nhẹ cho suy luận nhanh
├── tts/                           # Các nhà cung cấp tổng hợp giọng nói (Edge, Azure, ...)
├── web/                           # Giao diện trình duyệt và bảng điều khiển
│   ├── index.html                 # Trang chính WebRTC, điều khiển văn bản/âm thanh
│   ├── virtualcam.html            # Điều khiển OBS Virtual Camera
│   ├── avatar-picker.js           # Menu chọn Avatar ID kèm ảnh & xem trước trực tiếp
│   ├── reconnect-toggle.js        # Nút ngắt và kết nối lại phiên WebRTC tại chỗ
│   ├── whep.js                    # Client phát luồng theo chuẩn WHEP
│   ├── avatars.html               # Danh sách và quản lý nhân vật
│   └── webrtcapi-asr.html         # Kết hợp WebRTC với thu âm micro qua ASR
├── data/                          # Dữ liệu nhân vật (mai, minhthu, ngoclinh, phuongloan, thu)
├── docs/                          # Tài liệu hướng dẫn (virtualcam_guide.md, ...)
├── tests/                         # Kiểm thử đơn vị (test_asr_server.py)
├── app.py                         # Điểm khởi chạy ứng dụng aiohttp
├── config.py                      # Nạp và chuẩn hóa cấu hình
├── config.yaml                    # Tham số vận hành mặc định
├── requirements.txt               # Danh sách phụ thuộc Python
├── README.md                      # Tài liệu chính (tiếng Việt)
└── README-EN.md                   # Tài liệu tiếng Anh
```
