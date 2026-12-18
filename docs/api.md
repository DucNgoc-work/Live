# Tài liệu API - Live Talking Avatar

- `GET /` — Giao diện trò chuyện Avatar (WebRTC + TTS + Micro).
- `GET /dashboard` — Bảng điều khiển tổng quan.
- `GET /avatars` — Trang quản lý danh sách Avatar.
- `GET /admin` — Trang xem phiên hoạt động và nhật ký hội thoại.
- `POST /offer` — Thiết lập kết nối WebRTC (`{ "sdp", "type", "avatar_id" }`).
- `POST /human` — Gửi văn bản nói/chat (`{ "sessionid", "text", "type": "echo" | "chat" }`).
- `POST /interrupt_talk` — Ngắt lời Avatar (`{ "sessionid" }`).
- `GET /api/avatars` — Lấy danh sách Avatar trong `data/avatars/`.
- `POST /api/avatars/build` — Chạy nền tách khung hình & tọa độ khuôn mặt.
- `GET /api/admin/stats` — Xem phiên WebRTC đang mở và lịch sử chat.
