# Live Talking Avatar API
Tác giả: Lê Đức Ngọc (`DucNgoc-work/Live`)

- `POST /offer`: Khởi tạo phiên WebRTC (`sdp`, `type`, `avatar_id`)
- `POST /human`: Gửi văn bản TTS (`echo`) hoặc chat LLM (`chat`)
- `POST /interrupt_talk`: Ngắt lời Avatar
- `POST /humanaudio`: Tải tệp âm thanh phát qua Avatar
- `POST /record`: Bắt đầu / tải video đã quay
- `POST /set_audiotype`: Chuyển trạng thái động tác Avatar
