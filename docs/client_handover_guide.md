# Hướng dẫn Vận hành & Bàn giao Hệ thống Livestream AI 24/7 (LiveTalking)

## 1. Tổng quan tính năng hoàn thiện
- **Nhân vật số đồng bộ khẩu hình thời gian thực:** Hỗ trợ `Wav2Lip` (tối ưu chạy mượt ngay trên CPU với mặt nạ elip sắc nét + khớp màu LAB), `Ultralight` (đã mở Build + sửa tensor HuBERT) và `MuseTalk V1.5` (256×256 khi chạy trên GPU NVIDIA).
- **Đồng bộ âm thanh ↔ khẩu hình khóa đồng hồ (`Clock-Locked Sync`):** Không trôi nhịp trên CPU, tự khớp mốc giây khi phát/tạm dừng/phát lại hoặc đổi tốc độ `0.5x–2.0x`.
- **Sân khấu dọc 9:16 chuẩn Shopee Live / TikTok Live:** Chuyển nhanh `9:16` ↔ `16:9`, bật/tắt lớp phủ bán hàng (tên shop, voucher, đếm ngược quà tặng, 4 ưu điểm, bình luận nổi, thả tim, thẻ ghim sản phẩm có giá + nút *Mua ngay*), nút **Toàn màn hình OBS**.
- **Kịch bản Livestream AI 24/7 lưu SQLite (`data/admin.db`):** Tự động xoay vòng danh sách câu bán hàng 24/7, hỗ trợ biến động `{shop_name}`, `{product_name}`, `{price}`, `{voucher}`, có bộ nhớ đệm `_TTS_CACHE` (lặp lại <10ms, chống rớt mạng EdgeTTS).
- **Giỏ hàng sản phẩm ghim & Tự động trả lời bình luận (Auto-Reply):** Thêm/Ghim/Xóa sản phẩm trực tiếp trên giao diện; bình luận khách hàng (qua thanh chat hoặc API webhook `POST /api/livestream/comment`) được AI tự trả lời đúng giá/ưu đãi của sản phẩm đang ghim và nói khớp khẩu hình, sau đó tự tiếp tục kịch bản 24/7.
- **Giọng gốc nhân vật (`ref.wav`) & Nhân bản giọng nói:** Tự động tách `ref.wav` từ video nguồn `source.mp4`, hỗ trợ phát trực tiếp giọng gốc/file thu âm (`/humanaudio`) và kết nối server ViXTTS/GPT-SoVITS qua `.env` (`XTTS_URL` / `SOVITS_URL`).

---

## 2. Khởi chạy hệ thống (Windows / UCRT64)

```bash
cd "/c/Users/Le DucNgoc/Desktop/Live"
source venv/Scripts/activate
python app.py
```
Mở trình duyệt: `http://localhost:8030` (nhấn **Ctrl + F5** lần đầu sau khi cập nhật).

---

## 3. Quy trình vận hành Livestream AI 24/7
1. **Chọn nhân vật & mô hình:** Chọn nhân vật (`chinh`, `mai`, `minhthu`, `ngoclinh`, `phuongloan`, `thu`, `tam` hoặc tạo mới tại `/avatars`) → chọn **Wav2Lip** (trên CPU) hoặc **MuseTalk 1.5** (trên GPU).
2. **Bật sân khấu 9:16:** Bấm **📱 Khung dọc 9:16** và **🛍️ Lớp phủ Shopee Live**.
3. **Cập nhật giỏ hàng & kịch bản:** Thêm/ghim sản phẩm ở mục **📦 Giỏ hàng sản phẩm ghim**, chỉnh tên shop / mã giảm giá / các câu kịch bản rồi bấm **💾 Lưu cấu hình**.
4. **Bắt đầu phát Live:** Bấm **▶ Bật Live** (chờ 2–3 giây chuyển `/video_feed`), sau đó bấm **▶ Chạy Live 24/7**.
5. **Trả lời bình luận khách hàng:** Gõ câu hỏi ở thanh bình luận ngay dưới khung video (hoặc đẩy từ tool đọc comment Shopee/TikTok vào `POST /api/livestream/comment`).
6. **Phát lên Shopee Live / TikTok Live qua OBS:**
   - Cách 1: Bấm **⛶ Toàn màn hình OBS** rồi dùng *Window Capture* trong OBS.
   - Cách 2: Mở `/virtualcam.html` để xuất qua **OBS Virtual Camera**, hoặc dùng `/rtmpapi.html` đẩy thẳng luồng RTMP.

---

## 4. API tích hợp Webhook bình luận Shopee / TikTok
Gửi bình luận thực từ bên ngoài vào hệ thống để nhân vật tự trả lời ngay trên sóng:

```http
POST http://localhost:8030/api/livestream/comment
Content-Type: application/json

{
  "sessionid": "<mã phiên đang chạy>",
  "username": "Minh Anh",
  "comment": "Sản phẩm này giá bao nhiêu, có freeship không shop?",
  "auto_reply": true,
  "defer_play": false
}
```

## 5. Cấu hình mở rộng trong tệp `.env`
```env
# (Tùy chọn) Bật Chat AI GPT trả lời linh hoạt hơn FAQ nội bộ
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini

# (Tùy chọn) Nối server ViXTTS trên Colab GPU để đọc văn bản bằng đúng giọng ref.wav của nhân vật
XTTS_URL=
```
