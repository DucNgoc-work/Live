# Ultralight riêng cho từng nhân vật

Ultralight cần một tệp `ultralight.pth` huấn luyện riêng cho từng nhân vật. Thiếu tệp thì mục Ultralight bị khóa,
hệ thống không tự đổi sang model khác.

## Nơi đặt tệp

Chỗ chuẩn: `data/avatars/<id>/ultralight/ultralight.pth`, kèm `meta.json` ghi nguồn dữ liệu, số lượt học và sai số.
Vẫn đọc được chỗ cũ: `data/avatars/<id>/ultralight.pth`, `models/ultralight/<id>.pth`. Không dùng trọng số của nhân vật khác.
Cần thêm HuBERT ở `models/hubert-large-ls960-ft/`.

## Quy ước

| Mục | Giá trị |
|---|---|
| Kiến trúc | `Model(6, mode="hubert")` trong `avatars/ultralight/unet.py` |
| Cắt ảnh | ô vuông trong `coords_ultralight.json` (đầu mũi tới cằm), thu về 168x168, lấy lõi 160x160 `[4:164, 4:164]` |
| Che miệng | hình chữ nhật (5, 5) tới (154, 149) |
| Âm thanh | 16 kHz mono float32, HuBERT 50 bước/giây, mỗi khung lấy 16 bước: `[16, 32, 32]` |
| `state_dict` | dạng thuần, hoặc bọc trong `state_dict`/`model`; tiền tố `module.` được bỏ; nạp `strict=True` |
| `coord_mode` | `landmark` hoặc `full_face`, lưu kèm trong tệp. Không có thì tự chọn |

## Các bước

```
python scripts/train_ultralight.py --avatar_id all --bootstrap-from-musetalk
python scripts/train_ultralight.py --avatar_id all --verify-only
```

Lệnh đầu làm trọn: chuẩn bị dữ liệu, huấn luyện, kiểm định. Nhân vật đã có bản tốt thì được bỏ qua.

- Tốt nhất là có video quay thật 1-5 phút ở `data/raw_videos/<id>.mp4` (mặt thẳng, giọng rõ), rồi chạy lại với `--avatar_id <id> --force`.
- Chưa có video thì `--bootstrap-from-musetalk` cho viXTTS đọc và MuseTalk dựng hình để làm dữ liệu. Khẩu hình khi đó tốt nhất cũng chỉ bằng MuseTalk.
- Bản học xong mà miệng không nghe theo âm thanh (`audio_response` dưới 0,1) thì không được đưa vào sử dụng.

Bước huấn luyện cần GPU. Không có GPU thì mở `training/ultralight/train_ultralight_colab.ipynb` trên Google Colab.
