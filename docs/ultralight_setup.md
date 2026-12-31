# Ultralight trên máy CPU

Ultralight cần một tệp `ultralight.pth` huấn luyện riêng cho từng nhân vật. Thiếu tệp thì mục Ultralight bị khóa,
hệ thống không tự đổi sang model khác.

## Nơi đặt tệp

Tìm theo thứ tự: `data/avatars/<id>/ultralight.pth`, `models/ultralight/<id>.pth`,
`models/ultralight/<id>/ultralight.pth`, `models/ultralight.pth`.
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
python training/ultralight/prepare_dataset.py --avatar_id all
python training/ultralight/train_ultralight.py --help
python training/ultralight/verify_ultralight_weights.py --weights data/avatars/<id>/ultralight.pth
```

Bước huấn luyện cần GPU. Không có GPU thì mở `training/ultralight/train_ultralight_colab.ipynb` trên Google Colab.
