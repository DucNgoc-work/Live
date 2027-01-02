# Chạy MuseTalk trên máy NVIDIA

MuseTalk cần GPU CUDA. Trên máy CPU, mục MuseTalk trong ô Chọn Model bị khóa và API trả về `gpu_required`.
Wav2Lip và Ultralight vẫn chạy CPU như bình thường.

## Các bước

1. Cài driver NVIDIA, rồi chạy `nvidia-smi` để chắc máy nhận card. Đo trên RTX 3050 8 GB: viXTTS + MuseTalk + GFPGAN chiếm khoảng 6,9 GB cả card, nên 8 GB là mức nên có.
   Muốn FFmpeg 9 dùng `h264_nvenc` thì cần driver 610 trở lên, nếu không server tự dùng `libx264`.
2. Cài PyTorch bản CUDA và các thư viện cần thiết:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/setup_cuda.ps1
   ```
3. Chép đủ trọng số vào `models/`:

   | Tệp | Dung lượng |
   |---|---|
   | `musetalk/musetalkV15/unet.pth` và `musetalk.json` (bản 1.5, nên dùng) hoặc `musetalk/pytorch_model.bin` và `musetalk.json` (bản 1.0) | 3,2 GB |
   | `sd-vae-ft-mse/` (`config.json` và tệp `.bin` hoặc `.safetensors`) | 319 MB |
   | `whisper/` (`config.json` và tệp `.bin` hoặc `.safetensors`) | 144 MB |
   | `face-parse-bisent/79999_iter.pth`, `resnet18-5c106cde.pth` | 96 MB |

   Tải bản 1.5:
   ```powershell
   venv\Scripts\hf.exe download TMElyralab/MuseTalk musetalkV15/unet.pth musetalkV15/musetalk.json --local-dir models/musetalk
   ```

4. Kiểm tra: `python scripts/check_gpu_musetalk.py`. Kết quả cần là `ready`.
5. Dựng dữ liệu cho 7 nhân vật: `python scripts/prepare_all_7_musetalk_gpu.py`.
   Thêm `--dry-run` để chỉ xem kế hoạch.
6. Khởi động lại server, rồi chọn MuseTalk trên giao diện.

## Dữ liệu của từng nhân vật

- `coords_musetalk.json`: khung mặt theo quy ước MuseTalk, dựng được trên CPU bằng `scripts/build_landmark_coords.py`.
- `musetalk/latents.pt`, `musetalk/mask/`, `musetalk/meta.json`: chỉ dựng trên GPU. Đổi tọa độ, `extra_margin` hay
  `parsing_mode` thì dữ liệu này hết hiệu lực và server ghi cảnh báo trong log.

## Cấu hình

- `ENABLE_GPU_MODELS` trong `.env` (hoặc `runtime.enable_gpu_models` trong `config.yaml`): `auto` dùng GPU khi có CUDA,
  `false` luôn chạy CPU.
- `avatar.musetalk.batch_size`, `use_fp16`, `extra_margin` trong `config.yaml`. `auto` chọn theo VRAM; tràn VRAM thì server tự chia đôi lô.
- Luôn chạy server bằng Python trong `venv` (bản PyTorch có CUDA). Python cài chung của máy có thể chỉ có bản CPU.
