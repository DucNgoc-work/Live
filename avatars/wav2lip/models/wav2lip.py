import os
from utils.logger import get_logger

logger = get_logger("Wav2LipModel")

def load_wav2lip_checkpoint(checkpoint_path: str, device: str = "cpu"):
    """Nạp trọng số Wav2Lip nếu máy đã cài PyTorch và có file .pth."""
    if not os.path.exists(checkpoint_path):
        logger.info(f"Không thấy trọng số tại {checkpoint_path} -> dùng chế độ nhẹ CPU.")
        return None
    try:
        import torch
        ckpt = torch.load(checkpoint_path, map_location=device)
        logger.info(f"Đã nạp checkpoint Wav2Lip từ {checkpoint_path} lên {device}.")
        return ckpt
    except ImportError:
        logger.warning("Chưa cài PyTorch -> không thể nạp file .pth.")
        return None
