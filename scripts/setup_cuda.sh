#!/usr/bin/env bash
set -euo pipefail

CUDA_TAG="${1:-cu124}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

echo "=== 1. Kiem tra GPU NVIDIA ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
else
  echo "[CANH BAO] Khong tim thay nvidia-smi tren may nay."
fi

if [ -x "$PROJECT_ROOT/venv/Scripts/python.exe" ]; then
  PY="$PROJECT_ROOT/venv/Scripts/python.exe"
  PIP="$PROJECT_ROOT/venv/Scripts/pip.exe"
elif [ -x "$PROJECT_ROOT/venv/bin/python" ]; then
  PY="$PROJECT_ROOT/venv/bin/python"
  PIP="$PROJECT_ROOT/venv/bin/pip"
else
  python -m venv venv
  PY="$PROJECT_ROOT/venv/Scripts/python.exe"
  PIP="$PROJECT_ROOT/venv/Scripts/pip.exe"
fi

echo "=== 2. Cai PyTorch CUDA ($CUDA_TAG) + onnxruntime-gpu ==="
"$PIP" uninstall -y torch torchvision torchaudio onnxruntime || true
"$PIP" install --no-cache-dir torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/$CUDA_TAG"
"$PIP" install --no-cache-dir onnxruntime-gpu

echo "=== 3. Cai cac thu vien MuseTalk / Ultralight ==="
"$PIP" install --no-cache-dir "diffusers>=0.30.0" "transformers>=4.44.0" "accelerate>=0.33.0" "einops>=0.7.0" "omegaconf>=2.3.0" "safetensors>=0.4.0" "huggingface-hub>=0.24.0" "numpy>=1.24.0,<2.0.0"

echo "=== 4. Kiem tra CUDA ==="
"$PY" -c "import torch, diffusers, transformers, onnxruntime as ort; print('Torch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'); print('ORT providers:', ort.get_available_providers())"
