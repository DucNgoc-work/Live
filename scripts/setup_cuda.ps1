param(
    [string]$CudaTag = "cu124"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "=== 1. Kiem tra GPU NVIDIA ===" -ForegroundColor Cyan
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Warning "Khong tim thay nvidia-smi! Hay cai NVIDIA Driver tren may co GPU NVIDIA truoc khi chay CUDA."
} else {
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
}

$Pip = Join-Path $ProjectRoot "venv\Scripts\pip.exe"
$Py  = Join-Path $ProjectRoot "venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "Chua co venv -> tao venv moi..."
    python -m venv venv
}

Write-Host "=== 2. Go PyTorch CPU & onnxruntime CPU (neu co) ===" -ForegroundColor Cyan
& $Pip uninstall -y torch torchvision torchaudio onnxruntime 2>$null | Out-Null

Write-Host "=== 3. Cai PyTorch CUDA ($CudaTag) + onnxruntime-gpu ===" -ForegroundColor Cyan
& $Pip install --no-cache-dir torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/$CudaTag"
& $Pip install --no-cache-dir onnxruntime-gpu

Write-Host "=== 4. Cai cac thu vien MuseTalk / Ultralight / LiveTalking ===" -ForegroundColor Cyan
& $Pip install --no-cache-dir "diffusers>=0.30.0" "transformers>=4.44.0" "accelerate>=0.33.0" "einops>=0.7.0" "omegaconf>=2.3.0" "safetensors>=0.4.0" "huggingface-hub>=0.24.0" "numpy>=1.24.0,<2.0.0"

Write-Host "=== 5. Xac nhan CUDA & ONNXRuntime GPU ===" -ForegroundColor Green
& $Py -c "import torch, diffusers, transformers, onnxruntime as ort; print('Torch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'); print('ORT providers:', ort.get_available_providers())"
