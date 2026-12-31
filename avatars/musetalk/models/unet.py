import torch
import torch.nn as nn
import math
import json

from diffusers import UNet2DConditionModel
import sys
import time
import numpy as np
import os

from utils.device import has_cuda

class PositionalEncoding(nn.Module):
    def __init__(self, d_model=384, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        b, seq_len, d_model = x.size()
        pe = self.pe[:, :seq_len, :]
        x = x + pe.to(x.device)
        return x
    
class UNet():
    def __init__(self, 
                 unet_config,
                 model_path,
                 use_float16=False,
                 device=None
        ):
        with open(unet_config, 'r') as f:
            unet_config = json.load(f)
        self.pe = PositionalEncoding(d_model=384)
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if has_cuda() else "cpu")

        # Khởi tạo cấu trúc trên meta device (0 byte RAM) + mmap=True/assign=True để tránh cấp phát gấp đôi >6GB RAM
        loaded_via_meta = False
        try:
            with torch.device("meta"):
                self.model = UNet2DConditionModel(**unet_config)
            weights = torch.load(model_path, map_location="cpu", weights_only=False, mmap=True)
            if isinstance(weights, dict) and "state_dict" in weights:
                weights = weights["state_dict"]
            self.model.load_state_dict(weights, assign=True)
            loaded_via_meta = True
        except Exception:
            loaded_via_meta = False

        if not loaded_via_meta:
            self.model = UNet2DConditionModel(**unet_config)
            try:
                weights = torch.load(model_path, map_location="cpu", weights_only=False, mmap=True)
            except TypeError:
                weights = torch.load(model_path, map_location="cpu")
            if isinstance(weights, dict) and "state_dict" in weights:
                weights = weights["state_dict"]
            try:
                self.model.load_state_dict(weights, assign=True)
            except TypeError:
                self.model.load_state_dict(weights)

        del weights
        if use_float16:
            self.model = self.model.half()
        self.model.to(self.device).eval()
    
if __name__ == "__main__":
    unet = UNet()
