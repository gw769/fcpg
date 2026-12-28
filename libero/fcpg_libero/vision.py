"""The frozen image encoder: DINOv3 ViT-L/16.

An image of 640 x 480 pixels is downsampled by a factor of two (cv2.INTER_AREA), which gives 20 x 15 = 300 patches with
1024-dimensional features (last layer after its normalization, without class and register tokens). The features are
stored as 8-bit integers with one 16-bit scale per 32 channels; the networks always receive the dequantized values.
Weights: facebook/dinov3-vitl16-pretrain-lvd1689m (DINOv3 License), not part of this repository; the environment
variable DINOV3 gives their folder.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

INPUT_W, INPUT_H, PATCH = 320, 240, 16
GRID_W, GRID_H = INPUT_W // PATCH, INPUT_H // PATCH
PATCHES, FEATURE_DIM, GROUP = GRID_W * GRID_H, 1024, 32
SCALES = FEATURE_DIM // GROUP
STRIDE = 5                                 # one observation every 0.5 s: every fifth reading
NAME = "dinov3_vitl16_320x240_int8_render_s5"  # files of an episode: NAME.npy and NAME.scale.npy


def resize(rgb):
    return cv2.resize(rgb, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)


def patch_xy():
    """centre of every patch in the image, x and y in [-1, 1], [300, 2]"""
    y, x = torch.meshgrid(torch.linspace(-1, 1, GRID_H), torch.linspace(-1, 1, GRID_W), indexing="ij")
    return torch.stack((x.flatten(), y.flatten()), -1)


def pack(features):
    """[..., 1024] -> int8 [..., 1024] and float16 scales [..., 32]"""
    groups = features.float().unflatten(-1, (SCALES, GROUP))
    scales = (groups.abs().amax(-1) / 127.0).to(torch.float16)
    divide = torch.where(scales > 0, scales.float(), 1.0)[..., None]
    return (groups / divide).round().clamp(-127, 127).to(torch.int8).flatten(-2), scales


def unpack(values, scales, dtype=torch.float16, chunk=1 << 14):
    """inverse of pack, in chunks to save memory"""
    out = torch.empty(values.shape, dtype=dtype, device=values.device)
    v, s, o = values.reshape(-1, SCALES, GROUP), scales.reshape(-1, SCALES), out.view(-1, SCALES, GROUP)
    for i in range(0, len(v), chunk):
        o[i:i + chunk] = (v[i:i + chunk].float() * s[i:i + chunk].float()[..., None]).to(dtype)
    return out


class Encoder:
    def __init__(self, device="cuda", weights=None):
        from transformers import AutoModel
        weights = Path(weights or os.environ["DINOV3"])
        self.model = AutoModel.from_pretrained(str(weights), dtype=torch.float32).to(device).eval()
        settings = json.loads((weights / "preprocessor_config.json").read_text())
        self.mean, self.std = (torch.tensor(settings[k], device=device).view(1, 3, 1, 1)
            for k in ("image_mean", "image_std"))
        self.skip, self.device = 1 + self.model.config.num_register_tokens, device

    @torch.no_grad()
    def __call__(self, rgb):
        """uint8 [N, 240, 320, 3] -> [N, 300, 1024]"""
        x = torch.as_tensor(np.asarray(rgb)).to(self.device).permute(0, 3, 1, 2).float() / 255
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16):
            out = self.model(pixel_values=x).last_hidden_state[:, self.skip:]
        if out.shape[1:] != (PATCHES, FEATURE_DIM) or not torch.isfinite(out).all():
            raise RuntimeError(f"the picture coder gave {tuple(out.shape)} or numbers that are not finite")
        return out
