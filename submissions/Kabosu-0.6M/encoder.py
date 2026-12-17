"""Kabosu-0.6M: CAFE encoder. One network, one forward pass per recording, nothing computed outside it.

Kabosu: a small Transformer over all sensor x time patches of a recording, trained from scratch on synthetic signals.

One forward pass per recording. Every sensor is standardised and cut into patches of 16 samples. A patch becomes one
token from its samples, their differences, its mean and spread, and the mean and maximum of 32 learned filters; the level and
size of the sensor are added as an embedding. Every token attends to every token of the recording. The embedding of a
sensor is the mean and the maximum over time of the last block: two times the width of the network.
"""
import hashlib
import json
from pathlib import Path

import cafe
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

WEIGHTS_FOLDER = None
WEIGHTS_REPO, WEIGHTS_REVISION = 'Gruzver/Kabosu-0.6M', 'd8bc86dac48321be108ec5988347c07062fd4f70'
WEIGHTS_SHA256 = {
    "model.safetensors": "c6dfe2d8efc1b18986aea9456a7c5d8f77f73dc88a60ea67a2a1cd7f310ffe97",
    "config.json": "767a344d10a8c634f9434851b20b738d405f8b4c825636d81c3a1e04efa68912",
}

PATCH = 16
PLACES = 32                # learned positions in time: one per patch of a window of 512 samples


class Block(nn.Module):
    """Pre-norm Transformer layer with attention over all tokens."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x):
        n, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, length, width))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Kabosu(nn.Module):
    def __init__(self, width=128, depth=3, heads=2, filters=32):
        super().__init__()
        self.filters = nn.Conv1d(2, filters, 41, padding=20)
        self.embed = nn.Linear(2 * PATCH + 2 + 2 * filters, width)
        self.level = nn.Sequential(nn.Linear(2, width), nn.LayerNorm(width))
        self.position = nn.Parameter(torch.randn(PLACES, width) * 0.02)
        self.offset = nn.Parameter(torch.randn(width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))

    def places(self, patches):
        """Positions of the patches. A recording longer than 512 samples spreads the 32 learned places over its length."""
        centre = torch.arange(patches, device=self.position.device) + 0.5
        if patches > PLACES:
            centre = centre * (PLACES / patches)
        q = (centre - 0.5).clamp(0, PLACES - 1)
        low = q.floor().long()
        high = (low + 1).clamp(max=PLACES - 1)
        w = (q - low)[:, None]
        return self.position[low] * (1 - w) + self.position[high] * w

    def tokens(self, x):
        """x [recordings, time, sensors] -> [recordings, sensors, patches, width]"""
        n, time, sensors = x.shape
        time -= time % PATCH
        s = x[:, :time].transpose(1, 2).float().reshape(n * sensors, time)
        var, mean = torch.var_mean(s, -1, unbiased=False, keepdim=True)
        z = (s - mean) * (var + 1e-8).rsqrt()
        d = torch.diff(z, dim=-1, prepend=z[:, :1])
        level = torch.cat((mean.sign() * mean.abs().log1p(), var.sqrt().log1p()), -1)
        h = F.gelu(self.filters(torch.stack((z, d), 1))).unflatten(-1, (-1, PATCH))
        zp, dp = z.unflatten(-1, (-1, PATCH)), d.unflatten(-1, (-1, PATCH))
        m = zp.mean(-1, keepdim=True)
        f = torch.cat((zp - m, dp, m, zp.std(-1, keepdim=True, unbiased=False),
                       h.mean(-1).transpose(1, 2), h.amax(-1).transpose(1, 2)), -1)
        t = self.embed(f) + 0.5 * self.level(level)[:, None] + self.places(f.shape[1]) + self.offset
        return t.view(n, sensors, f.shape[1], -1)

    def forward(self, x):
        """x [recordings, time, sensors], raw values -> embedding [recordings, sensors, 2 * width]"""
        t = self.tokens(x)
        n, sensors, patches, width = t.shape
        y = t.reshape(n, sensors * patches, width)
        for block in self.blocks:
            y = block(y)
        y = y.view(n, sensors, patches, width)
        return torch.cat((y.mean(2), y.amax(2)), -1)


def weight_files():
    """The two weight files, from the local folder or from Hugging Face at a fixed revision, after a checksum test."""
    files = {}
    for name, digest in WEIGHTS_SHA256.items():
        if WEIGHTS_FOLDER is not None:
            path = Path(WEIGHTS_FOLDER) / name
        else:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(WEIGHTS_REPO, name, revision=WEIGHTS_REVISION))
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name}: checksum differs from the released file")
        files[name] = path
    return files


class KabosuEncoder(cafe.Encoder):
    name = "Kabosu-0.6M"
    max_len = None                 # whole recordings, read in one pass
    store_float16 = False

    def __init__(self):
        files = weight_files()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = Kabosu(**json.loads(files["config.json"].read_text())["network"])
        self.net.load_state_dict(load_file(files["model.safetensors"]))
        self.net.to(self.device).eval()

    @torch.inference_mode()
    def embed(self, x):
        """[recordings, sensors, time] -> float32 [recordings, sensors * 256]. Missing values get the sensor's mean."""
        x = np.asarray(x, np.float64)
        n, sensors, time = x.shape
        missing = ~np.isfinite(x)
        if missing.any():
            mean = np.where(missing, 0, x).sum(-1, keepdims=True) / np.maximum((~missing).sum(-1, keepdims=True), 1)
            x = np.where(missing, mean, x)
        rows = torch.from_numpy(x.astype(np.float32)).transpose(1, 2)
        size = max(1, 65536 // (sensors * max(1, time // PATCH)))      # recordings per batch, independent of each other
        out = [self.net(part.to(self.device)).float().cpu() for part in rows.split(size)]
        return np.nan_to_num(torch.cat(out).reshape(n, -1).numpy(), nan=0.0, posinf=0.0, neginf=0.0)
