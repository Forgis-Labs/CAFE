"""Frozen Tafsut-FEV readout for CAFE. Requires tafsut==0.2.0."""

from contextlib import ExitStack
from pathlib import Path

import cafe
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from tafsut import TafsutModel


def resize_channels(rows):
    """Fill internal gaps, then interpolate each observed span to 1,024 samples."""
    result = np.full((len(rows), 1024), np.nan, dtype=np.float32)
    grid = np.linspace(0.0, 1.0, 1024)
    for i, row in enumerate(rows):
        observed = np.flatnonzero(np.isfinite(row))
        if observed.size == 0:
            continue
        span = row[observed[0] : observed[-1] + 1]
        if len(span) != len(observed):
            span = np.interp(
                np.arange(len(span)), observed - observed[0], row[observed]
            ).astype(np.float32)
        result[i] = np.interp(grid, np.linspace(0.0, 1.0, len(span)), span)
    return result


class TafsutEncoder(cafe.Encoder):
    name = "Tafsut-FEV"
    max_len = 32768
    fixed_length = False
    width_per_channel = 14 * 768
    query_count = 64
    repo = "Tafsut-FM/tafsut-fev"
    revision = "314a3c1118b3bf231b79a157f33fe3a5cc714634"

    def __init__(self, pooling="joint"):
        if pooling not in ("context", "query", "joint"):
            raise ValueError(f"Unknown pooling method: {pooling}")
        self.pooling = pooling
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        hf_hub_download(self.repo, "config.json", revision=self.revision)
        weights = hf_hub_download(self.repo, "model.safetensors", revision=self.revision)
        self.model = TafsutModel.from_pretrained(
            Path(weights).parent, device=self.device, local_files_only=True
        ).requires_grad_(False).eval()

    def _pool(self, states, valid):
        context = states[:, : valid.shape[1]].float()
        context_max = context.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
        if self.pooling == "context":
            return context_max
        query_max = states[:, -self.query_count :].float().amax(1)
        if self.pooling == "query":
            return query_max
        return torch.maximum(context_max, query_max)

    @torch.inference_mode()
    def embed(self, x):
        n, channels, length = x.shape
        rows = np.asarray(x, dtype=np.float32).reshape(n * channels, length)
        features = np.empty((len(rows), self.width_per_channel), dtype=np.float32)
        encoder = self.model.backbone.encoder
        pooled = []
        valid = None

        def capture_mask(module, args):
            nonlocal valid
            # The encoder appends one register followed by the forecast queries.
            valid = args[1][:, : -(1 + self.query_count)].bool()

        def capture_layer(module, args, output):
            states = output[0] if isinstance(output, tuple) else output
            values = self._pool(states, valid)
            pooled.append(torch.where(valid.any(1, keepdim=True), values, 0))

        with ExitStack() as hooks:
            hooks.enter_context(encoder.register_forward_pre_hook(capture_mask))
            for block in encoder.block:
                hooks.enter_context(block.register_forward_hook(capture_layer))
            for start in range(0, len(rows), 64):
                inputs = torch.from_numpy(resize_channels(rows[start : start + 64])).to(self.device)
                pooled.clear()
                with torch.autocast(self.device.type, dtype=torch.bfloat16):
                    self.model(inputs, num_output_patches=self.query_count, use_constant_series_fallback=False)
                features[start : start + len(inputs)] = torch.cat(pooled, dim=1).cpu().numpy()
        return features.reshape(n, channels * self.width_per_channel)
