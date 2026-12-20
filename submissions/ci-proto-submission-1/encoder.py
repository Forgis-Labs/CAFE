"""ci-proto as a frozen single-pass CAFE encoder.

How the model is run:
- Single forward pass with all channels of a recording encoded together.

Features per channel (704 values):
  640  context mean: hidden states averaged over observed context patches and over blocks 4 and 8 of 16
       (quarter and middle depth)
   64  last patch: hidden state of the last observed context patch after block 8, multiplied by a fixed
       seeded random 640 x 64 matrix

Weights: ContinuousIntelligence/ci-proto on Hugging Face at a pinned revision, loaded with the continuousintelligence
package (tested with 0.3.0). Runs under bfloat16 autocast on CUDA. Nothing else is loaded.
"""
from __future__ import annotations

import numpy as np
import torch

import cafe

REPO = "ContinuousIntelligence/ci-proto"
REVISION = "ee3031351a151e3f6febf8c62b53e6ea1008bef6"
BLOCKS = (4, 8)
SEED, LAST_DIM = 20261210, 64
TOKEN_BUDGET = 1 << 15          # rows x patches per forward


class CIProto(cafe.Encoder):
    name = "ci-proto-submission-1"
    max_len = 16384                  # the released model's context
    width_per_channel = 640 + LAST_DIM

    def __init__(self):
        from continuousintelligence import load_model

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load_model(REPO, device=dev, revision=REVISION)._model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        cfg = self.model.config
        self.device = next(self.model.parameters()).device
        self.patch, self.future = cfg.input_patch_size, cfg.future_len
        dim = int(cfg.embedding_dim)
        rng = np.random.default_rng(SEED)
        self.R = torch.from_numpy(
            (rng.standard_normal((dim, LAST_DIM)) / np.sqrt(LAST_DIM)).astype(np.float32)
        ).to(self.device)
        self._h: dict[int, torch.Tensor] = {}
        for b in BLOCKS:
            self.model.stack[b - 1].register_forward_hook(lambda m, i, o, b=b: self._h.__setitem__(b, o))

    @torch.no_grad()
    def _forward(self, x: torch.Tensor, c: int) -> torch.Tensor:
        m, P, fl = x.shape[0] // c, self.patch, self.future
        xin = torch.cat([x, x.new_full((x.shape[0], fl), float("nan"))], -1)
        batch = {
            "x": xin,
            "group_vector": torch.arange(m, device=x.device).repeat_interleave(c),
            "target_mask": torch.ones(x.shape[0], dtype=torch.bool, device=x.device),
        }
        self._h = {}
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            _ = self.model(batch, horizon=1)
        hs = {b: self._h[b].float() for b in BLOCKS}
        self._h = {}
        total = hs[BLOCKS[0]].shape[1]
        pad = total * P - xin.shape[1]
        v = torch.nn.functional.pad(xin, (pad, 0), value=float("nan")).unfold(-1, P, P)
        present = torch.isfinite(v).any(-1)
        n_ctx = int(present.any(0).nonzero().max()) + 1          # through the last patch holding data
        keep = present[:, :n_ctx].float()
        keep = torch.where(keep.sum(1, keepdim=True) > 0, keep, torch.ones_like(keep))
        kk = keep.sum(1, keepdim=True).clamp_min(1.0)
        ctx = torch.stack([(hs[b][:, :n_ctx] * keep[..., None]).sum(1) / kk for b in BLOCKS]).mean(0)
        last_h = hs[BLOCKS[-1]][:, n_ctx - 1] @ self.R
        out = torch.cat([ctx, last_h], dim=1)
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).float()

    def embed(self, x: np.ndarray) -> np.ndarray:
        n, c, t = x.shape
        patches = -(-(t + self.future) // self.patch)
        per = max(1, TOKEN_BUDGET // (c * patches))               # recordings per forward
        out = np.empty((n, c * self.width_per_channel), np.float32)
        xt = torch.from_numpy(np.ascontiguousarray(x, np.float32))
        for i in range(0, n, per):
            part = xt[i:i + per].to(self.device, non_blocking=True)
            mm = part.shape[0]
            out[i:i + mm] = self._forward(part.reshape(mm * c, t), c).reshape(mm, -1).cpu().numpy()
        return out
