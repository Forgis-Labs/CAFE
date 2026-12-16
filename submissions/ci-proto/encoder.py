"""ci-proto as a frozen single-pass CAFE encoder.

How each recording is prepared (one fixed rule for every dataset):
- 32 zero-valued samples are placed before every channel. ci-proto standardises each channel over its own window, so
  without a reference two windows that differ only in level look the same to it; the fixed zero segment keeps the
  level of the window, relative to its own variability, visible in the hidden states.
- Every sample is then repeated twice (sample and hold), so each 32-sample patch covers 16 recorded samples and 0/1
  channels stay exactly 0/1.

How the model is run:
- Single forward pass with all channels of a recording encoded together.

Features per channel (768 values), all from the model's hidden states in that pass:
  640  context mean: hidden states averaged over context patches and over blocks 4 and 8 of 16
       (quarter and middle depth)
   64  last patch, block 8: hidden state of the last context patch after block 8, multiplied by a fixed seeded random
       640 x 64 matrix
   64  last patch, final: the same patch after the final block norm, multiplied by the same matrix

The readout was selected once on the validation split.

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
ZERO_PREFIX, REPEAT = 32, 2
TOKEN_BUDGET = 1 << 18          # rows x patches per forward


class CIProto(cafe.Encoder):
    name = "ci-proto"
    max_len = 16384 // REPEAT - ZERO_PREFIX   # 8,160 samples fill the model's 16,384-step context after both rules
    width_per_channel = 640 + 2 * LAST_DIM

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
        self._h: dict = {}
        for b in BLOCKS:
            self.model.stack[b - 1].register_forward_hook(lambda m, i, o, b=b: self._h.__setitem__(b, o))
        self.model.stack_out_norm.register_forward_hook(lambda m, i, o: self._h.__setitem__("out", o))

    @torch.no_grad()
    def _forward(self, x: torch.Tensor, c: int) -> torch.Tensor:
        x = torch.cat([x.new_zeros(x.shape[0], ZERO_PREFIX), x], -1).repeat_interleave(REPEAT, dim=-1)
        m, P, fl = x.shape[0] // c, self.patch, self.future
        xin = torch.cat([x, x.new_full((x.shape[0], fl), float("nan"))], -1)
        batch = {
            "x": xin,
            "group_vector": torch.arange(m, device=x.device).repeat_interleave(c),
            "target_mask": torch.ones(x.shape[0], dtype=torch.bool, device=x.device),
        }
        self._h = {}
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            _ = self.model(batch)                                  # every position reaches the final norm
        hs = {k: v.float() for k, v in self._h.items()}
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
        last_out = hs["out"][:, n_ctx - 1] @ self.R
        out = torch.cat([ctx, last_h, last_out], dim=1)
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).float()

    def embed(self, x: np.ndarray) -> np.ndarray:
        n, c, t = x.shape
        patches = -(-(t * REPEAT + self.future) // self.patch)
        per = max(1, TOKEN_BUDGET // (c * patches))               # recordings per forward
        out = np.empty((n, c * self.width_per_channel), np.float32)
        xt = torch.from_numpy(np.ascontiguousarray(x, np.float32))
        for i in range(0, n, per):
            part = xt[i:i + per].to(self.device, non_blocking=True)
            mm = part.shape[0]
            out[i:i + mm] = self._forward(part.reshape(mm * c, t), c).reshape(mm, -1).cpu().numpy()
        return out
