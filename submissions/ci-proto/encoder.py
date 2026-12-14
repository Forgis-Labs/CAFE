"""ci-proto as a frozen CAFE encoder.

How the model is run:
- The model is used to forecast the data over the next 320 steps.
- All channels of a recording are forecast together.

Patch phases:
- The model cuts its input into 32-step patches, counted back from the end, so its hidden states depend on where
  the patch boundaries fall.
- The encoder therefore runs the model 4 times, with 0, 8, 16 or 24 NaN steps appended after the recording, and
  averages the hidden states over the 4 runs.

Features per channel (908 values):
  640  context mean: the hidden states averaged over the observed context patches, over blocks 4 and 8 of 16
       (quarter and middle depth) and over the 4 runs
   64  last patch: the hidden state of the last context patch after block 8, averaged over the 4 runs, times a
       fixed random 640 x 64 matrix (seeded)
  164  forecast: the model's 9 quantiles at leads 1, 2, 4, 8, 16, 32, 64, 128 and 320, plus the last observed
       value, in the model's standardised scale (82) and in data units through asinh (82); from the run with no
       extra NaN steps
   40  level codes: sin and cos of asinh(mean, sd, last value, max, min) of the recording, at frequencies
       pi/8 x (1, 2, 4, 8)

Weights: ContinuousIntelligence/ci-proto on Hugging Face at a pinned revision, loaded with the continuousintelligence
package (tested with 0.1.1 and 0.3.0). The model runs under bfloat16 autocast, as the package does when forecasting.
Nothing else is loaded.
"""
from __future__ import annotations

import numpy as np
import torch

import cafe

REPO = "ContinuousIntelligence/ci-proto"
REVISION = "ee3031351a151e3f6febf8c62b53e6ea1008bef6"
LEADS = (1, 2, 4, 8, 16, 32, 64, 128, 320)
SEED, LAST_DIM = 20261210, 64
OCTAVES, SPAN = (0, 1, 2, 3), 8.0
PHASES = (0, 8, 16, 24)
BLOCKS = (4, 8)
TOKEN_BUDGET = 1 << 20          # rows x patches per forward


class CIProto(cafe.Encoder):
    name = "ci-proto"
    max_len = 16384                  # the released model's context
    width_per_channel = 640 + LAST_DIM + 2 * (9 * len(LEADS) + 1) + 2 * len(OCTAVES) * 5

    def __init__(self):
        from continuousintelligence import load_model
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load_model(REPO, device=dev, revision=REVISION)._model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        cfg = self.model.config
        self.device = next(self.model.parameters()).device
        self.patch, self.future = cfg.input_patch_size, cfg.future_len
        self.arcsinh = bool(cfg.scaler_cfg.get("use_arcsinh", False))
        self.binaryaware = bool(cfg.scaler_cfg.get("binaryaware", False))
        self.eps = cfg.scaler_cfg.get("eps", 1e-8)
        dim = cfg.embedding_dim
        rng = np.random.default_rng(SEED)
        self.R = torch.from_numpy((rng.standard_normal((dim, LAST_DIM)) / np.sqrt(LAST_DIM)).astype(np.float32)).to(self.device)
        self._h = {}
        for b in BLOCKS:
            self.model.stack[b - 1].register_forward_hook(lambda m, i, o, b=b: self._h.__setitem__(b, o))

    def _states(self, x, c, phase, horizon):
        """One forward pass with `phase` NaN steps after the recording, then the forecast window: the pooled context
        states (mean over blocks, last patch of the middle block) and the forecast."""
        m, P, fl = x.shape[0] // c, self.patch, self.future
        xin = torch.cat([x, x.new_full((x.shape[0], phase + fl), float("nan"))], -1)
        batch = {"x": xin, "group_vector": torch.arange(m, device=x.device).repeat_interleave(c),
                 "target_mask": torch.ones(x.shape[0], dtype=torch.bool, device=x.device)}
        self._h = {}
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            fc = self.model(batch, horizon=horizon)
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
        return ctx, hs[BLOCKS[-1]][:, n_ctx - 1], fc

    @torch.no_grad()
    def _forward(self, x: torch.Tensor, c: int) -> torch.Tensor:
        fl = self.future
        ctxs, lasts, fc = [], [], None
        for ph in PHASES:
            ctx, last_h, f = self._states(x, c, ph, fl if ph == 0 else 1)
            ctxs.append(ctx)
            lasts.append(last_h)
            if ph == 0:
                fc = f.double()                                      # [rows, 9, 320] data units
        ctx = torch.stack(ctxs).mean(0)
        last_h = torch.stack(lasts).mean(0) @ self.R
        # the model's scaler, as in its forward pass
        wide = x.double()
        loc = torch.nan_to_num(torch.nanmean(wide, -1, keepdim=True), nan=0.0)
        scale = torch.nan_to_num(torch.nanmean((wide - loc) ** 2, -1, keepdim=True).sqrt(), nan=1.0).clamp_min(self.eps)
        binary = torch.zeros_like(loc, dtype=torch.bool)
        if self.binaryaware:
            binary = ((x == 0) | (x == 1) | torch.isnan(x)).all(-1, keepdim=True)
            loc, scale = torch.where(binary, 0.0, loc), torch.where(binary, 1.0, scale)

        def std(y):                                                         # data units -> the model's scale
            z = (y - loc[..., None] if y.ndim == 3 else y - loc) / (scale[..., None] if y.ndim == 3 else scale)
            if not self.arcsinh:
                return z
            b = binary[..., None] if y.ndim == 3 else binary
            return torch.where(b, z, torch.asinh(z))

        q = fc[:, :, [l - 1 for l in LEADS]]                                # [rows, 9, 9] quantile-major
        fin = torch.isfinite(x)
        idx = torch.where(fin, torch.arange(x.shape[1], device=x.device), -1).amax(1).clamp_min(0)
        last = torch.nan_to_num(x.gather(1, idx[:, None]).double(), nan=0.0)
        fcst = torch.cat([std(q).reshape(len(x), -1), std(last), torch.asinh(q).reshape(len(x), -1),
                          torch.asinh(last)], 1)
        # level statistics of the recording, as periodic codes
        xs = torch.where(fin, x, torch.zeros_like(x)).double()
        n = fin.sum(1).clamp_min(1)
        mu = xs.sum(1) / n
        sd = (((xs - mu[:, None]) ** 2) * fin).sum(1).div(n).sqrt()
        mx = torch.where(fin, x, torch.full_like(x, -torch.inf)).amax(1).double()
        mn = torch.where(fin, x, torch.full_like(x, torch.inf)).amin(1).double()
        st = torch.asinh(torch.nan_to_num(torch.stack([mu, sd, last[:, 0], mx, mn], 1), nan=0.0, posinf=0.0, neginf=0.0))
        codes = []
        for k in OCTAVES:
            a = st * (np.pi * 2.0 ** k / SPAN)
            codes += [torch.sin(a), torch.cos(a)]
        out = torch.cat([ctx.double(), last_h.double(), fcst] + codes, 1)
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).float()

    def embed(self, x):
        n, c, t = x.shape
        patches = -(-(t + max(PHASES) + self.future) // self.patch)
        per = max(1, TOKEN_BUDGET // (c * patches))                         # recordings per forward
        out = np.empty((n, c * self.width_per_channel), np.float32)
        xt = torch.from_numpy(np.ascontiguousarray(x, np.float32))
        for i in range(0, n, per):
            part = xt[i:i + per].to(self.device, non_blocking=True)
            mm = part.shape[0]
            out[i:i + mm] = self._forward(part.reshape(mm * c, t), c).reshape(mm, -1).cpu().numpy()
        return out
