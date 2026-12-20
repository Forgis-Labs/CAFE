"""TimeJEPA-EBM as a frozen single-pass CAFE encoder.

How the model is run:
- Each channel of a recording is a row read alone, under the model's own normalisation (robust scale, then RevIN).
- One forward pass of the online encoder (3 transformer blocks of width 128) over patches of 16 samples at stride 8 of
  the most recent 1024 samples, in float32.

Features per channel (512 values), all read from the hidden states of that one pass: the states after block 1, after
block 2 and at the encoder's output (after its final normalisation), each averaged over the patches, then the output
state of the last patch. The readout was chosen once, among single-block and multi-block candidates, on validation
splits made of the training rows of the C and FE tasks; it is the same for every dataset.

Weights: IUseAMouse/TimeJEPA-EBM on Hugging Face at a pinned revision, loaded with the timejepa package
(https://github.com/IUseAMouse/TimeJEPA). Nothing else is loaded.
"""
from __future__ import annotations

import numpy as np
import torch

import cafe

REPO = "IUseAMouse/TimeJEPA-EBM"
REVISION = "d6879bac9dd8e1ea3b9b50d1e251fde9e8878bd6"
SAMPLE_BUDGET = 1 << 20          # rows x samples per forward


class TimeJEPAEBM(cafe.Encoder):
    name = "TimeJEPA-EBM"
    max_len = 1024                   # the released model's context
    width_per_channel = 512

    def __init__(self):
        from timejepa.hub import from_pretrained

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = from_pretrained(REPO, self.device, revision=REVISION)

    @torch.no_grad()
    def embed(self, x: np.ndarray) -> np.ndarray:
        n, c, t = x.shape
        m, out = self.model, []
        rows = torch.from_numpy(np.ascontiguousarray(x, np.float32)).reshape(n * c, t, 1)
        per = max(1, SAMPLE_BUDGET // max(t, 256))
        for i in range(0, n * c, per):
            r = rows[i:i + per].to(self.device)
            r = torch.where(torch.isnan(r), torch.nan_to_num(torch.nanmean(r, 1, keepdim=True)), r)
            m.robust_scaler.fit(r)
            r = m.revin(m.robust_scaler.transform(r), mode="norm")
            _, hidden = m.online_encoder(m.patching(r), return_hidden_states=True)
            out.append(torch.cat([hidden[0].mean(1), hidden[1].mean(1), hidden[-1].mean(1), hidden[-1][:, -1]], -1).float().cpu())
        return torch.nan_to_num(torch.cat(out), nan=0.0, posinf=0.0, neginf=0.0).reshape(n, -1).numpy()
