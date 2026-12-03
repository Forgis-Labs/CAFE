"""A template for your own encoder. It runs as is with a small untrained stand-in model: replace load_model() with yours."""
import warnings

import numpy as np
import torch

import cafe


def load_model() -> torch.nn.Module:
    """Return your frozen model, e.g. torch.load(...) or YourModel.from_pretrained(...)."""
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Conv1d(1, 32, 16, stride=8), torch.nn.GELU(), torch.nn.AdaptiveAvgPool1d(1))


class MyEncoder(cafe.Encoder):
    name = "my-model"
    max_len = 512                # longer recordings arrive as their most recent 512 samples

    def __init__(self):
        self.model = load_model().eval()

    @torch.no_grad()
    def embed(self, x):          # float32 [n, channels, time] -> float32 [n, d]
        n, c, t = x.shape        # the stand-in embeds each channel separately: d = 32 * channels
        with warnings.catch_warnings():   # standardise each channel: raw values can overflow float16 storage
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN channels
            x = (x - np.nanmean(x, 2, keepdims=True)) / (np.nanstd(x, 2, keepdims=True) + 1e-6)
        x = torch.from_numpy(np.nan_to_num(x).astype(np.float32)).reshape(n * c, 1, t)
        return self.model(x).reshape(n, -1).numpy()
