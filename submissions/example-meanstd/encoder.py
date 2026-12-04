"""A minimal encoder: per-channel summary statistics, no learned weights."""
import numpy as np

from cafe import Encoder


class MeanStd(Encoder):
    name = "example-meanstd"
    max_len = 512            # recordings longer than 512 samples arrive as their most recent 512 samples

    def embed(self, x):      # x: float32 [n, channels, time] -> float32 [n, 4 * channels]
        d = np.diff(x, axis=2)
        f = [np.nanmean(x, 2), np.nanstd(x, 2), np.nanmean(np.abs(d), 2), np.nanstd(d, 2)]
        return np.nan_to_num(np.concatenate(f, 1)).astype(np.float32)
