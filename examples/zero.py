"""ZERO: no encoder, a fixed Gaussian projection of the raw window (the reference row with no learning).

Per channel the window (at most 512 samples) is left-padded with zeros to 512 and multiplied by
R = numpy.random.default_rng(0).standard_normal((512, 256)) / sqrt(256), in float64; channel blocks in input order,
so d = 256 x channels. Long C recordings are resampled to 512 (fixed_length). Features stay float32 because raw-scale
projections exceed the float16 range on some datasets."""
import numpy as np

from cafe import Encoder

L, D_CH = 512, 256


class Zero(Encoder):
    name = "ZERO"
    fixed_length = True
    width_per_channel = D_CH
    store_float16 = False

    def __init__(self):
        self.R = np.random.default_rng(0).standard_normal((L, D_CH)) / np.sqrt(D_CH)

    def embed(self, x):
        n, C, T = x.shape
        xp = np.zeros((n, C, L), np.float64)
        xp[:, :, L - T:] = x
        out = np.empty((n, C * D_CH), np.float32)
        step = max(1, 65536 // max(1, C))
        for i in range(0, n, step):
            z = xp[i:i + step] @ self.R
            out[i:i + step] = z.reshape(len(z), C * D_CH).astype(np.float32)
        return out
