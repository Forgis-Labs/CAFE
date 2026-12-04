"""A test encoder: per channel, the log magnitude of the first 32 Fourier coefficients plus mean and std."""
import numpy as np

from cafe import Encoder


class FFT(Encoder):
    name = "test-fft"
    max_len = 512
    store_float16 = False        # raw-scale means exceed the float16 range

    def embed(self, x):                          # [n, channels, time] -> [n, 34 * channels]
        x = np.nan_to_num(x)
        f = np.log1p(np.abs(np.fft.rfft(x - x.mean(2, keepdims=True), axis=2))[:, :, 1:33])
        z = np.concatenate([f, x.mean(2, keepdims=True), x.std(2, keepdims=True)], 2)
        return z.reshape(len(x), -1).astype(np.float32)
