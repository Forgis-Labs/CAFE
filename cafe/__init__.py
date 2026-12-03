"""CAFE: score a frozen time-series encoder on classification (C), anomaly identification (A) and forecasting events (FE).

    import cafe

    class MyEncoder(cafe.Encoder):
        name = "my-model"
        def embed(self, x):              # float32 [n, channels, time] -> float32 [n, d]
            ...

    python -m cafe score --encoder my_encoder.py:MyEncoder --out runs/

The engine owns the data, the input rule, the heads (C: logistic regression; A: kNN on 256-sample windows; FE: ridge per
lead time, 3 head seeds), the metrics, the chance normalisation and the bootstrap. It writes one cell per dataset: an
array of 10,001 values, the dataset score at index 0 and 10,000 paired bootstrap draws after it."""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import numpy as np

__all__ = ["Encoder", "load_encoder"]


class Encoder:
    """A frozen encoder. The engine calls embed() only and never passes labels.

    name                 the row name; also the output folder
    max_len              recordings longer than 512 samples: None = the whole recording, an integer = the most recent
                         max_len samples; ignored when fixed_length is True
    fixed_length         True: the model reads 512 samples; longer recordings are resampled to 512 by block averaging
    width_per_channel    embedding width per input channel, if known (sets the number of rows per embed() call)
    store_float16        True: features wider than 4,096 columns are stored in float16 before the heads, as for every
                         ranked model; False keeps float32 (for features beyond the float16 range)
    embed(x)             x float32 [n, channels, time] -> float32 [n, d]; d may depend on channels, not on n.
                         Recordings shorter than 512 samples arrive stretched to 512 (linear interpolation); A windows
                         have 256 samples; FE contexts 512."""

    name: str = "encoder"
    max_len: int | None = 512
    fixed_length: bool = False
    width_per_channel: int | None = None
    store_float16: bool = True

    def embed(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, x):
        z = np.asarray(self.embed(np.ascontiguousarray(x, np.float32)))
        if z.ndim != 2 or z.shape[0] != len(x):
            raise ValueError(f"{self.name}: embed() must return [n, d], got {z.shape} for n = {len(x)}")
        return np.ascontiguousarray(z, np.float32)


def load_encoder(spec: str, **kw) -> Encoder:
    """"path/to/file.py:Class", "package.module:Class", or "file.py" with exactly one Encoder class -> an instance."""
    mod, _, cls = spec.rpartition(":") if not spec.endswith(".py") else (spec, ":", "")
    if not mod:
        raise ValueError(f"expected file.py:Class or module:Class, got {spec!r}")
    if mod.endswith(".py"):
        p = Path(mod).resolve()
        s = importlib.util.spec_from_file_location(p.stem, p)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
    else:
        m = importlib.import_module(mod)
    if not cls:
        found = [c for c in vars(m).values()
                 if isinstance(c, type) and issubclass(c, Encoder) and c is not Encoder and c.__module__ == m.__name__]
        if len(found) != 1:
            raise ValueError(f"{spec} defines {len(found)} Encoder classes; name one as {spec}:Class")
        cls = found[0].__name__
    enc = getattr(m, cls)(**kw)
    if not isinstance(enc, Encoder):
        raise TypeError(f"{spec} is not a cafe.Encoder")
    return enc
