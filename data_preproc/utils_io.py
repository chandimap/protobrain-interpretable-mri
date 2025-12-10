
import os
import numpy as np


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def normalize_volume(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    v = x.astype("float32")
    mean = v.mean()
    std = v.std()
    if std < eps:
        return v - mean
    return (v - mean) / (std + eps)
