
import os
import numpy as np
import matplotlib.pyplot as plt
import torch


def save_slice_grid(volume, out_path, num_slices=6, axis=2, cmap="gray"):
    v = volume
    if isinstance(v, torch.Tensor):
        v = v.detach().cpu().numpy()
    if v.ndim == 4:
        v = v[0]

    size = v.shape[axis]
    idxs = np.linspace(0, size - 1, num_slices, dtype=int)

    fig, axes = plt.subplots(1, num_slices, figsize=(2 * num_slices, 2))
    for i, s in enumerate(idxs):
        if axis == 0:
            img = v[s]
        elif axis == 1:
            img = v[:, s, :]
        else:
            img = v[:, :, s]
        axes[i].imshow(img.T, cmap=cmap, origin="lower")
        axes[i].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
