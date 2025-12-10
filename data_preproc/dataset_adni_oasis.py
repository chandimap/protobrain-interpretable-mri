
import os
import numpy as np
import torch
from torch.utils.data import Dataset


class MRIVolumeDataset(Dataset):
    """Dataset for preprocessed T1 MRI volumes stored as .npy files.

    Expected directory structure:
      root/
        CN/
          sample1.npy
          ...
        MCI/
          ...
        AD/
          ...

    Each .npy: (1, D, H, W) float32 (normalized).
    """

    def __init__(self, root_dir, class_names, transform=None):
        self.root_dir = root_dir
        self.class_names = class_names
        self.transform = transform

        self.samples = []
        for y, cls in enumerate(class_names):
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fname in os.listdir(cls_dir):
                if fname.endswith(".npy"):
                    self.samples.append((os.path.join(cls_dir, fname), y))

        self.samples.sort(key=lambda x: x[0])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        arr = np.load(path).astype("float32")  # (1, D, H, W)
        x = torch.from_numpy(arr)
        if self.transform is not None:
            x = self.transform(x)
        y = torch.tensor(label, dtype=torch.long)
        return x, y
