
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG = {
    "experiment_name": "protobrain",
    "data_dir": os.path.join(BASE_DIR, "data"),
    "output_root": os.path.join(BASE_DIR, "runs"),

    "classes": ["CN", "MCI", "AD"],
    "num_prototypes_per_class": 5,

    "input_shape": (1, 128, 128, 128),

    "batch_size": 2,
    "num_workers": 4,
    "max_epochs": 40,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "device": "cuda",

    "log_interval": 20,
    "val_interval": 1,

    "seed": 42,
}
