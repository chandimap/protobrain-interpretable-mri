
import os
import argparse
import copy
import torch
import torch.nn as nn

from config import CONFIG
from data_preproc.dataset_adni_oasis import MRIVolumeDataset
from models.proto_net import ProtoNet3D
from utils.metrics import compute_accuracy
from utils.seed import set_seed


def load_model(checkpoint_path, cfg, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = ProtoNet3D(
        num_classes=len(cfg["classes"]),
        num_prototypes_per_class=cfg["num_prototypes_per_class"],
        in_channels=1,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


def eval_model(model, loader, device):
    model.eval()
    logits_all = []
    targets_all = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits, _ = model(x)
            logits_all.append(logits)
            targets_all.append(y)

    if not logits_all:
        return 0.0
    logits = torch.cat(logits_all, dim=0)
    targets = torch.cat(targets_all, dim=0)
    return compute_accuracy(logits, targets)


def randomize_conv_and_linear(model):
    m2 = copy.deepcopy(model)
    for m in m2.modules():
        if isinstance(m, (nn.Conv3d, nn.Linear)):
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    return m2


def main(cfg, checkpoint_path):
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    set_seed(cfg.get("seed", 42))

    val_root = os.path.join(cfg["data_dir"], "val")
    val_ds = MRIVolumeDataset(val_root, class_names=cfg["classes"])
    if len(val_ds) == 0:
        print("No validation data found.")
        return

    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )

    model = load_model(checkpoint_path, cfg, device)
    acc_orig = eval_model(model, val_loader, device)
    print(f"Accuracy (original): {acc_orig:.4f}")

    rand_model = randomize_conv_and_linear(model).to(device)
    acc_rand = eval_model(rand_model, val_loader, device)
    print(f"Accuracy (randomized): {acc_rand:.4f}")

    drop = acc_orig - acc_rand
    print(f"Accuracy drop after randomization: {drop:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained model checkpoint.",
    )
    args = parser.parse_args()
    main(CONFIG, args.checkpoint)
