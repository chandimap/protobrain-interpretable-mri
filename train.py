
import os
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam

from config import CONFIG
from data_preproc.dataset_adni_oasis import MRIVolumeDataset
from data_preproc.utils_io import ensure_dir
from models.proto_net import ProtoNet3D
from utils.metrics import compute_accuracy, compute_auc_ovr
from utils.seed import set_seed


def get_dataloaders(cfg):
    classes = cfg["classes"]
    train_root = os.path.join(cfg["data_dir"], "train")
    val_root = os.path.join(cfg["data_dir"], "val")

    train_ds = MRIVolumeDataset(train_root, class_names=classes)
    val_ds = MRIVolumeDataset(val_root, class_names=classes)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )
    return train_loader, val_loader


def evaluate(model, loader, device, cfg):
    model.eval()
    all_logits = []
    all_targets = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits, _ = model(x)
            all_logits.append(logits)
            all_targets.append(y)

    if not all_logits:
        return 0.0, 0.0

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)

    acc = compute_accuracy(logits, targets)
    auc = compute_auc_ovr(logits, targets, num_classes=len(cfg["classes"]))
    return acc, auc


def train(cfg):
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    set_seed(cfg.get("seed", 42))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(cfg["output_root"], cfg["experiment_name"], timestamp)
    ensure_dir(out_dir)

    cfg = dict(cfg)
    cfg["output_dir"] = out_dir

    train_loader, val_loader = get_dataloaders(cfg)

    model = ProtoNet3D(
        num_classes=len(cfg["classes"]),
        num_prototypes_per_class=cfg["num_prototypes_per_class"],
        in_channels=1,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )

    best_val_acc = 0.0
    best_path = os.path.join(out_dir, "best.pt")

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        running_loss = 0.0

        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits, _ = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())

            if step % cfg["log_interval"] == 0:
                print(
                    f"[{epoch:03d}] step {step:04d}/{len(train_loader)} "
                    f"loss={loss.item():.4f}"
                )

        if epoch % cfg["val_interval"] == 0:
            val_acc, val_auc = evaluate(model, val_loader, device, cfg)
            avg_loss = running_loss / max(len(train_loader), 1)
            print(
                f"[{epoch:03d}] train_loss={avg_loss:.4f} "
                f"val_acc={val_acc:.4f} val_auc={val_auc:.4f}"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(
                    {
                        "epoch": epoch,
                        "state_dict": model.state_dict(),
                        "config": cfg,
                    },
                    best_path,
                )
                print(f"  -> Saved best model to {best_path}")

    print(f"Finished. Best val acc={best_val_acc:.4f}")


if __name__ == "__main__":
    train(CONFIG)
