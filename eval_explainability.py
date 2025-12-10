
import os
import argparse
import torch
import torch.nn.functional as F

from config import CONFIG
from data_preproc.dataset_adni_oasis import MRIVolumeDataset
from data_preproc.utils_io import ensure_dir
from models.proto_net import ProtoNet3D
from utils.visualization import save_slice_grid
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


def simple_noise_curve(model, x, y, num_steps=6):
    device = next(model.parameters()).device
    model.eval()

    x = x.unsqueeze(0).to(device)
    y = y.to(device)

    with torch.no_grad():
        logits, _ = model(x)
        base_prob = F.softmax(logits, dim=1)[0, y.item()].item()

    probs = [base_prob]
    noisy = x.clone()
    for step in range(1, num_steps + 1):
        scale = 0.05 * step
        noise = scale * torch.randn_like(noisy)
        with torch.no_grad():
            logits_n, _ = model(noisy + noise)
            p = F.softmax(logits_n, dim=1)[0, y.item()].item()
        probs.append(p)
    return base_prob, probs


def main(cfg, checkpoint_path):
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    set_seed(cfg.get("seed", 42))

    out_dir = os.path.join(cfg["output_root"], cfg["experiment_name"], "explain")
    ensure_dir(out_dir)

    model = load_model(checkpoint_path, cfg, device)

    val_root = os.path.join(cfg["data_dir"], "val")
    ds = MRIVolumeDataset(val_root, class_names=cfg["classes"])
    if len(ds) == 0:
        print("No validation data found; nothing to evaluate.")
        return

    x, y = ds[0]
    save_slice_grid(x, os.path.join(out_dir, "sample_volume.png"))

    base_prob, curve = simple_noise_curve(model, x, y)
    print("Base probability:", base_prob)
    print("Noise sensitivity curve:", curve)

    info = model.get_prototype_info()
    torch.save(info, os.path.join(out_dir, "prototype_vectors.pt"))
    print("Saved prototype vectors to:", out_dir)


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
