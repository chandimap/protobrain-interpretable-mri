
import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv3d_backbone import Conv3DBackbone


class ProtoNet3D(nn.Module):
    """Prototype-based 3D CNN for dementia classification."""

    def __init__(self, num_classes, num_prototypes_per_class=5, in_channels=1):
        super().__init__()

        self.num_classes = num_classes
        self.num_prototypes_per_class = num_prototypes_per_class

        self.backbone = Conv3DBackbone(in_channels=in_channels)
        feat_dim = self.backbone.out_channels

        self.num_prototypes = num_classes * num_prototypes_per_class
        self.prototype_vectors = nn.Parameter(
            torch.randn(self.num_prototypes, feat_dim)
        )

        proto_labels = torch.arange(num_classes).repeat_interleave(
            num_prototypes_per_class
        )
        self.register_buffer("prototype_class_idx", proto_labels)

        self.temperature = nn.Parameter(torch.tensor(10.0))

    def forward(self, x):
        feat_map = self.backbone(x)  # (B, C, D, H, W)
        b, c, d, h, w = feat_map.shape

        feat = feat_map.view(b, c, -1).permute(0, 2, 1)  # (B, N, C)
        feat_norm = F.normalize(feat, p=2, dim=-1)
        proto_norm = F.normalize(self.prototype_vectors, p=2, dim=-1)

        sim = torch.matmul(feat_norm, proto_norm.t())  # (B, N, P)
        max_sim, _ = sim.max(dim=1)  # (B, P)

        logits_per_class = []
        for cls in range(self.num_classes):
            mask = (self.prototype_class_idx == cls).float()  # (P,)
            denom = mask.sum() + 1e-6
            cls_score = (max_sim * mask).sum(dim=1) / denom
            logits_per_class.append(cls_score)

        logits = torch.stack(logits_per_class, dim=1)
        logits = self.temperature * logits
        return logits, max_sim

    def get_prototype_info(self):
        return {
            "prototypes": self.prototype_vectors.detach().cpu(),
            "prototype_class_idx": self.prototype_class_idx.detach().cpu(),
        }
