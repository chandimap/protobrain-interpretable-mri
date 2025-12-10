
import torch
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score


def compute_accuracy(logits, targets):
    preds = torch.argmax(logits, dim=1).cpu().numpy()
    y = targets.cpu().numpy()
    return float(accuracy_score(y, preds))


def compute_auc_ovr(logits, targets, num_classes):
    y_true = targets.cpu().numpy()
    y_prob = torch.softmax(logits, dim=1).detach().cpu().numpy()
    try:
        auc = roc_auc_score(
            y_true,
            y_prob,
            multi_class="ovr",
            labels=list(range(num_classes)),
        )
    except ValueError:
        auc = np.nan
    return float(auc)
