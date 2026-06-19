import torch
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score


def fair_metric(pred, labels, sens):
    idx0, idx1 = sens == 0, sens == 1
    parity = abs(pred[idx0].mean() - pred[idx1].mean()) if idx0.any() and idx1.any() else 0.0
    y0, y1  = idx0 & (labels == 1), idx1 & (labels == 1)
    equality = abs(pred[y0].mean() - pred[y1].mean()) if y0.any() and y1.any() else 0.0
    return float(parity), float(equality)


def evaluate_all(model, features, adj_norm, labels, sens, sens_idx,
                 idx_test, device, noise_std=1.0, n_trials=5):
    model.eval()
    with torch.no_grad():
        logits = model(features, adj_norm)
    probs = torch.sigmoid(logits[idx_test]).cpu().numpy()
    preds = (probs > 0.5).astype(int)
    test_labels = labels[idx_test].cpu().numpy()
    test_sens   = sens[idx_test].cpu().numpy()

    try:    aucroc = roc_auc_score(test_labels, probs)
    except: aucroc = float('nan')
    f1 = f1_score(test_labels, preds, zero_division=0)
    parity, equality = fair_metric(preds, test_labels, test_sens)

    # Counterfactual fairness
    all_preds = (torch.sigmoid(logits.squeeze()) > 0.5).long()
    cf_feat   = features.clone()
    cf_feat[:, sens_idx] = 1 - cf_feat[:, sens_idx]
    with torch.no_grad():
        cf_preds = (torch.sigmoid(model(cf_feat, adj_norm).squeeze()) > 0.5).long()
    cf = 1.0 - all_preds[idx_test].eq(cf_preds[idx_test]).float().mean().item()

    # Robustness score
    rs_total = 0.0
    for _ in range(n_trials):
        noisy = features + torch.randn_like(features) * noise_std
        with torch.no_grad():
            np_preds = (torch.sigmoid(model(noisy, adj_norm).squeeze()) > 0.5).long()
        rs_total += 1.0 - all_preds[idx_test].eq(np_preds[idx_test]).float().mean().item()
    rs = rs_total / n_trials

    return {'aucroc': round(aucroc, 4), 'f1': round(f1, 4),
            'parity': round(parity, 4), 'equality': round(equality, 4),
            'counterfactual_fairness': round(cf, 4),
            'robustness_score': round(rs, 4)}


def print_metrics(metrics, dataset):
    print(f"\n{'='*50}")
    print(f"  Results: {dataset}")
    print(f"{'='*50}")
    print(f"  AUCROC               : {metrics['aucroc']:.4f}")
    print(f"  F1                   : {metrics['f1']:.4f}")
    print(f"  Parity          (low)  : {metrics['parity']:.4f}")
    print(f"  Equality        (low)  : {metrics['equality']:.4f}")
    print(f"  Counterfactual  (low)  : {metrics['counterfactual_fairness']:.4f}")
    print(f"  Robustness Score(low)  : {metrics['robustness_score']:.4f}")
    print(f"{'='*50}")
