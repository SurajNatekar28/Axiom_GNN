"""
Fairness training — German / Bail / Credit
Joint robustness + fairness in ONE optimization loop.

Usage:
    python train_fairness.py --dataset german
    python train_fairness.py --dataset bail
    python train_fairness.py --dataset credit --gamma 0.5

    # Run all 3 fairness datasets in sequence:
    python train_fairness.py --run_all

Datasets must be at:
    datasets/german/german.csv
    datasets/bail/bail.csv
    datasets/credit/credit.csv
Copy from cloned nifty repo:
    Windows: xcopy nifty\\dataset\\* datasets\\ /E /I
    Linux:   cp -r nifty/dataset/* datasets/
"""
import torch, argparse, os, json, time
from utils.fairness_data import load_fairness_dataset
from utils.fairness_metrics import print_metrics
from models.axiom_gnn import AxiomGNNStage1
from models.fair_gcn import train_fair_gcn

SENS_IDX = {'german': 0, 'bail': 0, 'credit': 0}
DEFAULTS = {
    'german': dict(T=300, K_F=5, K_w=5, lr_F=0.01,  lr_w=0.001),
    'bail':   dict(T=200, K_F=3, K_w=3, lr_F=0.005, lr_w=0.0005),
    'credit': dict(T=200, K_F=3, K_w=3, lr_F=0.005, lr_w=0.0005),
}


def _pick_stage1_device(n, device):
    """Auto-select device for Stage 1 based on graph size vs GPU memory.

    Stage 1 needs ~6 dense n×n float32 matrices concurrently.
    If that exceeds 80% of GPU VRAM, fall back to CPU for Stage 1.
    Stage 2 (GCN) is much lighter and always runs on the user's device.
    """
    if device.type != 'cuda':
        return device
    vram = torch.cuda.get_device_properties(0).total_memory
    # Rough estimate: 6 dense n×n float32 matrices at peak
    stage1_mem = 6 * (n * n * 4)
    if stage1_mem > 0.80 * vram:
        print(f"\n  [!] Stage 1 needs ~{stage1_mem / 1024**3:.1f} GB for dense {n}x{n} matrices")
        print(f"      GPU VRAM = {vram / 1024**3:.1f} GB -> running Stage 1 on CPU")
        print(f"      Stage 2 (FairGCN) will still use GPU")
        return torch.device('cpu')
    return device


def run_single_fairness(dataset, data_dir, device, gamma, sinkhorn_eps,
                        sinkhorn_iter, cfg_overrides, epochs):
    """Run one fairness experiment: Stage1 denoise+fair + Stage2 FairGCN."""
    adj, features, labels, sens, idx_train, idx_val, idx_test = \
        load_fairness_dataset(dataset, data_dir)

    n   = features.shape[0]
    cfg = DEFAULTS[dataset].copy()
    for k, v in cfg_overrides.items():
        if v is not None: cfg[k] = v

    # Stage 1: may need CPU for large graphs (e.g. Credit n=30000)
    s1_device = _pick_stage1_device(n, device)

    adj_s1 = adj.to(s1_device); feat_s1 = features.to(s1_device)
    sens_s1 = sens.to(s1_device)

    t0    = time.time()
    model = AxiomGNNStage1(n, features.shape[1], s1_device)
    A_star, F_embed, L_star, _ = model.fit(
        feat_s1, adj_s1, sens=sens_s1, gamma=gamma, **cfg
    )
    s1_time = time.time() - t0
    print(f"Stage 1: {s1_time:.1f}s  (on {s1_device})")

    # Free Stage 1 intermediates
    del adj_s1, feat_s1, sens_s1, F_embed, L_star, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 2: FairGCN on user's preferred device (GPU if available)
    metrics = train_fair_gcn(
        A_star.to(device), features.to(device), labels.to(device),
        sens.to(device), SENS_IDX[dataset],
        idx_train.to(device), idx_val.to(device), idx_test.to(device),
        epochs=epochs, gamma=gamma,
        sinkhorn_eps=sinkhorn_eps,
        sinkhorn_iter=sinkhorn_iter,
        device=device
    )

    result = {'dataset': dataset, 'gamma': gamma, 'metrics': metrics,
              'stage1_time': round(s1_time, 1), 'device': str(device)}
    path = f'results/{dataset}_fairness_results.json'
    with open(path, 'w') as f:
        json.dump(result, f, indent=2)
    print_metrics(metrics, dataset)
    print(f"Saved: {path}")

    # Free GPU memory between runs
    del adj, features, labels, sens, A_star, F_embed, L_star, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset',  default='german', choices=['german','bail','credit'])
    p.add_argument('--run_all',  action='store_true',
                   help='Run all fairness datasets: german, bail, credit')
    p.add_argument('--data_dir', default='datasets')
    p.add_argument('--device',   default=None,
                   help='cpu or cuda (auto-detects GPU if omitted)')
    p.add_argument('--gamma',    type=float, default=1.0)
    p.add_argument('--sinkhorn_eps',  type=float, default=0.1)
    p.add_argument('--sinkhorn_iter', type=int,   default=50)
    p.add_argument('--T',    type=int,   default=None)
    p.add_argument('--K_F',  type=int,   default=None)
    p.add_argument('--K_w',  type=int,   default=None)
    p.add_argument('--lr_F', type=float, default=None)
    p.add_argument('--lr_w', type=float, default=None)
    p.add_argument('--epochs', type=int, default=1000)
    args = p.parse_args()

    # Auto-detect GPU
    if args.device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    os.makedirs('results', exist_ok=True)

    cfg_overrides = {k: getattr(args, k) for k in ['T','K_F','K_w','lr_F','lr_w']}
    datasets = ['german', 'bail', 'credit'] if args.run_all else [args.dataset]

    for ds in datasets:
        print(f"\n{'#'*60}")
        print(f"#  FAIRNESS: {ds.upper()}")
        print(f"{'#'*60}")
        run_single_fairness(ds, args.data_dir, device, args.gamma,
                            args.sinkhorn_eps, args.sinkhorn_iter,
                            cfg_overrides, args.epochs)


if __name__ == '__main__':
    main()
