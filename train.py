"""
Robustness training — Cora / Citeseer / Pubmed

Usage:
    python train.py --dataset cora     --ptb_rate 0.05
    python train.py --dataset citeseer --ptb_rate 0.10
    python train.py --dataset pubmed   --ptb_rate 0.05 --T 200

    # Run all 5 perturbation rates in sequence:
    python train.py --dataset cora     --run_all
    python train.py --dataset pubmed   --run_all
"""
import torch, argparse, os, json, time
from utils.data_utils import load_dataset
from models.axiom_gnn import AxiomGNNStage1
from models.gcn import train_gcn

DEFAULTS = {
    'cora':     dict(T=500, K_F=5, K_w=5, lr_F=0.01,  lr_w=0.001),
    'citeseer': dict(T=500, K_F=5, K_w=5, lr_F=0.01,  lr_w=0.001),
    'pubmed':   dict(T=200, K_F=3, K_w=3, lr_F=0.005, lr_w=0.0005),
}

ALL_PTB_RATES = [0.05, 0.10, 0.15, 0.20, 0.25]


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
        print(f"    GPU VRAM = {vram / 1024**3:.1f} GB -> running Stage 1 on CPU")
        print(f"    Stage 2 (GCN) will still use GPU")
        return torch.device('cpu')
    return device


def run_single(dataset, ptb_rate, data_dir, device, cfg_overrides, epochs):
    """Run one experiment: Stage1 denoise + Stage2 GCN."""
    # Load data to CPU first, move to appropriate device per stage
    X, A_tilde, labels, idx_train, idx_val, idx_test, n, num_classes = \
        load_dataset(dataset, ptb_rate, data_dir, torch.device('cpu'))

    cfg = DEFAULTS[dataset].copy()
    for k, v in cfg_overrides.items():
        if v is not None: cfg[k] = v

    # Stage 1: may need CPU for large graphs
    s1_device = _pick_stage1_device(n, device)
    X_s1      = X.to(s1_device)
    A_s1      = A_tilde.to(s1_device)

    t0    = time.time()
    model = AxiomGNNStage1(n, X.shape[1], s1_device)
    A_star, F_out, L_star, _ = model.fit(X_s1, A_s1, **cfg)
    s1_time = time.time() - t0
    print(f"Stage 1: {s1_time:.1f}s  (on {s1_device})")

    # Free Stage 1 intermediates
    del X_s1, A_s1, F_out, L_star, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 2: GCN on user's preferred device (GPU if available)
    test_acc, val_acc = train_gcn(
        A_star.to(device), X.to(device), labels.to(device),
        idx_train.to(device), idx_val.to(device), idx_test.to(device),
        num_classes, epochs=epochs, device=device
    )

    ptb_str = str(int(ptb_rate * 100))
    result  = {'dataset': dataset, 'ptb_rate': ptb_rate,
               'test_acc': round(test_acc, 4), 'val_acc': round(val_acc, 4),
               'stage1_time': round(s1_time, 1),
               'stage1_device': str(s1_device), 'stage2_device': str(device)}
    path = f'results/{dataset}_ptb{ptb_str}_results.json'
    with open(path, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"\nFINAL: {dataset} ptb={ptb_rate} "
          f"Test={test_acc:.2f}%  Val={val_acc:.2f}%")
    print(f"Saved: {path}")

    # Free GPU memory between runs
    del X, A_tilde, labels, A_star
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset',  default='cora', choices=['cora','citeseer','pubmed'])
    p.add_argument('--ptb_rate', type=float, default=0.05)
    p.add_argument('--run_all',  action='store_true',
                   help='Run all perturbation rates: 5,10,15,20,25%%')
    p.add_argument('--data_dir', default='data')
    p.add_argument('--device',   default=None,
                   help='cpu or cuda (auto-detects GPU if omitted)')
    p.add_argument('--T',    type=int,   default=None)
    p.add_argument('--K_F',  type=int,   default=None)
    p.add_argument('--K_w',  type=int,   default=None)
    p.add_argument('--lr_F', type=float, default=None)
    p.add_argument('--lr_w', type=float, default=None)
    p.add_argument('--epochs', type=int, default=200)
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
    rates = ALL_PTB_RATES if args.run_all else [args.ptb_rate]

    all_results = []
    for rate in rates:
        print(f"\n{'#'*60}")
        print(f"#  {args.dataset.upper()} — ptb_rate={rate}")
        print(f"{'#'*60}")
        r = run_single(args.dataset, rate, args.data_dir, device,
                       cfg_overrides, args.epochs)
        all_results.append(r)

    # Summary table
    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print(f"  SUMMARY: {args.dataset.upper()}")
        print(f"{'='*60}")
        print(f"  {'Ptb%':>5s}  {'Val Acc':>8s}  {'Test Acc':>9s}  {'Time':>6s}")
        print(f"  {'-'*35}")
        for r in all_results:
            print(f"  {r['ptb_rate']*100:5.0f}%  {r['val_acc']:8.2f}%  "
                  f"{r['test_acc']:9.2f}%  {r['stage1_time']:5.1f}s")

        # Save combined summary
        path = f'results/{args.dataset}_all_results.json'
        with open(path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  Saved combined: {path}")


if __name__ == '__main__':
    main()
