"""
Run ALL experiments — robustness (Cora, CiteSeer, PubMed) + fairness (German, Bail, Credit)

Usage:
    python run_all_experiments.py                  # auto-detect GPU
    python run_all_experiments.py --device cuda     # force GPU
    python run_all_experiments.py --device cpu      # force CPU
    python run_all_experiments.py --skip_pubmed     # skip PubMed (if attacks not generated)
"""
import subprocess, sys, argparse, os, json, time

def run(cmd, label):
    print(f"\n{'#'*70}")
    print(f"#  {label}")
    print(f"#  CMD: {cmd}")
    print(f"{'#'*70}\n")
    t0 = time.time()
    result = subprocess.run(cmd, shell=True)
    elapsed = time.time() - t0
    status = "OK" if result.returncode == 0 else f"FAILED (rc={result.returncode})"
    print(f"\n>>> {label}: {status} ({elapsed:.1f}s)")
    return result.returncode == 0

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default=None)
    p.add_argument('--skip_pubmed', action='store_true')
    args = p.parse_args()

    dev = f"--device {args.device}" if args.device else ""

    results = []

    # ── Robustness experiments ──
    for ds in ['cora', 'citeseer']:
        ok = run(f"python train.py --dataset {ds} --run_all {dev}",
                 f"Robustness: {ds.upper()} (all ptb rates)")
        results.append((f"{ds} robustness", ok))

    if not args.skip_pubmed:
        # Check if PubMed attack files exist
        has_attacks = any(
            os.path.exists(f"data/pubmed_meta_adj_{r}.npz")
            for r in [0.05, 0.1, 0.15, 0.2, 0.25]
        )
        if not has_attacks:
            print("\n⚠ PubMed attack files not found. Generating them first...")
            run(f"python generate_pubmed_attacks.py --all {dev}",
                "Generating PubMed Metattack perturbations")

        ok = run(f"python train.py --dataset pubmed --run_all {dev}",
                 "Robustness: PUBMED (all ptb rates)")
        results.append(("pubmed robustness", ok))

    # ── Fairness experiments ──
    for ds in ['german', 'bail', 'credit']:
        ok = run(f"python train_fairness.py --dataset {ds} {dev}",
                 f"Fairness: {ds.upper()}")
        results.append((f"{ds} fairness", ok))

    # ── Summary ──
    print(f"\n{'='*70}")
    print(f"  ALL EXPERIMENTS COMPLETE")
    print(f"{'='*70}")
    for name, ok in results:
        status = "✓" if ok else "✗"
        print(f"  {status}  {name}")
    print(f"\nResults saved in: results/")

if __name__ == '__main__':
    main()
