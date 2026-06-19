import torch
import numpy as np
import scipy.sparse as sp
import os


def load_dataset(dataset, ptb_rate, data_dir='data', device='cpu'):
    """
    Load Cora/Citeseer/Pubmed with attacked adjacency.
    Attacked files must be in data/ named like: cora_meta_adj_0.05.npz
    """
    from deeprobust.graph.data import Dataset
    print(f"Loading {dataset} ptb_rate={ptb_rate}...")
    data = Dataset(root=data_dir, name=dataset, setting='prognn')
    features, labels = data.features, data.labels
    idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test

    # Try all naming variants: 0.05, 0.1, 5, 10 etc.
    ptb_decimal = str(ptb_rate)           # 0.05 -> '0.05', 0.10 -> '0.1'
    ptb_int     = str(int(ptb_rate * 100)) # 0.05 -> '5'
    candidates  = [
        os.path.join(data_dir, f'{dataset}_meta_adj_{ptb_decimal}.npz'),
        os.path.join(data_dir, f'{dataset}_meta_adj_{ptb_decimal}.pt'),
        os.path.join(data_dir, f'{dataset}_meta_adj_{ptb_int}.npz'),
        os.path.join(data_dir, f'{dataset}_meta_adj_{ptb_int}.pt'),
    ]
    A_tilde = None
    for path in candidates:
        if os.path.exists(path):
            print(f"  Attacked adj: {path}")
            A_tilde = torch.tensor(sp.load_npz(path).toarray(), dtype=torch.float32) \
                if path.endswith('.npz') else torch.load(path).float()
            break
    if A_tilde is None:
        raise FileNotFoundError(
            f"No attacked adjacency found for {dataset} ptb={ptb_rate}.\n"
            f"Looked for:\n" + "\n".join(f"  {p}" for p in candidates)
        )

    X = torch.tensor(features.toarray() if sp.issparse(features)
                     else np.array(features), dtype=torch.float32)
    labels    = torch.tensor(labels,    dtype=torch.long)
    idx_train = torch.tensor(idx_train, dtype=torch.long)
    idx_val   = torch.tensor(idx_val,   dtype=torch.long)
    idx_test  = torch.tensor(idx_test,  dtype=torch.long)
    n           = X.shape[0]
    num_classes = int(labels.max().item()) + 1
    print(f"  n={n} | d={X.shape[1]} | classes={num_classes} | "
          f"train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")
    return (X.to(device), A_tilde.to(device), labels.to(device),
            idx_train.to(device), idx_val.to(device), idx_test.to(device),
            n, num_classes)


def normalize_adj(A, device='cpu'):
    """D^{-1/2}(A+I)D^{-1/2}"""
    A_hat      = A + torch.eye(A.shape[0], device=device)
    d          = A_hat.sum(dim=1)
    d_inv_sqrt = torch.pow(d, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    D          = torch.diag(d_inv_sqrt)
    return D @ A_hat @ D
