import torch
import numpy as np
import scipy.sparse as sp


def get_edge_pairs_from_adj(A):
    """Extract upper-triangle edge pairs from adjacency matrix (sparse support only)."""
    if isinstance(A, torch.Tensor):
        A_np = A.cpu().numpy()
    else:
        A_np = A.toarray() if sp.issparse(A) else A
    rows, cols = np.where(np.triu(A_np, k=1) > 0)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(cols, dtype=torch.long)


def build_laplacian(omega, n, edge_pairs, device='cpu'):
    """Build Laplacian from edge weight vector on sparse edge set."""
    rows, cols = edge_pairs[0].to(device), edge_pairs[1].to(device)
    L = torch.zeros(n, n, device=device, dtype=omega.dtype)
    L[rows, cols] = -omega
    L[cols, rows] = -omega
    degree = torch.zeros(n, device=device, dtype=omega.dtype)
    degree.scatter_add_(0, rows, omega)
    degree.scatter_add_(0, cols, omega)
    idx = torch.arange(n, device=device)
    L[idx, idx] = degree
    D = torch.diag(degree)
    return L, D - L, D


def laplacian_transpose(G, edge_pairs, device='cpu'):
    """Adjoint of Laplacian: maps (n,n) matrix gradient -> (E,) edge gradient."""
    rows, cols = edge_pairs[0].to(device), edge_pairs[1].to(device)
    return G[rows, rows] + G[cols, cols] - 2.0 * G[rows, cols]


def adj_to_omega(A, edge_pairs, device='cpu'):
    """Extract edge weights from adjacency matrix at sparse positions."""
    rows, cols = edge_pairs[0].to(device), edge_pairs[1].to(device)
    return A[rows, cols].abs().clamp(min=0.0)
