"""
AxiomGNN Stage 1 — Joint Robustness + Fairness Optimization

Objective:
    min_{F, omega}
        ||F-X||²  + Tr(F^T L F) + Tr(X^T L X)     (robustness terms)
      + ||sigma(FF^T) - A_w||²  + ||L - L_tilde||²  (robustness terms)
      + gamma * ||mu_0(F) - mu_1(F)||²              (fairness, if sens given)

Usage:
    # Robustness only (Cora/Citeseer/Pubmed):
    A_star, F, L_star, history = AxiomGNNStage1(n,d).fit(X, A_tilde)

    # Robustness + Fairness (German/Bail/Credit):
    A_star, F, L_star, history = AxiomGNNStage1(n,d).fit(X, A_tilde, sens=sens, gamma=1.0)
"""

import torch
from utils.laplacian_ops import get_edge_pairs_from_adj, build_laplacian, laplacian_transpose, adj_to_omega


class AxiomGNNStage1:

    def __init__(self, n, d, device='cpu', verbose=True):
        self.n, self.d, self.device, self.verbose = n, d, device, verbose

    @torch.no_grad()
    def fit(self, X, A_tilde, sens=None, gamma=1.0,
            T=500, K_F=5, K_w=5, lr_F=0.01, lr_w=0.001,
            clip_grad=10.0, log_every=50):
        """
        Run Stage 1 optimization.

        All gradient computations are closed-form (no autograd needed),
        so we wrap in torch.no_grad() to save memory — especially
        important for large graphs like PubMed (n=19717).

        Memory-optimized: uses in-place operations to minimize peak
        GPU memory for dense n×n matrices.
        """

        n, device = self.n, self.device
        edge_pairs = get_edge_pairs_from_adj(A_tilde)
        E = len(edge_pairs[0])

        # Build L_tilde from A_tilde; discard D_tilde immediately
        D_tilde_diag = A_tilde.sum(dim=1)
        L_tilde = torch.diag(D_tilde_diag) - A_tilde
        del D_tilde_diag  # free n-vector (small but good practice)

        F     = X.clone().detach().to(device)
        omega = adj_to_omega(A_tilde, edge_pairs, device).clamp(min=0.0)

        # build_laplacian returns (L, A, D) — we don't need D during the loop
        L_w, A_w, _D_w = build_laplacian(omega, n, edge_pairs, device)
        del _D_w  # free 1 × n×n matrix (~1.47 GB for PubMed)

        # Precompute for X^T X term in G_L (constant across iterations)
        XXT = X @ X.T

        mode = 'Robustness + Fairness' if sens is not None else 'Robustness only'
        if self.verbose:
            print(f"\n{'='*55}")
            print(f"  AxiomGNN Stage 1 — {mode}")
            print(f"  n={n} | edges={E} | T={T} | K_F={K_F} | K_w={K_w}")
            print(f"  device={device}")
            if sens is not None:
                print(f"  gamma={gamma} | S=0:{(sens==0).sum().item()} | S=1:{(sens==1).sum().item()}")
            print(f"{'='*55}")

        # Pre-compute sens masks once (avoids repeated boolean indexing)
        if sens is not None and gamma > 0:
            idx0 = (sens == 0).to(device)
            idx1 = (sens == 1).to(device)
            n0   = idx0.sum().float().clamp(min=1)
            n1   = idx1.sum().float().clamp(min=1)

        history = []

        for t in range(T):

            # ---- F update (robustness + fairness gradient together) ----
            for _ in range(K_F):
                # Memory-optimized: use in-place ops to avoid extra n×n allocations
                # Step 1: FFt = F @ F.T (allocates 1 n×n matrix)
                FFt = F @ F.T

                # Step 2: in-place sigmoid — FFt is now sigma(FF^T)
                FFt.sigmoid_()
                # FFt = sigma(FF^T), no new allocation

                # Step 3: E_adj = sigma(FF^T) - A_w (allocates 1 n×n matrix)
                E_adj = FFt - A_w

                # Step 4: Compute sigma_prime * E_adj in-place
                # sigma_prime = sig * (1 - sig)
                # We need: (sigma_prime * E_adj) @ F = (sig * (1-sig) * E_adj) @ F
                # Do it in-place on E_adj to avoid allocating sigma_prime:
                E_adj.mul_(FFt)         # E_adj = sig * (sig - A_w)
                FFt.neg_().add_(1)      # FFt = 1 - sig (in-place, reuses same memory)
                E_adj.mul_(FFt)         # E_adj = sig * (1-sig) * (sig - A_w)
                del FFt                 # free 1 n×n matrix

                # Step 5: Compute full gradient
                grad_F = 2*(F - X) + 2*(L_w @ F) + 4*(E_adj @ F)
                del E_adj               # free 1 n×n matrix

                if sens is not None and gamma > 0:
                    diff = F[idx0].mean(0) - F[idx1].mean(0)
                    gf   = torch.zeros_like(F)
                    gf[idx0] =  (2*gamma/n0) * diff
                    gf[idx1] = -(2*gamma/n1) * diff
                    grad_F   = grad_F + gf
                    del gf, diff

                gnorm = torch.norm(grad_F)
                if gnorm > clip_grad: grad_F = grad_F * clip_grad / gnorm
                F = F - lr_F * grad_F
                del grad_F

            # ---- omega update ----
            for _ in range(K_w):
                # Memory-optimized: compute G_L with minimal temporaries
                FFt = F @ F.T
                FFt.sigmoid_()          # FFt = sigma(FF^T), in-place

                # G_L = FF^T + XXT + 2*(L_w - L_tilde) + 2*(sigma(FF^T) - A_w)
                # Build G_L reusing FFt buffer:
                # First: FFt currently = sigma(FF^T)
                # We need: FFt_original + sigma_term
                # Recompute FF^T for the first term:
                G_L = F @ F.T           # allocate 1 n×n: G_L = FF^T
                G_L.add_(XXT)           # G_L += XXT (in-place)
                G_L.add_(L_w, alpha=2)  # G_L += 2*L_w (in-place)
                G_L.add_(L_tilde, alpha=-2)  # G_L -= 2*L_tilde (in-place)
                G_L.add_(FFt, alpha=2)  # G_L += 2*sigma(FF^T) (in-place)
                G_L.add_(A_w, alpha=-2) # G_L -= 2*A_w (in-place)
                del FFt                 # free sigma buffer

                grad_w = laplacian_transpose(G_L, edge_pairs, device)
                del G_L

                gnorm  = torch.norm(grad_w)
                if gnorm > clip_grad: grad_w = grad_w * clip_grad / gnorm
                omega  = (omega - lr_w * grad_w).clamp(min=0.0)
                del grad_w

                L_w, A_w, _D_w = build_laplacian(omega, n, edge_pairs, device)
                del _D_w  # don't keep D_w

            if self.verbose and (t == 0 or (t+1) % log_every == 0):
                l1 = torch.norm(F - X, 'fro').item() ** 2
                l5 = torch.norm(L_w - L_tilde, 'fro').item() ** 2
                lf = 0.0
                if sens is not None:
                    if idx0.sum()>0 and idx1.sum()>0:
                        lf = gamma * torch.norm(F[idx0].mean(0)-F[idx1].mean(0)).item()**2
                active = (omega > 1e-6).sum().item()
                gpu_str = ''
                if device != 'cpu' and torch.cuda.is_available():
                    gpu_str = f' | GPU={torch.cuda.memory_allocated()/1024**2:.0f}MB'
                print(f"  Iter {t+1:4d}/{T} | close={l1:.3f} stab={l5:.3f} "
                      f"fair={lf:.3f} | active_edges={active}/{E}{gpu_str}")
                history.append((t+1, l1+l5+lf))

        L_star, A_star, _ = build_laplacian(omega, n, edge_pairs, device)
        if self.verbose:
            print(f"  Done. Active edges: {(omega>1e-6).sum().item()}/{E}")
        return A_star.detach(), F.detach(), L_star.detach(), history
