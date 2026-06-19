import torch, torch.nn as nn, torch.nn.functional as F
from utils.data_utils import normalize_adj
from utils.fairness_metrics import evaluate_all, print_metrics
from sklearn.metrics import roc_auc_score


def sinkhorn_divergence(z0, z1, eps=0.1, max_iter=50):
    """
    Sinkhorn divergence between two embedding sets (differentiable OT fairness).

    SD(p, q) = OT_eps(p, q) - 0.5 * OT_eps(p, p) - 0.5 * OT_eps(q, q)

    Uses Sinkhorn-Knopp iterations:
        u^(t+1) = mu / (K @ v^(t))
        v^(t+1) = nu / (K^T @ u^(t+1))
    where K_ij = exp(-C_ij / eps).

    Args:
        z0: embeddings of group 0, shape (n0, d)
        z1: embeddings of group 1, shape (n1, d)
        eps: entropic regularization strength
        max_iter: number of Sinkhorn-Knopp iterations
    Returns:
        Scalar Sinkhorn divergence (non-negative, zero iff distributions match)
    """
    def cost_matrix(a, b):
        """Squared Euclidean pairwise distance."""
        return torch.cdist(a, b, p=2).pow(2)

    def sinkhorn_cost(C, eps, max_iter):
        """Entropy-regularized OT cost via Sinkhorn-Knopp."""
        n, m = C.shape
        mu = torch.ones(n, device=C.device, dtype=C.dtype) / n
        nu = torch.ones(m, device=C.device, dtype=C.dtype) / m
        K  = torch.exp(-C / eps)

        u = torch.ones(n, device=C.device, dtype=C.dtype)
        v = torch.ones(m, device=C.device, dtype=C.dtype)

        for _ in range(max_iter):
            u = mu / (K @ v + 1e-8)
            v = nu / (K.T @ u + 1e-8)

        # Transport cost: sum_ij  u_i K_ij v_j C_ij
        return (u[:, None] * K * v[None, :] * C).sum()

    C01 = cost_matrix(z0, z1)
    C00 = cost_matrix(z0, z0)
    C11 = cost_matrix(z1, z1)

    return (sinkhorn_cost(C01, eps, max_iter)
            - 0.5 * sinkhorn_cost(C00, eps, max_iter)
            - 0.5 * sinkhorn_cost(C11, eps, max_iter))


class FairGCN(nn.Module):
    def __init__(self, in_features, hidden=16, dropout=0.5):
        super().__init__()
        self.w1 = nn.Parameter(torch.FloatTensor(in_features, hidden))
        self.bn = nn.BatchNorm1d(hidden)
        self.w2 = nn.Parameter(torch.FloatTensor(hidden, 1))
        self.dropout = dropout
        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)

    def forward(self, x, adj_norm):
        h = self.bn(F.relu(adj_norm @ x @ self.w1))
        h = F.dropout(h, self.dropout, self.training)
        return (adj_norm @ h @ self.w2).squeeze(-1)

    def get_embeddings(self, x, adj_norm):
        """Return hidden-layer embeddings for Sinkhorn divergence."""
        h = self.bn(F.relu(adj_norm @ x @ self.w1))
        return h


def train_fair_gcn(A_star, features, labels, sens, sens_idx,
                   idx_train, idx_val, idx_test,
                   hidden=16, dropout=0.5, lr=1e-3,
                   weight_decay=1e-5, epochs=1000,
                   gamma=1.0, sinkhorn_eps=0.1, sinkhorn_iter=50,
                   device='cpu', verbose=True):
    """
    Stage 2: Fair GCN training with Sinkhorn divergence.

    Loss = L_CE + gamma * SD(z_group0, z_group1)

    where SD is the Sinkhorn divergence between hidden embeddings
    of the two sensitive groups (Algorithm 2 in the report).
    """
    A_norm  = normalize_adj(A_star, device)
    model   = FairGCN(features.shape[1], hidden, dropout).to(device)
    opt     = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    labf    = labels.float().to(device)
    sens_d  = sens.to(device)
    idx0    = (sens_d == 0)
    idx1    = (sens_d == 1)
    best_auc, best_state = 0.0, None

    if verbose:
        print(f"\nStage 2: FairGCN + Sinkhorn | epochs={epochs} "
              f"hidden={hidden} gamma={gamma} eps={sinkhorn_eps}")

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(features, A_norm)
        loss_ce = F.binary_cross_entropy_with_logits(out[idx_train], labf[idx_train])

        # ---------- Sinkhorn divergence fairness regulariser ----------
        embeddings = model.get_embeddings(features, A_norm)
        z0 = embeddings[idx0]
        z1 = embeddings[idx1]
        loss_fair = sinkhorn_divergence(z0, z1,
                                        eps=sinkhorn_eps,
                                        max_iter=sinkhorn_iter)

        loss = loss_ce + gamma * loss_fair
        loss.backward()
        opt.step()

        # ---------- validation ----------
        if ep % 100 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(features, A_norm)[idx_val]).cpu().numpy()
            try:    auc = roc_auc_score(labels[idx_val].cpu().numpy(), vp)
            except: auc = 0.0
            if auc > best_auc:
                best_auc   = auc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if verbose:
                print(f"  Ep {ep:5d}/{epochs}  loss_ce={loss_ce.item():.4f}  "
                      f"loss_sink={loss_fair.item():.4f}  val_auc={auc:.4f}")

    if best_state:
        model.load_state_dict(best_state)
    metrics = evaluate_all(model, features, A_norm, labels, sens,
                           sens_idx, idx_test, device)
    print_metrics(metrics, dataset='')
    return metrics
