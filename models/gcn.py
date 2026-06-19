import torch, torch.nn as nn, torch.nn.functional as F
from utils.data_utils import normalize_adj


class GCN(nn.Module):
    def __init__(self, in_features, hidden, num_classes, dropout=0.5):
        super().__init__()
        self.w1 = nn.Parameter(torch.FloatTensor(in_features, hidden))
        self.w2 = nn.Parameter(torch.FloatTensor(hidden, num_classes))
        self.dropout = dropout
        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)

    def forward(self, x, adj_norm):
        h = F.relu(adj_norm @ x @ self.w1)
        h = F.dropout(h, self.dropout, self.training)
        return adj_norm @ h @ self.w2


def train_gcn(A_star, X, labels, idx_train, idx_val, idx_test,
              num_classes, hidden=64, dropout=0.5, lr=0.01,
              weight_decay=5e-4, epochs=200, device='cpu', verbose=True):
    A_norm = normalize_adj(A_star, device)
    model  = GCN(X.shape[1], hidden, num_classes, dropout).to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val, best_test = 0.0, 0.0

    if verbose:
        print(f"\nStage 2: GCN | epochs={epochs} hidden={hidden}")

    for ep in range(1, epochs+1):
        model.train(); opt.zero_grad()
        out  = model(X, A_norm)
        loss = F.cross_entropy(out[idx_train], labels[idx_train])
        loss.backward(); opt.step()

        model.eval()
        with torch.no_grad(): out = model(X, A_norm)
        pred     = out.argmax(1)
        val_acc  = (pred[idx_val]  == labels[idx_val]).float().mean().item()  * 100
        test_acc = (pred[idx_test] == labels[idx_test]).float().mean().item() * 100
        if val_acc > best_val:
            best_val, best_test = val_acc, test_acc

        if verbose and (ep == 1 or ep % 50 == 0):
            print(f"  Ep {ep:3d}/{epochs} loss={loss.item():.4f} "
                  f"val={val_acc:.2f}% test={test_acc:.2f}%")

    print(f"\n  Best Test Acc: {best_test:.2f}%")
    return best_test, best_val
