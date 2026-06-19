"""
Fairness dataset loaders — matches NIFTY utils.py exactly.

Required folder structure (copy from cloned nifty repo):
    datasets/german/german.csv   + german_edges.txt
    datasets/bail/bail.csv       + bail_edges.txt
    datasets/credit/credit.csv   + credit_edges.csv

Copy command:
    Windows:  xcopy nifty\\dataset\\* datasets\\ /E /I
    Linux:    cp -r nifty/dataset/* datasets/
"""

import os, torch, random
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import distance_matrix as scipy_dist


def _build_relationship(x, thresh=0.25):
    df = pd.DataFrame(1 / (1 + scipy_dist(x.T.T, x.T.T)),
                      columns=x.T.columns, index=x.T.columns).to_numpy()
    idx_map = []
    for ind in range(df.shape[0]):
        max_sim = np.sort(df[ind, :])[-2]
        neig_id = np.where(df[ind, :] > thresh * max_sim)[0]
        random.seed(912); random.shuffle(neig_id)
        for neig in neig_id:
            if neig != ind:
                idx_map.append([ind, neig])
    return np.array(idx_map)


def _build_adj(edges_unordered, n):
    idx_map = {j: i for i, j in enumerate(np.arange(n))}
    edges   = np.array(list(map(idx_map.get, edges_unordered.flatten())),
                       dtype=int).reshape(edges_unordered.shape)
    adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])),
                        shape=(n, n), dtype=np.float32)
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    return torch.FloatTensor(adj.toarray())


def _split(labels, seed=20, label_number=1000):
    random.seed(seed)
    l0 = np.where(labels == 0)[0]; random.shuffle(l0)
    l1 = np.where(labels == 1)[0]; random.shuffle(l1)
    h  = label_number // 2
    tr = np.append(l0[:min(int(0.5*len(l0)), h)], l1[:min(int(0.5*len(l1)), h)])
    va = np.append(l0[int(0.5*len(l0)):int(0.75*len(l0))],
                   l1[int(0.5*len(l1)):int(0.75*len(l1))])
    te = np.append(l0[int(0.75*len(l0)):], l1[int(0.75*len(l1)):])
    return torch.LongTensor(tr), torch.LongTensor(va), torch.LongTensor(te)


def _check(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\nMissing: {path}\n"
            f"Copy from cloned nifty repo:\n"
            f"  Windows: xcopy nifty\\dataset\\* datasets\\ /E /I\n"
            f"  Linux:   cp -r nifty/dataset/* datasets/\n"
            f"Expected: datasets/{name}/{name}.csv"
        )


def load_german(data_dir='datasets'):
    path = os.path.join(data_dir, 'german')
    _check(os.path.join(path, 'german.csv'), 'german')
    df = pd.read_csv(os.path.join(path, 'german.csv'))
    header = [c for c in df.columns
              if c not in ['GoodCustomer', 'OtherLoansAtStore', 'PurposeOfLoan']]
    df['Gender'] = (df['Gender'] == 'Female').astype(int)
    edge_file = os.path.join(path, 'german_edges.txt')
    if os.path.exists(edge_file):
        edges = np.genfromtxt(edge_file).astype('int')
    else:
        print("  Building german edges (first run, takes a moment)...")
        edges = _build_relationship(df[header], thresh=0.8)
        np.savetxt(edge_file, edges)
    labels = df['GoodCustomer'].values.copy()
    labels[labels == -1] = 0
    adj      = _build_adj(edges, len(labels))
    features = torch.FloatTensor(sp.csr_matrix(df[header], dtype=np.float32).toarray())
    labels   = torch.LongTensor(labels)
    sens     = torch.LongTensor(df['Gender'].values.astype(int))
    tr, va, te = _split(labels.numpy())
    return adj, features, labels, sens, tr, va, te


def load_bail(data_dir='datasets'):
    path = os.path.join(data_dir, 'bail')
    _check(os.path.join(path, 'bail.csv'), 'bail')
    df = pd.read_csv(os.path.join(path, 'bail.csv'))
    header = [c for c in df.columns if c != 'RECID']
    edge_file = os.path.join(path, 'bail_edges.txt')
    if os.path.exists(edge_file):
        edges = np.genfromtxt(edge_file).astype('int')
    else:
        print("  Building bail edges (first run, takes a moment)...")
        edges = _build_relationship(df[header], thresh=0.6)
        np.savetxt(edge_file, edges)
    labels   = df['RECID'].values
    adj      = _build_adj(edges, len(labels))
    features = torch.FloatTensor(sp.csr_matrix(df[header], dtype=np.float32).toarray())
    labels   = torch.LongTensor(labels)
    sens     = torch.LongTensor(df['WHITE'].values.astype(int))
    tr, va, te = _split(labels.numpy())
    return adj, features, labels, sens, tr, va, te


def load_credit(data_dir='datasets'):
    path = os.path.join(data_dir, 'credit')
    _check(os.path.join(path, 'credit.csv'), 'credit')
    df = pd.read_csv(os.path.join(path, 'credit.csv'))
    header = [c for c in df.columns
              if c not in ['NoDefaultNextMonth', 'Single']]
    edge_file = os.path.join(path, 'credit_edges.csv')
    if os.path.exists(edge_file):
        edges = np.genfromtxt(edge_file).astype('int')
    else:
        print("  Building credit edges (first run, very slow for 30k nodes)...")
        edges = _build_relationship(df[header], thresh=0.7)
        np.savetxt(edge_file, edges)
    labels   = df['NoDefaultNextMonth'].values
    adj      = _build_adj(edges, len(labels))
    features = torch.FloatTensor(sp.csr_matrix(df[header], dtype=np.float32).toarray())
    labels   = torch.LongTensor(labels)
    sens     = torch.LongTensor((df['Age'].values >= 25).astype(int))
    tr, va, te = _split(labels.numpy())
    return adj, features, labels, sens, tr, va, te


def load_fairness_dataset(dataset, data_dir='datasets'):
    loaders = {'german': load_german, 'bail': load_bail, 'credit': load_credit}
    if dataset not in loaders:
        raise ValueError(f"Unknown: {dataset}. Choose from: {list(loaders)}")
    print(f"\nLoading {dataset}...")
    adj, features, labels, sens, tr, va, te = loaders[dataset](data_dir)
    print(f"  n={features.shape[0]} | d={features.shape[1]} | "
          f"train={len(tr)} | val={len(va)} | test={len(te)}")
    return adj, features, labels, sens, tr, va, te
