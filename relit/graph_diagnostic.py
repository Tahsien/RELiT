"""Cross-view agreement of k-NN similarity graphs: can one view's neighborhoods be recovered from another's?

Usage:
    python graph_diagnostic.py <adni_features.npz> <uci csv dir>
Reports, for each pair of views, the fraction of k-NN edges in view u that are also edges in view v
(chance level k/(n-1)), and the Spearman correlation of dense RBF affinities.
"""
import sys
import numpy as np
from scipy.stats import spearmanr
from relit import knn_rbf_graph
from run_feat import load_adni, load_uci_full


def views_of(X, voc):
    out = []
    for v in np.unique(voc):
        B = X[:, voc == v]
        B = np.where(np.isnan(B), np.nanmedian(B, 0), B)
        out.append(B)
    return out


def summarize(name, Xs, k=10, n_pairs=200000, seed=0):
    n = Xs[0].shape[0]
    rng = np.random.default_rng(seed)
    E = [knn_rbf_graph(X, k) > 0 for X in Xs]
    for e in E:
        np.fill_diagonal(e, False)
    G = [knn_rbf_graph(X, n) for X in Xs]
    iu = np.triu_indices(n, 1)
    pick = rng.choice(len(iu[0]), min(n_pairs, len(iu[0])), replace=False)
    ov, co = [], []
    V = len(Xs)
    for a in range(V):
        for b in range(V):
            if a == b:
                continue
            ov.append((E[a] & E[b]).sum() / E[a].sum())
            if a < b:
                co.append(spearmanr(G[a][iu][pick], G[b][iu][pick]).statistic)
    chance = np.mean([e.sum() / (n * (n - 1)) for e in E])
    print(f"{name}: n={n}, views={V}, chance edge overlap={chance:.3f}, "
          f"edge overlap mean={np.mean(ov):.3f} (range {np.min(ov):.3f}-{np.max(ov):.3f}), "
          f"dense affinity Spearman mean={np.mean(co):.2f} (range {np.min(co):.2f}-{np.max(co):.2f})")


if __name__ == "__main__":
    X, voc, *_ = load_adni(sys.argv[1])
    summarize("ADNI", views_of(X, voc))
    X, voc, *_ = load_uci_full(sys.argv[2])
    summarize("UCI", views_of(X, voc))
