"""RELiT: reliability-aware low-rank tensor recovery for incomplete multi-view data.

Implements
  * k-NN RBF view graphs (leakage-free: observed graphs use observed subjects only)
  * view-level missingness masks
  * recovery: per-slice shrinkage (original) or t-SVD tensor shrinkage (upgrade)
  * perturbation-derived entry-wise uncertainty
  * split-conformal calibration of the uncertainty into prediction intervals
  * baselines: view-mean fill, consensus fill, per-view low-rank, shared deterministic
"""
import numpy as np
from scipy.spatial.distance import cdist


# --------------------------------------------------------------------------- graphs
def knn_rbf_graph(X, k=10):
    """Standardize X, build symmetric k-NN RBF graph with median squared k-NN distance scale."""
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    n = X.shape[0]
    D2 = cdist(X, X, "sqeuclidean")
    np.fill_diagonal(D2, np.inf)
    k = min(k, n - 1)
    nn = np.argsort(D2, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    d2 = D2[rows, nn.ravel()]
    scale = np.median(d2) if np.median(d2) > 0 else 1.0
    W = np.zeros((n, n))
    W[rows, nn.ravel()] = np.exp(-d2 / scale)
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 1.0)
    return W


def build_graphs(Xs, mask, k=10, leakage_free=True):
    """Return (A_true, A_obs): ground-truth graphs from complete data, observed graphs.

    A_obs[v] is defined on observed pairs only. With leakage_free=True it is built from the
    observed subjects of view v alone, so masked subjects cannot influence observed entries.
    """
    n, V = mask.shape
    A_true = np.stack([knn_rbf_graph(X, k) for X in Xs], axis=2)
    A_obs = np.zeros_like(A_true)
    for v in range(V):
        o = np.where(mask[:, v])[0]
        if leakage_free:
            sub = knn_rbf_graph(Xs[v][o], k)
            A_obs[np.ix_(o, o, [v])] = sub[:, :, None]
        else:
            A_obs[np.ix_(o, o, [v])] = A_true[np.ix_(o, o, [v])]
    return A_true, A_obs


def make_mask(n, V, rate, seed):
    """View-level Bernoulli missingness; samples losing every view get one view restored."""
    rng = np.random.default_rng(seed)
    m = rng.random((n, V)) >= rate
    for i in np.where(~m.any(1))[0]:
        m[i, rng.integers(V)] = True
    return m


def pair_masks(mask):
    return np.stack([np.outer(mask[:, v], mask[:, v]) for v in range(mask.shape[1])], axis=2).astype(float)


# --------------------------------------------------------------------------- recovery
def _shrink(s, rank, lam_c=0.01, del_c=0.01):
    s = s.copy()
    s[rank:] = 0.0
    smax = s[0] if s[0] > 0 else 1.0
    lam, dl = lam_c * smax**2, del_c * smax
    return np.maximum(s - lam / (dl + s), 0.0)


def _top_svd(M, rank, oversample=10, n_power=3, seed=0):
    """Randomized truncated SVD (Halko et al.); exact enough for the leading components."""
    rng = np.random.default_rng(seed)
    k = min(rank + oversample, min(M.shape))
    Om = rng.standard_normal((M.shape[1], k))
    if np.iscomplexobj(M):
        Om = Om + 1j * rng.standard_normal((M.shape[1], k))
    Q, _ = np.linalg.qr(M @ Om)
    for _ in range(n_power):
        Q, _ = np.linalg.qr(M.conj().T @ Q)
        Q, _ = np.linalg.qr(M @ Q)
    Ub, s, Vt = np.linalg.svd(Q.conj().T @ M, full_matrices=False)
    return Q @ Ub, s, Vt


def lowrank_slice(B, rank):
    U, s, Vt = _top_svd(B, rank)
    return (U * _shrink(s, rank)) @ Vt


def lowrank_tsvd(T, rank):
    """t-SVD shrinkage: FFT along the view mode, shrink each Fourier slice, inverse FFT."""
    F = np.fft.fft(T, axis=2)
    out = np.empty_like(F)
    for k in range(T.shape[2]):
        U, s, Vt = _top_svd(F[:, :, k], rank)
        out[:, :, k] = (U * _shrink(s, rank)) @ Vt
    return np.real(np.fft.ifft(out, axis=2))


def consensus_init(A_obs, P, eps=1e-8):
    return (P * A_obs).sum(2) / (P.sum(2) + eps)


def recover(A_obs, P, rank=10, beta=0.55, n_iter=2, mode="slice"):
    """Fill missing relations. mode: 'slice' (original), 'tsvd' (tensor upgrade), 'perview' (beta=0)."""
    C = consensus_init(A_obs, P)
    B = P * A_obs + (1 - P) * C[:, :, None]
    for _ in range(n_iter):
        if mode == "tsvd":
            L = lowrank_tsvd(B, rank)
        else:
            L = np.stack([lowrank_slice(B[:, :, v], rank) for v in range(B.shape[2])], axis=2)
        b = 0.0 if mode == "perview" else beta
        CL = L.mean(2, keepdims=True)
        B = P * A_obs + (1 - P) * ((1 - b) * L + b * CL)
        B = 0.5 * (B + B.transpose(1, 0, 2))
    return B


def recover_with_uncertainty(A_obs, P, T=4, noise=0.04, seed=0, **kw):
    """Repeat recovery under Gaussian perturbation of observed entries; return mean and std."""
    rng = np.random.default_rng(seed)
    obs_vals = A_obs[P > 0]
    sd = noise * obs_vals.std()
    runs = []
    for _ in range(T):
        E = rng.normal(0, sd, A_obs.shape)
        E = 0.5 * (E + E.transpose(1, 0, 2))
        runs.append(recover(A_obs + P * E, P, **kw))
    R = np.stack(runs, 0)
    return R.mean(0), R.std(0), R


# --------------------------------------------------------------------------- baselines
def baseline_view_mean(A_obs, P):
    out = A_obs.copy()
    for v in range(P.shape[2]):
        out[:, :, v] = np.where(P[:, :, v] > 0, A_obs[:, :, v], A_obs[:, :, v][P[:, :, v] > 0].mean())
    return out


def baseline_consensus(A_obs, P):
    C = consensus_init(A_obs, P)
    return P * A_obs + (1 - P) * C[:, :, None]


# --------------------------------------------------------------------------- conformal
def conformal_quantile(scores, alpha):
    m = len(scores)
    q = np.ceil((m + 1) * (1 - alpha)) / m
    return np.quantile(scores, min(q, 1.0), method="higher")


def add_calibration_mask(mask, frac, seed):
    """Hide an extra fraction of observed (subject, view) pairs, never removing a subject's last view."""
    rng = np.random.default_rng(seed + 1000)
    m = mask.copy()
    cand = np.argwhere(mask)
    rng.shuffle(cand)
    target = int(frac * len(cand))
    held = []
    for i, v in cand:
        if len(held) >= target:
            break
        if m[i].sum() > 1:
            m[i, v] = False
            held.append((i, v))
    return m
