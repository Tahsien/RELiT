"""RELiT: REliability-aware Low-rank ImpuTation of incomplete multimodal feature data.

Components
  * block (modality-level) missingness masks: MCAR or diagnosis-dependent (MAR)
  * leakage-free standardization from observed values only
  * low-rank imputation with adaptive singular-value shrinkage (soft-impute style)
  * perturbation-derived instability of each imputed value
  * learned reliability score fitted on deliberately hidden observed modalities
  * modality-conditional (Mondrian) split-conformal prediction intervals
"""
import numpy as np
from relit import _top_svd, _shrink


# --------------------------------------------------------------------------- masks
def block_mask(n, V, rate, seed, mode="mcar", group=None, weights=None):
    """Modality-level missingness. mode 'mar': probability scaled by group weights (mean weight 1)."""
    rng = np.random.default_rng(seed)
    if mode == "mar":
        w = np.array([weights[g] for g in group], float)
        w = w / w.mean()
        p = np.clip(rate * w, 0, 0.95)[:, None]
    else:
        p = rate
    m = rng.random((n, V)) >= p
    for i in np.where(~m.any(1))[0]:
        m[i, rng.integers(V)] = True
    return m


def calibration_blocks(mask, frac, seed):
    """Hide an extra fraction of observed modality blocks, never a subject's last observed one."""
    rng = np.random.default_rng(seed + 1000)
    m = mask.copy()
    cand = np.argwhere(mask)
    rng.shuffle(cand)
    target, done = int(frac * len(cand)), 0
    for i, v in cand:
        if done >= target:
            break
        if m[i].sum() > 1:
            m[i, v] = False
            done += 1
    return m


def entry_mask(block, view_of_col, X):
    return block[:, view_of_col] & ~np.isnan(X)


# --------------------------------------------------------------------------- imputation
def standardize(X, obs):
    Xo = np.where(obs, X, np.nan)
    mu, sd = np.nanmean(Xo, 0), np.nanstd(Xo, 0)
    sd = np.where(sd > 0, sd, 1.0)
    return (np.where(np.isnan(X), 0.0, X) - mu) / sd, mu, sd


def lowrank_impute(Z, obs, rank, n_iter=100, tol=1e-5, seed=0):
    """Iterative low-rank imputation: fill missing entries with a shrunk rank-r SVD fit until convergence."""
    cur = np.where(obs, Z, 0.0)
    for it in range(n_iter):
        U, s, Vt = _top_svd(cur, rank, seed=seed)
        L = (U * _shrink(s, rank)) @ Vt
        new = np.where(obs, Z, L)
        delta = np.linalg.norm((new - cur)[~obs]) / (np.linalg.norm(cur[~obs]) + 1e-12)
        cur = new
        if delta < tol:
            break
    return cur, L


def relit_impute(Z, obs, rank, T=20, noise=0.04, seed=0):
    """Ensemble of low-rank imputations under Gaussian perturbation of observed values.

    Returns mean imputation, instability (SD across runs), and each subject's RMS fit residual
    on its observed values (how well the low-rank model explains that subject).
    """
    rng = np.random.default_rng(seed)
    fills, resid = [], []
    for t in range(T):
        Zp = Z + obs * rng.normal(0, noise, Z.shape)
        filled, L = lowrank_impute(Zp, obs, rank, seed=seed + t)
        fills.append(filled)
        r2 = np.where(obs, (Zp - L) ** 2, 0).sum(1) / np.maximum(obs.sum(1), 1)
        resid.append(np.sqrt(r2))
    F = np.stack(fills, 0)
    return F.mean(0), F.std(0), np.mean(resid, 0)


def relit_deterministic(Z, obs, rank, seed=0):
    return lowrank_impute(Z, obs, rank, seed=seed)[0]


# --------------------------------------------------------------------------- conformal
def conformal_quantile(scores, alpha):
    scores = np.asarray(scores)
    m = len(scores)
    if m == 0:
        return np.inf
    k = int(np.ceil((m + 1) * (1 - alpha)))
    if k > m:
        return np.inf
    return np.sort(scores)[k - 1]


def mondrian_intervals(pred_t, scale_t, grp_t, res_c, scale_c, grp_c, alpha, gamma):
    """Normalized split-conformal intervals with a separate quantile for each group (modality)."""
    lo, hi = np.empty_like(pred_t), np.empty_like(pred_t)
    for g in np.unique(grp_t):
        q = conformal_quantile(np.abs(res_c[grp_c == g]) / (scale_c[grp_c == g] + gamma), alpha)
        sel = grp_t == g
        lo[sel], hi[sel] = pred_t[sel] - q * (scale_t[sel] + gamma), pred_t[sel] + q * (scale_t[sel] + gamma)
    return lo, hi
