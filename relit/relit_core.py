"""RELiT core: masks, pattern-matched cross-fitted calibration, soft-impute, group-conditional intervals.

All arrays are participant x feature. `voc[j]` is the modality of feature j; `groups[i]` the diagnostic
(or other calibration) group of participant i. Block masks are participant x modality (True = observed).
"""
import numpy as np


# ----------------------------------------------------------------------------- masks
def dx_probabilities(groups, rate, weights, cap=0.95):
    """Per-participant initial masking probability for diagnosis-dependent missingness.

    p_i = min(c * w_{g(i)}, cap), with c chosen by bisection so that the mean of p_i over participants
    equals `rate`. This keeps every probability in [0, cap] while matching the nominal initial rate.
    """
    w = np.array([weights[g] for g in groups], float)
    lo, hi = 0.0, 10.0
    for _ in range(100):
        c = (lo + hi) / 2
        if np.minimum(c * w, cap).mean() < rate:
            lo = c
        else:
            hi = c
    return np.minimum(c * w, cap)


def block_mask(n, V, rate, seed, mode="mcar", groups=None, weights=None, real=None):
    """Modality-level missingness mask (True = observed) plus the initial per-participant probability.

    mcar: each block removed with probability `rate`. mar: probability from dx_probabilities.
    real: each participant receives an availability pattern drawn from `real[group]` (list of (pattern, count)).
    In mcar/mar, a participant left with no observed modality has one modality restored at random.
    """
    rng = np.random.default_rng(seed)
    if mode == "real":
        m = np.zeros((n, V), bool)
        for i in range(n):
            pats, cnt = real[groups[i]]
            m[i] = pats[rng.choice(len(pats), p=cnt / cnt.sum())]
        return m, None
    p = dx_probabilities(groups, rate, weights) if mode == "mar" else np.full(n, rate)
    m = rng.random((n, V)) >= p[:, None]
    for i in np.where(~m.any(1))[0]:
        m[i, rng.integers(V)] = True
    return m, p


def random_blocks(mask, frac, seed):
    """Hide a random fraction of observed blocks, never a participant's last observed block (single split)."""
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


def pattern_hide(mask, groups, seed, tries=50):
    """Pattern-matched calibration blocks.

    For each participant with >= 2 observed modalities, the observed-modality pattern of a randomly chosen
    incomplete participant of the same group is drawn; the participant's modalities that this pattern lacks are
    hidden, provided at least one modality is hidden and at least one remains. Up to `tries` draws are made;
    participants without a valid draw contribute no calibration values. Returns the hide matrix (n x V).
    """
    rng = np.random.default_rng(seed + 2000)
    n, V = mask.shape
    incomplete = ~mask.all(1)
    pools = {g: mask[incomplete & (groups == g)] for g in np.unique(groups)}
    allpool = mask[incomplete]
    hide = np.zeros_like(mask)
    for i in np.where(mask.sum(1) >= 2)[0]:
        pool = pools.get(groups[i])
        if pool is None or len(pool) == 0:
            pool = allpool
        if len(pool) == 0:
            continue
        for _ in range(tries):
            pat = pool[rng.integers(len(pool))]
            h, keep = mask[i] & ~pat, mask[i] & pat
            if h.any() and keep.any():
                hide[i] = h
                break
    return hide


def random_hide_eligible(mask, seed, frac_blocks=None):
    """Random (not pattern-matched) calibration blocks: one random observed block per eligible participant."""
    rng = np.random.default_rng(seed + 3000)
    hide = np.zeros_like(mask)
    for i in np.where(mask.sum(1) >= 2)[0]:
        v = rng.choice(np.where(mask[i])[0])
        hide[i, v] = True
    return hide


# ----------------------------------------------------------------------------- standardization
def standardize(X, obs):
    """Centre and scale each feature with the values observed under `obs` only."""
    Xo = np.where(obs, X, np.nan)
    mu, sd = np.nanmean(Xo, 0), np.nanstd(Xo, 0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    sd = np.where((sd > 0) & ~np.isnan(sd), sd, 1.0)
    return (np.where(np.isnan(X), 0.0, X) - mu) / sd, mu, sd


def onehot(groups, levels):
    G = np.column_stack([(groups == g).astype(float) for g in levels])
    return (G - G.mean(0)) / np.where(G.std(0) > 0, G.std(0), 1.0)


# ----------------------------------------------------------------------------- soft-impute
def _svd(A, r):
    n, p = A.shape
    if p <= 64:
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        return U[:, :r], s[:r], Vt[:r]
    C = A.T @ A
    ev, V = np.linalg.eigh(C)
    idx = np.argsort(ev)[::-1][:r]
    s = np.sqrt(np.maximum(ev[idx], 0))
    V = V[:, idx]
    U = (A @ V) / np.where(s > 0, s, 1.0)
    return U, s, V.T


def soft_impute(Z, obs, lam_rel, r, tol=1e-4, max_iter=500, init=None):
    """Soft-impute (Mazumder et al. 2010) from a zero start with lambda = lam_rel * largest singular value.

    Returns the completed matrix and the low-rank factors (W = diag(s) Vt) of the last fit.
    """
    cur = np.where(obs, Z, 0.0)
    lam = lam_rel * _svd(cur, 1)[1][0]
    if init is not None:  # warm start (same convex problem, same solution up to the tolerance)
        cur = np.where(obs, Z, init)
    miss = ~obs
    for _ in range(max_iter):
        U, s, Vt = _svd(cur, r)
        s2 = np.maximum(s - lam, 0)
        L = (U * s2) @ Vt
        new = np.where(obs, Z, L)
        delta = np.linalg.norm((new - cur)[miss]) / (np.linalg.norm(cur[miss]) + 1e-12)
        cur = new
        if delta < tol:
            break
    keep = s2 > 0
    return cur, (Vt[keep], s2[keep] / s[keep])


def fold_in(W, z, o, tol=1e-6, max_iter=500):
    """Out-of-sample soft-impute for one new row: the same fixed-point iteration as soft-impute, with the
    right singular vectors and shrinkage factors of the training fit held fixed."""
    Vt, f = W
    x = np.where(o, z, 0.0)
    if Vt.shape[0] == 0:
        return x
    for _ in range(max_iter):
        proj = ((x @ Vt.T) * f) @ Vt
        new = np.where(o, z, proj)
        if np.linalg.norm(new - x) < tol * (np.linalg.norm(x) + 1e-12):
            x = new
            break
        x = new
    return x


def relit_perturbed(Z, obs, lam_rel, r, T, eps, seed, warm=False):
    """Mean and SD of T soft-impute runs with N(0, eps^2) noise on the observed standardized values,
    and each participant's RMS fit residual on its observed values."""
    rng = np.random.default_rng(seed)
    fills, fitres = [], []
    init = soft_impute(Z, obs, lam_rel, r)[0] if warm else None
    for _ in range(T):
        Zp = Z + obs * rng.normal(0, eps, Z.shape)
        f, W = soft_impute(Zp, obs, lam_rel, r, init=init)
        fills.append(f)
    F = np.stack(fills)
    mean = F.mean(0)
    # fit residual of the mean completion on the observed entries (low-rank reconstruction from last factors)
    U, s, Vt = _svd(mean, r)
    lam = lam_rel * _svd(np.where(obs, Z, 0.0), 1)[1][0]
    L = (U * np.maximum(s - lam, 0)) @ Vt
    fr = np.sqrt(np.where(obs, (Z - L) ** 2, 0).sum(1) / np.maximum(obs.sum(1), 1))
    return mean, F.std(0), fr


# ----------------------------------------------------------------------------- conformal
def conformal_quantile(scores, alpha):
    m = len(scores)
    k = int(np.ceil((m + 1) * (1 - alpha)))
    if m == 0 or k > m:
        return None
    return np.sort(scores)[k - 1]


def group_quantiles(scores, mod, dx, alpha, mods, dxs):
    """Group (modality x dx) quantiles with fallback: dx pooled over modalities, then max group quantile.
    Returns dict (mod, dx) -> (tau, flag) with flag 0 = own group, 1 = dx-pooled, 2 = max fallback."""
    out, own = {}, {}
    for v in mods:
        for g in dxs:
            own[(v, g)] = conformal_quantile(scores[(mod == v) & (dx == g)], alpha)
    pooled = {g: conformal_quantile(scores[dx == g], alpha) for g in dxs}
    vals = [t for t in own.values() if t is not None]
    tmax = max(vals) if vals else np.max(scores)
    for key, t in own.items():
        if t is not None:
            out[key] = (t, 0)
        elif pooled[key[1]] is not None:
            out[key] = (pooled[key[1]], 1)
        else:
            out[key] = (tmax, 2)
    return out


def crossfit_calibration(X, Xtrue_std, mu_f, sd_f, mask, hide, voc, Gcols, lam_rel, r, K, seed, imputer=None):
    """Cross-fitted calibration residuals.

    Participants are split into K folds; in fold k the hidden blocks of that fold's participants are removed
    and imputed from all remaining data (standardized with the values observed under that fold's mask only).
    Residuals are returned in the units of the final standardization (mu_f, sd_f).
    imputer(Z, obs) -> completed Z may replace soft-impute (e.g. MICE ablation).
    Returns arrays (i, j, resid, fold) for all hidden entries with a known true value.
    """
    n = X.shape[0]
    known = ~np.isnan(X)
    rng = np.random.default_rng(seed + 4000)
    fold = rng.permutation(n) % K
    I, J, E, Fd = [], [], [], []
    for k in range(K):
        hk = hide & (fold == k)[:, None]
        if not hk.any():
            continue
        mk = mask & ~hk
        obs = mk[:, voc] & known
        Z, mu, sd = standardize(X, obs)
        if Gcols is not None:
            Zt = np.column_stack([Z, Gcols])
            ot = np.column_stack([obs, np.ones_like(Gcols, bool)])
        else:
            Zt, ot = Z, obs
        if imputer is None:
            comp = soft_impute(Zt, ot, lam_rel, r)[0][:, :X.shape[1]]
        else:
            comp = imputer(Zt, ot)[:, :X.shape[1]]
        orig = comp * sd + mu
        ent = hk[:, voc] & known
        ii, jj = np.where(ent)
        e = (orig[ii, jj] - mu_f[jj]) / sd_f[jj] - Xtrue_std[ii, jj]
        I.append(ii); J.append(jj); E.append(e); Fd.append(np.full(len(ii), k))
    return np.concatenate(I), np.concatenate(J), np.concatenate(E), np.concatenate(Fd)


def feature_scales(J, absE, fold, p, cross=True):
    """Feature-specific error scale: mean absolute residual of the feature.
    For calibration values (cross=True) from the other folds only; returns (scale per calibration value, scale per feature)."""
    full = np.ones(p)
    for j in range(p):
        s = absE[J == j]
        full[j] = s.mean() if len(s) else np.nan
    full = np.where(np.isnan(full), np.nanmean(full), full)
    if not cross:
        return full[J], full
    sc = np.empty(len(J))
    for k in np.unique(fold):
        other = fold != k
        fs = np.array([absE[other & (J == j)].mean() if (other & (J == j)).any() else full[j] for j in range(p)])
        sel = fold == k
        sc[sel] = fs[J[sel]]
    return sc, full
