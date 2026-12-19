"""Revision experiments for RELiT (single consolidated pipeline; all tables and figures are generated from its outputs).

Usage:
  python run_v6.py --dataset adni --mode mcar --rates 0.1 0.3 --out ../results_private
  python run_v6.py --dataset adni --mode mar  --rates 0.3 0.5 0.7
  python run_v6.py --dataset adni --mode real
  python run_v6.py --dataset adni --mode mcar --nodx
  python run_v6.py --dataset adni --mode mcar --sensitivity --rates 0.5
  python run_v6.py --dataset uci  --mode mcar --rates 0.1

Per setting it writes one row of summary metrics (CSV) and one compressed file of per-value outputs
(coverage, width, flag, participant id) used for participant-level bootstrap intervals.
Outputs derived from ADNI must stay private (ADNI Data Use Agreement).
"""
import argparse, json, os, time, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.exceptions import ConvergenceWarning
from scipy.stats import spearmanr
import relit_core as R

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
SEEDS = [103, 107, 109, 113, 127, 131, 137, 139, 149, 151]
MAR_W = {"CN": 0.5, "MCI": 1.0, "AD": 1.5}
ALPHA = 0.10
GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)
HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------- data
def load_adni(path):
    z = np.load(path, allow_pickle=True)
    views = z["views"].astype(str)
    vn = list(dict.fromkeys(views))
    return dict(X=z["X"].astype(float), voc=np.array([vn.index(v) for v in views]), vnames=vn,
                names=z["names"].astype(str), groups=z["y"].astype(str), ylab=z["conversion"].astype(int),
                task="binary", levels=["CN", "MCI", "AD"])


def load_uci(d):
    files = ["mfeat-fou.csv", "mfeat-fac.csv", "mfeat-kar.csv", "mfeat-pix.csv", "mfeat-zer.csv", "mfeat-mor.csv"]
    raw = [np.genfromtxt(os.path.join(d, f), delimiter=",")[1:] for f in files]
    y = raw[0][:, -1].astype(int)
    blocks = [r[:, :-1] for r in raw]
    X = np.column_stack(blocks)
    voc = np.concatenate([np.full(b.shape[1], i) for i, b in enumerate(blocks)])
    return dict(X=X, voc=voc, vnames=[f[6:9] for f in files], names=np.array([str(j) for j in range(X.shape[1])]),
                groups=y.astype(str), ylab=y, task="multiclass", levels=[str(k) for k in range(10)])


def load_real_patterns(path, V=4):
    t = pd.read_csv(path, dtype={"key": str})
    t = t[t.key != "0000"]
    out = {}
    for g in ["CN", "MCI", "AD"]:
        pats = np.array([[c == "1" for c in k] for k in t.key])
        out[g] = (pats, t[g].values.astype(float))
    return out


# ----------------------------------------------------------------------------- imputers
def mice(Znan, seed, p_large):
    kw = dict(max_iter=10, random_state=seed)
    if p_large:
        kw["n_nearest_features"] = 30
    return IterativeImputer(**kw)


def missforest(seed, p_large):
    if p_large:
        return IterativeImputer(estimator=RandomForestRegressor(n_estimators=10, random_state=seed, n_jobs=1),
                                max_iter=2, n_nearest_features=30, random_state=seed)
    return IterativeImputer(estimator=RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1),
                            max_iter=5, random_state=seed)


class DAE:
    """MIDA-style denoising-autoencoder imputation with a multilayer perceptron.
    Trained to reconstruct the current completion from copies with 25% of observed modality blocks dropped;
    missing entries are refilled with its output and the network is refitted three times."""

    def __init__(self, voc, hidden, epochs, seed, refits=3, copies=2):
        self.voc, self.hidden, self.epochs, self.seed, self.refits, self.copies = voc, hidden, epochs, seed, refits, copies

    def _corrupt(self, Xc, obs, rng):
        V = self.voc.max() + 1
        out = []
        for _ in range(self.copies):
            drop = (rng.random((Xc.shape[0], V)) < 0.25)[:, self.voc]
            if Xc.shape[1] > drop.shape[1]:  # always-observed covariate columns are never dropped
                drop = np.column_stack([drop, np.zeros((Xc.shape[0], Xc.shape[1] - drop.shape[1]), bool)])
            out.append(np.where(drop, 0.0, Xc))
        return np.vstack(out)

    def fit_transform(self, Znan):
        rng = np.random.default_rng(self.seed)
        obs = ~np.isnan(Znan)
        cur = np.where(obs, Znan, 0.0)
        self.net = None
        for t in range(self.refits):
            net = MLPRegressor(hidden_layer_sizes=self.hidden, max_iter=self.epochs, random_state=self.seed + t,
                               early_stopping=False, learning_rate_init=1e-3)
            net.fit(self._corrupt(cur, obs, rng), np.vstack([cur] * self.copies))
            cur = np.where(obs, Znan, net.predict(cur))
            self.net = net
        return cur

    def transform(self, Znan):
        obs = ~np.isnan(Znan)
        cur = np.where(obs, Znan, 0.0)
        for _ in range(self.refits):
            cur = np.where(obs, Znan, self.net.predict(cur))
        return cur


def with_g(Z, G):
    return Z if G is None else np.column_stack([Z, G])


# ----------------------------------------------------------------------------- helpers
def cover(truth, lo, hi):
    return (truth >= lo) & (truth <= hi), hi - lo


def per_modality(pred, res_c, mod_c, mod_t, scale_c=None, scale_t=None, gamma=0.0):
    """Split-conformal intervals with one quantile per modality (optionally normalized by a scale)."""
    sc_c = np.ones(len(res_c)) if scale_c is None else scale_c + gamma
    sc_t = np.ones(len(pred)) if scale_t is None else scale_t + gamma
    lo, hi = np.empty(len(pred)), np.empty(len(pred))
    for v in np.unique(mod_t):
        q = R.conformal_quantile(np.abs(res_c[mod_c == v]) / sc_c[mod_c == v], ALPHA)
        q = np.inf if q is None else q
        s = mod_t == v
        lo[s], hi[s] = pred[s] - q * sc_t[s], pred[s] + q * sc_t[s]
    return lo, hi


def group_intervals(pred, s_t, mod_t, dx_t, scores_c, mod_c, dx_c, mods, dxs, alpha=ALPHA):
    gq = R.group_quantiles(scores_c, mod_c, dx_c, alpha, mods, dxs)
    tau = np.array([gq[(v, g)][0] for v, g in zip(mod_t, dx_t)])
    flag = np.array([gq[(v, g)][1] for v, g in zip(mod_t, dx_t)])
    return pred - tau * s_t, pred + tau * s_t, flag, gq


def unc_metrics(err, score):
    rho = spearmanr(score, err).correlation
    order = np.argsort(score, kind="stable")
    risk = np.cumsum(err[order]) / np.arange(1, len(err) + 1)
    orisk = np.cumsum(np.sort(err)) / np.arange(1, len(err) + 1)
    eaurc = float(risk.mean() - orisk.mean())
    half = order[: len(err) // 2]
    red = 100 * (1 - err[half].mean() / err.mean())
    curve = [float(risk[max(1, int(round(c * len(err)))) - 1]) for c in GRID]
    return float(rho), eaurc, float(red), curve


def relit_calibrate(X, Ztrue, mu, sd, mask, voc, groups, G, cfg, seed, hide=None, imputer=None, K=None):
    """Full RELiT calibration on the given mask: pattern-matched hide, cross-fitted residuals, feature scales."""
    hide = R.pattern_hide(mask, groups, seed) if hide is None else hide
    I, J, E, Fd = R.crossfit_calibration(X, Ztrue, mu, sd, mask, hide, voc, G, cfg["lam"], cfg["r"],
                                         K or cfg["K"], seed, imputer)
    sc_c, s_full = R.feature_scales(J, np.abs(E), Fd, X.shape[1], cross=True)
    return dict(I=I, J=J, E=E, fold=Fd, scores=np.abs(E) / sc_c, s_full=s_full, hide=hide)


# ----------------------------------------------------------------------------- downstream (inductive)
def downstream(D, mask, cfg, seed, G_all, widths_needed):
    """Inductive downstream evaluation: in each outer fold, scaling and imputation are fitted on the training
    participants only; test participants are imputed out of sample, then classified."""
    X, voc, ylab, task = D["X"], D["voc"], D["ylab"], D["task"]
    n, p = X.shape
    known = ~np.isnan(X)
    obs_all = mask[:, voc] & known
    lab = ylab >= 0 if task == "binary" else np.ones(n, bool)
    idx = np.where(lab)[0]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    meths = ["mean", "knn", "mice", "missforest", "dae", "relit", "complete"]
    if p > 50:  # MissForest is omitted from the UCI downstream analysis because of its run time
        meths.remove("missforest")
    probs = {m: np.zeros((len(idx), 1 if task == "binary" else 10)) for m in meths}
    width_test = np.zeros(len(idx))
    p_large = p > 50
    for tr_l, te_l in skf.split(idx, ylab[idx]):
        te = idx[te_l]
        trn = np.setdiff1d(np.arange(n), te)
        obs_tr = obs_all[trn]
        Ztr, mu, sd = R.standardize(X[trn], obs_tr)
        Zte = np.where(np.isnan(X[te]), 0.0, X[te] - mu) / sd
        Ztr_nan, Zte_nan = np.where(obs_tr, Ztr, np.nan), np.where(obs_all[te], Zte, np.nan)
        Gtr = None if G_all is None else G_all[trn]
        Gte = None if G_all is None else G_all[te]
        comp = {}
        comp["mean"] = (np.where(obs_tr, Ztr, 0.0), np.where(obs_all[te], Zte, 0.0))
        for nm, imp in [("knn", KNNImputer(n_neighbors=10)), ("mice", mice(None, seed, p_large)),
                        ("missforest", missforest(seed, p_large))]:
            if nm not in meths:
                continue
            a = imp.fit_transform(with_g(Ztr_nan, Gtr))[:, :p]
            b = imp.transform(with_g(Zte_nan, Gte))[:, :p]
            comp[nm] = (a, b)
        dae = DAE(voc, (128, 32, 128) if p_large else (64, 16, 64), 60 if p_large else 200, seed)
        a = dae.fit_transform(with_g(Ztr_nan, Gtr))[:, :p]
        b = dae.transform(with_g(Zte_nan, Gte))[:, :p]
        comp["dae"] = (a, b)
        ot = np.column_stack([obs_tr, np.ones_like(Gtr, bool)]) if Gtr is not None else obs_tr
        ctr, W = R.soft_impute(with_g(Ztr, Gtr), ot, cfg["lam"], cfg["r"])
        zt = with_g(Zte, Gte)
        oe = np.column_stack([obs_all[te], np.ones_like(Gte, bool)]) if Gte is not None else obs_all[te]
        cte = np.array([np.where(oe[k], zt[k], R.fold_in(W, zt[k], oe[k])) for k in range(len(te))])
        comp["relit"] = (ctr[:, :p], cte[:, :p])
        Xt = np.where(known, X, np.nanmean(X, 0))
        mu_c, sd_c = Xt[trn].mean(0), Xt[trn].std(0) + 1e-9
        comp["complete"] = ((Xt[trn] - mu_c) / sd_c, (Xt[te] - mu_c) / sd_c)
        lab_tr = np.isin(trn, idx)
        for m in meths:
            a, b = comp[m]
            clf = LogisticRegression(max_iter=3000, C=1.0)
            clf.fit(a[lab_tr], ylab[trn][lab_tr])
            pr = clf.predict_proba(b)
            probs[m][te_l] = pr[:, [1]] if task == "binary" else pr
        if widths_needed:
            # RELiT interval widths for test participants from a calibration fitted on training participants only
            Ztrue_tr = np.where(known[trn], (np.where(known[trn], X[trn], 0) - mu) / sd, np.nan)
            cal = relit_calibrate(X[trn], Ztrue_tr, mu, sd, mask[trn], voc, D["groups"][trn], Gtr, cfg, seed)
            mods, dxs = np.arange(voc.max() + 1), np.array(D["levels"])
            gq = R.group_quantiles(cal["scores"], voc[cal["J"]], D["groups"][trn][cal["I"]], ALPHA, mods, dxs)
            for k_, i in enumerate(te):
                miss = np.where(~mask[i, voc] & known[i])[0]
                if len(miss):
                    width_test[te_l[k_]] = np.mean([2 * gq[(voc[j], D["groups"][i])][0] * cal["s_full"][j] for j in miss])
    y = ylab[idx]
    out = {}
    for m in meths:
        pr = probs[m]
        if task == "binary":
            out[f"ds_{m}"] = roc_auc_score(y, pr[:, 0])
            out[f"brier_{m}"] = float(np.mean((pr[:, 0] - y) ** 2))
        else:
            onehot = np.eye(10)[y]
            out[f"ds_{m}"] = accuracy_score(y, pr.argmax(1))
            out[f"brier_{m}"] = float(np.mean(((pr - onehot) ** 2).sum(1)))
    if widths_needed:
        keep = width_test <= np.quantile(width_test, 0.8)
        pr = probs["relit"][:, 0]
        out["ds_relit_narrow80"] = roc_auc_score(y[keep], pr[keep])
        rng = np.random.default_rng(seed)
        out["ds_relit_random80"] = float(np.mean([roc_auc_score(y[s], pr[s]) for s in
                                                  (rng.random(len(y)) < 0.8 for _ in range(100))]))
    return out


# ----------------------------------------------------------------------------- one setting
def run_setting(D, rate, seed, cfg, mode, opts):
    t0 = time.time()
    X, voc, groups = D["X"], D["voc"], D["groups"].copy()
    n, p = X.shape
    V = voc.max() + 1
    p_large = p > 50
    use_dx = not opts.nodx
    if opts.nodx:
        groups_cal = np.array(["all"] * n)
    else:
        groups_cal = groups
    dxs_cal = np.unique(groups_cal)
    mods = np.arange(V)
    G = R.onehot(groups, D["levels"]) if (use_dx and D["task"] == "binary") else None
    known = ~np.isnan(X)
    mask, pinit = R.block_mask(n, V, rate, seed, mode, groups, MAR_W, D.get("real"))
    row = dict(rate=rate, seed=seed, mode=mode, nodx=opts.nodx)
    # realised missingness (blocks and entries), overall and by diagnosis
    row["init_prob_mean"] = float(np.mean(pinit)) if pinit is not None else np.nan
    row["real_block_missing"] = float((~mask).mean())
    for g in np.unique(groups) if D["task"] == "binary" else []:
        row[f"real_block_missing_{g}"] = float((~mask[groups == g]).mean())
        if pinit is not None:
            row[f"init_prob_{g}"] = float(pinit[groups == g].mean())
    row["n_restored"] = int(((~mask).sum(1) == V - 1).sum()) if mode != "real" else 0

    obs = mask[:, voc] & known
    Z, mu, sd = R.standardize(X, obs)
    Ztrue = np.where(known, (np.where(known, X, 0) - mu) / sd, np.nan)
    test = (~mask[:, voc]) & known
    ti, tj = np.where(test)
    truth = Ztrue[ti, tj]
    mod_t, dx_t = voc[tj], groups_cal[ti]
    row["n_test_values"], row["n_test_participants"] = len(ti), len(np.unique(ti))
    obs_t = np.column_stack([obs, np.ones_like(G, bool)]) if G is not None else obs

    # ---------------- final RELiT imputation (all observed values) and accuracy of all imputers
    t1 = time.time()
    imp, sig, fitres = R.relit_perturbed(with_g(Z, G), obs_t, cfg["lam"], cfg["r"], cfg["T"], cfg["eps"], seed, warm=p_large)
    imp, sig = imp[:, :p], sig[:, :p]
    row["time_relit_impute_s"] = time.time() - t1
    preds = {"relit": imp}
    Znan = np.where(obs, Z, np.nan)
    if not opts.sens:
        preds["mean"] = np.where(obs, Z, 0.0)
        for nm, mk in [("knn", lambda: KNNImputer(n_neighbors=10)), ("mice", lambda: mice(None, seed, p_large)),
                       ("missforest", lambda: missforest(seed, p_large)),
                       ("dae", lambda: DAE(voc, (128, 32, 128) if p_large else (64, 16, 64), 60 if p_large else 200, seed))]:
            if nm == "missforest" and opts.skip_slow:
                continue
            t1 = time.time()
            preds[nm] = mk().fit_transform(with_g(Znan, G))[:, :p]
            row[f"time_{nm}_s"] = time.time() - t1
    for nm, P in preds.items():
        e = P[ti, tj] - truth
        row[f"rmse_{nm}"] = float(np.sqrt((e ** 2).mean()))
        row[f"mae_{nm}"] = float(np.abs(e).mean())
        for v in mods:
            s = mod_t == v
            if s.any():
                row[f"rmse_{nm}_v{v}"] = float(np.sqrt((e[s] ** 2).mean()))

    # ---------------- RELiT calibration (pattern-matched, cross-fitted) and intervals
    t1 = time.time()
    cal = relit_calibrate(X, Ztrue, mu, sd, mask, voc, groups_cal, G, cfg, seed)
    row["time_relit_calib_s"] = time.time() - t1
    row["time_relit_s"] = row["time_relit_impute_s"] + row["time_relit_calib_s"]
    mod_c, dx_c = voc[cal["J"]], groups_cal[cal["I"]]
    s_t = cal["s_full"][tj]
    lo, hi, flag, gq = group_intervals(imp[ti, tj], s_t, mod_t, dx_t, cal["scores"], mod_c, dx_c, mods, dxs_cal)
    inside, w = cover(truth, lo, hi)
    perval = {"i": ti, "j": tj, "dx": groups[ti], "mod": mod_t, "err_relit": imp[ti, tj] - truth,
              "cov_relit": inside, "w_relit": w, "flag_relit": flag}
    row["n_cal_values"], row["n_cal_participants"] = len(cal["I"]), len(np.unique(cal["I"]))
    calsize = {}
    for v in mods:
        for g in dxs_cal:
            s = (mod_c == v) & (dx_c == g)
            calsize[f"{v}|{g}"] = [int(s.sum()), int(len(np.unique(cal["I"][s]))), int(gq[(v, g)][1])]
    row["calsize"] = json.dumps(calsize)
    # other miscoverage levels
    for a in [0.05, 0.20]:
        l2, h2, _, _ = group_intervals(imp[ti, tj], s_t, mod_t, dx_t, cal["scores"], mod_c, dx_c, mods, dxs_cal, a)
        row[f"relit_cov_a{int(a * 100):02d}"] = float(cover(truth, l2, h2)[0].mean())
    # deterministic final imputation (same as calibration folds) for the R1.1 check
    det = R.soft_impute(with_g(Z, G), obs_t, cfg["lam"], cfg["r"])[0][:, :p]
    l3, h3, _, _ = group_intervals(det[ti, tj], s_t, mod_t, dx_t, cal["scores"], mod_c, dx_c, mods, dxs_cal)
    perval["cov_relit_det"], perval["w_relit_det"] = cover(truth, l3, h3)
    # pattern frequencies: test participants (incomplete) versus calibration participants (after hiding)
    pat_key = lambda m: "".join("1" if b else "0" for b in m)
    pats = {"test": {}, "cal": {}}
    for i in np.where(~mask.all(1))[0]:
        k = f"{groups[i]}|{pat_key(mask[i])}"
        pats["test"][k] = pats["test"].get(k, 0) + 1
    for i in np.where(cal["hide"].any(1))[0]:
        k = f"{groups[i]}|{pat_key(mask[i] & ~cal['hide'][i])}"
        pats["cal"][k] = pats["cal"].get(k, 0) + 1
    row["patterns"] = json.dumps(pats)
    row["n_eligible"] = int((mask.sum(1) >= 2).sum())
    row["n_hidden_participants"] = int(cal["hide"].any(1).sum())

    if opts.sens:
        summarize(row, perval, ["relit"], groups)
        row["time_total_s"] = time.time() - t0
        return row, perval, None

    # ---------------- RELiT ablations on the same final imputation
    # (a) groups by modality only
    lo_a, hi_a, _, _ = group_intervals(imp[ti, tj], s_t, mod_t, np.array(["all"] * len(ti)), cal["scores"], mod_c,
                                       np.array(["all"] * len(mod_c)), mods, np.array(["all"]))
    perval["cov_relit_modonly"], perval["w_relit_modonly"] = cover(truth, lo_a, hi_a)
    # (b) single pattern-matched split with the same (deterministic soft-impute) imputer: one fold calibrates,
    #     and the test values are predicted by that fold's imputation (a standard split-conformal construction)
    I, J, E, Fd = cal["I"], cal["J"], cal["E"], cal["fold"]
    k0 = 0
    hide0 = cal["hide"] & np.isin(np.arange(n), np.unique(I[Fd == k0]))[:, None]
    m0 = mask & ~hide0
    o0 = m0[:, voc] & known
    Z0, mu0, sd0 = R.standardize(X, o0)
    o0t = np.column_stack([o0, np.ones_like(G, bool)]) if G is not None else o0
    c0 = R.soft_impute(with_g(Z0, G), o0t, cfg["lam"], cfg["r"])[0][:, :p]
    pred0 = ((c0 * sd0 + mu0) - mu) / sd
    sel0 = Fd == k0
    # feature scales from the split's own residuals, estimated on a random half of its participants, quantiles on the other
    parts = np.unique(I[sel0])
    rng = np.random.default_rng(seed + 9)
    halfA = np.isin(I, rng.choice(parts, len(parts) // 2, replace=False)) & sel0
    halfB = sel0 & ~halfA
    sA = np.array([np.abs(E[halfA & (J == j)]).mean() if (halfA & (J == j)).any() else np.nan for j in range(p)])
    sA = np.where(np.isnan(sA), np.nanmean(sA), sA)
    l4, h4, f4, _ = group_intervals(pred0[ti, tj], sA[tj], mod_t, dx_t, np.abs(E[halfB]) / sA[J[halfB]],
                                    voc[J[halfB]], groups_cal[I[halfB]], mods, dxs_cal)
    perval["cov_relit_split"], perval["w_relit_split"] = cover(truth, l4, h4)
    # (c) random (not pattern-matched) hiding, cross-fitted
    calr = relit_calibrate(X, Ztrue, mu, sd, mask, voc, groups_cal, G, cfg, seed, hide=R.random_hide_eligible(mask, seed))
    l5, h5, _, _ = group_intervals(imp[ti, tj], calr["s_full"][tj], mod_t, dx_t, calr["scores"], voc[calr["J"]],
                                   groups_cal[calr["I"]], mods, dxs_cal)
    perval["cov_relit_randhide"], perval["w_relit_randhide"] = cover(truth, l5, h5)
    # (d) MICE in place of soft-impute inside the calibration and for the test values
    if not p_large:
        mice_imp = lambda Zt, ot: mice(None, seed, False).fit_transform(np.where(ot, Zt, np.nan))
        calm = relit_calibrate(X, Ztrue, mu, sd, mask, voc, groups_cal, G, cfg, seed, hide=cal["hide"], imputer=mice_imp)
        l6, h6, _, _ = group_intervals(preds["mice"][ti, tj], calm["s_full"][tj], mod_t, dx_t, calm["scores"],
                                       voc[calm["J"]], groups_cal[calm["I"]], mods, dxs_cal)
        perval["cov_relit_mice"], perval["w_relit_mice"] = cover(truth, l6, h6)

    # ---------------- single random held-out split (10% of observed blocks) for standard comparators
    ms = R.random_blocks(mask, 0.10, seed)
    os_ = ms[:, voc] & known
    cs = mask[:, voc] & ~ms[:, voc] & known
    ci, cj = np.where(cs)
    ost = np.column_stack([os_, np.ones_like(G, bool)]) if G is not None else os_
    Zs = np.where(os_, Z, 0.0)
    imps, sigs, frs = R.relit_perturbed(with_g(Zs, G), ost, cfg["lam"], cfg["r"], cfg["T"], cfg["eps"], seed, warm=p_large)
    imps, sigs = imps[:, :p], sigs[:, :p]
    Zsn = np.where(os_, Z, np.nan)
    sp = {"relit": imps, "knn": KNNImputer(n_neighbors=10).fit_transform(with_g(Zsn, G))[:, :p],
          "mice": mice(None, seed, p_large).fit_transform(with_g(Zsn, G))[:, :p]}
    parts = np.unique(ci)
    rng = np.random.default_rng(seed + 7)
    inC1 = np.isin(ci, rng.choice(parts, len(parts) // 2, replace=False))
    C1, C2 = inC1, ~inC1
    row["n_split_cal_values"] = int(C2.sum())
    nobs = ms.sum(1)

    def feats(ii, jj):
        return np.column_stack([sigs[ii, jj], imps[ii, jj], np.abs(imps[ii, jj]), frs[ii], nobs[ii], voc[jj], jj])
    fc, ft = feats(ci, cj), feats(ti, tj)
    ytrue_c = Ztrue[ci, cj]
    res_c = {k: v[ci, cj] - ytrue_c for k, v in sp.items()}
    catm = [False] * 5 + [True, False]
    gbm = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, categorical_features=catm, random_state=seed)
    gbm.fit(fc[C1], np.abs(res_c["relit"][C1]))
    u_c, u_t = np.maximum(gbm.predict(fc), 1e-6), np.maximum(gbm.predict(ft), 1e-6)
    mc2, mt = voc[cj][C2], mod_t
    for nm in ["relit", "knn", "mice"]:
        l, h = per_modality(sp[nm][ti, tj], res_c[nm][C2], mc2, mt)
        perval[f"cov_pm_{nm}"], perval[f"w_pm_{nm}"] = cover(truth, l, h)
    l, h = per_modality(sp["relit"][ti, tj], res_c["relit"][C2], mc2, mt, sigs[ci, cj][C2], sigs[ti, tj],
                        np.median(sigs[ci, cj][C2]))
    perval["cov_pm_sigma"], perval["w_pm_sigma"] = cover(truth, l, h)
    l, h = per_modality(sp["relit"][ti, tj], res_c["relit"][C2], mc2, mt, u_c[C2], u_t, np.median(u_c[C2]))
    perval["cov_pm_learned"], perval["w_pm_learned"] = cover(truth, l, h)
    # CQR with gradient-boosted quantile models of the true value
    qlo = HistGradientBoostingRegressor(loss="quantile", quantile=ALPHA / 2, max_iter=200, learning_rate=0.05,
                                        categorical_features=catm, random_state=seed).fit(fc[C1], ytrue_c[C1])
    qhi = HistGradientBoostingRegressor(loss="quantile", quantile=1 - ALPHA / 2, max_iter=200, learning_rate=0.05,
                                        categorical_features=catm, random_state=seed).fit(fc[C1], ytrue_c[C1])
    Ec = np.maximum(qlo.predict(fc[C2]) - ytrue_c[C2], ytrue_c[C2] - qhi.predict(fc[C2]))
    lt, ht = qlo.predict(ft), qhi.predict(ft)
    l, h = np.empty(len(ti)), np.empty(len(ti))
    for v in mods:
        q = R.conformal_quantile(Ec[mc2 == v], ALPHA)
        s = mt == v
        l[s], h[s] = lt[s] - q, ht[s] + q
    perval["cov_pm_cqr"], perval["w_pm_cqr"] = cover(truth, l, h)
    # group-conditional CQR (modality x dx, same fallback)
    gq = R.group_quantiles(Ec, mc2, groups_cal[ci][C2], ALPHA, mods, dxs_cal)
    tq = np.array([gq[(v, g)][0] for v, g in zip(mt, dx_t)])
    perval["cov_grp_cqr"], perval["w_grp_cqr"] = cover(truth, lt - tq, ht + tq)
    # group-conditional MICE: feature scales from C1, quantiles from C2
    sM = np.array([np.abs(res_c["mice"][C1 & (cj == j)]).mean() if (C1 & (cj == j)).any() else np.nan for j in range(p)])
    sM = np.where(np.isnan(sM), np.nanmean(sM), sM)
    l, h, fM, _ = group_intervals(sp["mice"][ti, tj], sM[tj], mt, dx_t, np.abs(res_c["mice"][C2]) / sM[cj[C2]],
                                  mc2, groups_cal[ci][C2], mods, dxs_cal)
    perval["cov_grp_mice"], perval["w_grp_mice"] = cover(truth, l, h)
    perval["flag_grp_mice"] = fM

    # ---------------- reliability signals on the split imputation's test errors
    err_t = np.abs(sp["relit"][ti, tj] - truth)
    sig_scores = {"sigma": ft[:, 0], "deviation": ft[:, 2], "fitresidual": ft[:, 3], "fewobs": -ft[:, 4] + 1e-9 * ft[:, 0],
                  "learned": u_t}
    curves = {}
    for nm, sc in sig_scores.items():
        rho, ea, red, cv = unc_metrics(err_t, sc)
        row[f"{nm}_spearman"], row[f"{nm}_eaurc"], row[f"{nm}_red50"] = rho, ea, red
        curves[nm] = cv
    curves["oracle"] = unc_metrics(err_t, err_t)[3]
    curves["random"] = [float(err_t.mean())] * len(GRID)
    if mode == "mcar" and not opts.nodx and not p_large:
        alt = {"rf": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=1),
               "mlp": MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=500, random_state=seed),
               "ridge": Ridge(alpha=1.0)}
        Xf1 = np.column_stack([fc[C1][:, :5], np.eye(V)[voc[cj][C1]]])
        Xft = np.column_stack([ft[:, :5], np.eye(V)[mod_t]])
        m_, s_ = Xf1.mean(0), Xf1.std(0) + 1e-9
        for nm, mdl in alt.items():
            mdl.fit((Xf1 - m_) / s_, np.abs(res_c["relit"][C1]))
            rho, ea, red, _ = unc_metrics(err_t, mdl.predict((Xft - m_) / s_))
            row[f"learned_{nm}_spearman"], row[f"learned_{nm}_eaurc"], row[f"learned_{nm}_red50"] = rho, ea, red

    methods = ["relit", "relit_det", "relit_modonly", "relit_split", "relit_randhide", "pm_relit", "pm_knn", "pm_mice",
               "pm_sigma", "pm_learned", "pm_cqr", "grp_cqr", "grp_mice"] + (["relit_mice"] if not p_large else [])
    summarize(row, perval, methods, groups)

    # ---------------- downstream (MCAR only, inductive)
    if mode == "mcar" and not opts.nodx and not opts.no_downstream:
        t1 = time.time()
        row.update(downstream(D, mask, cfg, seed, G, widths_needed=(D["task"] == "binary")))
        row["time_downstream_s"] = time.time() - t1
    row["time_total_s"] = time.time() - t0
    return row, perval, curves


def summarize(row, pv, methods, groups):
    dx = pv["dx"]
    for m in methods:
        c, w = pv[f"cov_{m}"], pv[f"w_{m}"]
        row[f"{m}_cov"], row[f"{m}_width"] = float(c.mean()), float(w.mean())
        for g in np.unique(dx):
            row[f"{m}_cov_g{g}"] = float(c[dx == g].mean())
        for v in np.unique(pv["mod"]):
            row[f"{m}_cov_v{v}"] = float(c[pv["mod"] == v].mean())
        fc = [c[pv["j"] == j].mean() for j in np.unique(pv["j"]) if (pv["j"] == j).sum() >= 20]
        row[f"{m}_minfeat"] = float(min(fc)) if fc else np.nan
        # participant-weighted coverage (each participant's own coverage averaged)
        row[f"{m}_cov_ptw"] = float(pd.Series(c.astype(float)).groupby(pv["i"]).mean().mean())
    fl = pv["flag_relit"] > 0
    row["relit_flag_frac"] = float(fl.mean())
    row["relit_flag_n"] = int(fl.sum())
    row["relit_cov_flagged"] = float(pv["cov_relit"][fl].mean()) if fl.any() else np.nan
    row["relit_cov_unflagged"] = float(pv["cov_relit"][~fl].mean()) if (~fl).any() else np.nan


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mode", default="mcar")
    ap.add_argument("--rates", type=float, nargs="*", default=[0.1, 0.3, 0.5, 0.7])
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--nodx", action="store_true")
    ap.add_argument("--sens", action="store_true")
    ap.add_argument("--skip_slow", action="store_true")
    ap.add_argument("--no_downstream", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_private"))
    o = ap.parse_args()
    os.makedirs(os.path.join(o.out, "pervalue"), exist_ok=True)
    if o.dataset == "adni":
        D = load_adni(os.path.join(HERE, "..", "data_private", "adni_features.npz"))
        D["real"] = load_real_patterns(os.path.join(HERE, "..", "data_private", "real_patterns.csv"))
        base = dict(lam=0.10, r=10, T=20, eps=0.04, K=5)
        seeds = o.seeds or SEEDS
    else:
        D = load_uci(os.path.join(HERE, "..", "data_uci"))
        base = dict(lam=0.10, r=50, T=10, eps=0.04, K=5)
        seeds = o.seeds or SEEDS[:5]
    rates = [np.nan] if o.mode == "real" else o.rates
    configs = [("default", {})]
    if o.sens:
        configs += [("lam0.05", {"lam": 0.05}), ("lam0.20", {"lam": 0.20}), ("T5", {"T": 5}), ("T10", {"T": 10}),
                    ("T40", {"T": 40}), ("eps0.02", {"eps": 0.02}), ("eps0.08", {"eps": 0.08}), ("K3", {"K": 3}),
                    ("K10", {"K": 10}), ("r5", {"r": 5}), ("r20", {"r": 20})]
    tag = f"{o.dataset}_{o.mode}{'_nodx' if o.nodx else ''}{'_sens' if o.sens else ''}{o.tag}"
    recs, curves_all = [], []
    for cname, over in configs:
        cfg = {**base, **over}
        for rate in rates:
            for seed in seeds:
                row, pv, curves = run_setting(D, rate, seed, cfg, o.mode, o)
                row.update(config=cname, **{f"cfg_{k}": v for k, v in cfg.items()})
                recs.append(row)
                if curves is not None:
                    curves_all.append({"rate": rate, "seed": seed, **curves})
                if cname == "default":
                    np.savez_compressed(os.path.join(o.out, "pervalue", f"{tag}_r{rate}_s{seed}.npz"), **pv)
                print(f"{tag} {cname} rate={rate} seed={seed} {row['time_total_s']:.0f}s "
                      f"cov={row['relit_cov']:.3f} ad={row.get('relit_cov_gAD', np.nan):.3f}", flush=True)
                pd.DataFrame(recs).to_csv(os.path.join(o.out, f"{tag}.csv"), index=False)
                with open(os.path.join(o.out, f"{tag}_curves.json"), "w") as f:
                    json.dump({"grid": GRID.tolist(), "runs": curves_all}, f)


if __name__ == "__main__":
    main()
