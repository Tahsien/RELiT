"""Experiments for feature-level RELiT (revised study).

Usage:
    python run_feat.py --dataset adni --adni adni_features.npz --out results_feat
    python run_feat.py --dataset uci --uci data/uci --out results_feat
    python run_feat.py --dataset adni --adni adni_features.npz --mode mar --rates 0.3 0.5 --out results_feat
    python run_feat.py --dataset adni --adni adni_features.npz --sensitivity --rates 0.5 --seeds 11 23 37 --out results_feat
"""
import argparse
import json
import os
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.exceptions import ConvergenceWarning

import relit_feat as F
import evaluate as E

warnings.filterwarnings("ignore", category=ConvergenceWarning)
RATES = [0.1, 0.3, 0.5, 0.7]
SEEDS = [11, 23, 37, 41, 53, 67, 79, 83, 97, 101]
ALPHAS = [0.05, 0.10, 0.20]
CURVE_GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)
MAR_WEIGHTS = {"CN": 0.5, "MCI": 1.0, "AD": 1.5}


def load_adni(path):
    z = np.load(path, allow_pickle=True)
    views = z["views"].astype(str)
    vnames = list(dict.fromkeys(views))
    return z["X"].astype(float), np.array([vnames.index(v) for v in views]), vnames, z["names"].astype(str), \
        z["y"].astype(str), z["conversion"].astype(int)


def load_uci_full(d):
    files = ["mfeat-fou.csv", "mfeat-fac.csv", "mfeat-kar.csv", "mfeat-pix.csv", "mfeat-zer.csv", "mfeat-mor.csv"]
    raw = [np.genfromtxt(os.path.join(d, f), delimiter=",")[1:] for f in files]
    y = raw[0][:, -1].astype(int)
    blocks = [r[:, :-1] for r in raw]
    X = np.column_stack(blocks)
    voc = np.concatenate([np.full(b.shape[1], i) for i, b in enumerate(blocks)])
    names = np.array([f"{files[i][6:9]}_{j}" for i, b in enumerate(blocks) for j in range(b.shape[1])])
    return X, voc, [f[6:9] for f in files], names, y.astype(str), y


def cov_width(truth, lo, hi):
    inside = (truth >= lo) & (truth <= hi)
    return inside, hi - lo


def downstream_scores(Xfull, y, task, seed):
    """Out-of-fold class scores from a regularized logistic regression."""
    lab = y >= 0 if task == "binary" else np.ones(len(y), bool)
    idx = np.where(lab)[0]
    Xs, ys = Xfull[idx], y[idx]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = np.zeros(len(idx)) if task == "binary" else np.zeros(len(idx), dtype=int)
    for tr, te in skf.split(Xs, ys):
        mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-9
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit((Xs[tr] - mu) / sd, ys[tr])
        p = clf.predict_proba((Xs[te] - mu) / sd)
        out[te] = p[:, 1] if task == "binary" else clf.classes_[p.argmax(1)]
    score = roc_auc_score(ys, out) if task == "binary" else accuracy_score(ys, out)
    return idx, ys, out, score


def run_setting(X, voc, groups, ylab, task, rate, seed, cfg, mode="mcar", extras=True):
    t0 = time.time()
    n, p = X.shape
    V = voc.max() + 1
    mask = F.block_mask(n, V, rate, seed, mode, groups, MAR_WEIGHTS)
    mcal = F.calibration_blocks(mask, cfg["cal_frac"], seed)
    obs_o, obs = F.entry_mask(mask, voc, X), F.entry_mask(mcal, voc, X)
    known = ~np.isnan(X)
    Z, mu, sd = F.standardize(X, obs)
    Ztrue = np.where(known, (np.where(known, X, 0) - mu) / sd, np.nan)

    t1 = time.time()
    imp, sig, fitres = F.relit_impute(Z, obs, cfg["rank"], cfg["T"], cfg["noise"], seed)
    t_relit = time.time() - t1

    test = (~mask[:, voc]) & known            # truly missing values with known ground truth
    cal = mask[:, voc] & (~mcal[:, voc]) & known  # values hidden only for calibration
    ti, tj = np.where(test)
    ci, cj = np.where(cal)
    rows = {"rate": rate, "seed": seed, "mode": mode, "n_test": len(ti), "n_cal": len(ci), "time_relit_s": t_relit}

    # ---------------- point imputation (all methods use the same calibration mask)
    Znan = np.where(obs, Z, np.nan)
    preds = {"relit": imp}
    if extras:
        preds["mean"] = np.where(obs, Z, 0.0)
        preds["relit_deterministic"] = F.relit_deterministic(Z, obs, cfg["rank"], seed)
        t1 = time.time()
        preds["knn"] = KNNImputer(n_neighbors=10).fit_transform(Znan)
        rows["time_knn_s"] = time.time() - t1
        t1 = time.time()
        mice_kw = dict(max_iter=10, random_state=seed)
        if p > 50:
            mice_kw["n_nearest_features"] = 30
        preds["mice"] = IterativeImputer(**mice_kw).fit_transform(Znan)
        rows["time_mice_s"] = time.time() - t1
    for nm, P_ in preds.items():
        e = P_[ti, tj] - Ztrue[ti, tj]
        rows[f"rmse_{nm}"] = float(np.sqrt((e ** 2).mean()))
        rows[f"mae_{nm}"] = float(np.abs(e).mean())
        for v in range(V):
            sel = voc[tj] == v
            if sel.any():
                rows[f"rmse_{nm}_v{v}"] = float(np.sqrt((e[sel] ** 2).mean()))

    # ---------------- reliability features and learned score
    nobs_views = mcal.sum(1)
    def feats(i, j):
        return np.column_stack([sig[i, j], np.abs(imp[i, j]), fitres[i], nobs_views[i], voc[j], j])
    fc, ft = feats(ci, cj), feats(ti, tj)
    res_c = imp[ci, cj] - Ztrue[ci, cj]
    res_t = imp[ti, tj] - Ztrue[ti, tj]
    err_t = np.abs(res_t)
    rng = np.random.default_rng(seed + 7)
    half = rng.random(len(ci)) < 0.5
    fit = np.where(half)[0]
    if len(fit) > 40000:
        fit = rng.choice(fit, 40000, replace=False)
    cat = [False, False, False, False, True, False]
    gbm = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, categorical_features=cat, random_state=seed)
    gbm.fit(fc[fit], np.abs(res_c[fit]))
    u_c, u_t = np.maximum(gbm.predict(fc), 1e-6), np.maximum(gbm.predict(ft), 1e-6)

    scores = {"sigma": ft[:, 0], "deviation": ft[:, 1], "fitresidual": ft[:, 2], "fewobs": -ft[:, 3] + 1e-6 * ft[:, 0],
              "learned": u_t}
    curves = {}
    for nm, sc in scores.items():
        m = E.uncertainty_metrics(err_t, sc, np.ones_like(err_t), imp[ti, tj])
        for key in ["spearman", "eaurc", "red_50", "hl_ratio"]:
            rows[f"{nm}_{key}"] = m[key]
        order = np.argsort(sc, kind="stable")
        cum = np.cumsum(err_t[order]) / np.arange(1, len(err_t) + 1)
        curves[nm] = [float(cum[max(1, int(round(c * len(err_t)))) - 1]) for c in CURVE_GRID]
    order = np.argsort(err_t)
    cum = np.cumsum(err_t[order]) / np.arange(1, len(err_t) + 1)
    curves["oracle"] = [float(cum[max(1, int(round(c * len(err_t)))) - 1]) for c in CURVE_GRID]
    curves["random"] = [float(err_t.mean())] * len(CURVE_GRID)

    # ---------------- conformal intervals (Mondrian by modality); calibration on held-out half B
    B = ~half
    gB, gT = voc[cj][B], voc[tj]
    grp_y = groups[ti]
    interval_sets = {}
    for a in ALPHAS:
        tag = f"a{int(a * 100):02d}"
        ones_c, ones_t = np.ones(B.sum()), np.ones(len(ti))
        cands = {
            "const": (imp[ti, tj], ones_t, res_c[B], ones_c, 0.0),
            "sigma": (imp[ti, tj], ft[:, 0], res_c[B], fc[B, 0], np.median(fc[B, 0])),
            "learned": (imp[ti, tj], u_t, res_c[B], u_c[B], np.median(u_c[B])),
        }
        if extras:
            for bn in ["mice", "knn"]:
                cands[f"{bn}_const"] = (preds[bn][ti, tj], ones_t, (preds[bn][ci, cj] - Ztrue[ci, cj])[B], ones_c, 0.0)
        for nm, (pt, st, rc_, sc_, gam) in cands.items():
            lo, hi = F.mondrian_intervals(pt, st, gT, rc_, sc_, gB, a, gam)
            inside, w = cov_width(Ztrue[ti, tj], lo, hi)
            rows[f"{nm}_cov_{tag}"], rows[f"{nm}_width_{tag}"] = inside.mean(), w.mean()
            for v in range(V):
                sel = gT == v
                rows[f"{nm}_cov_{tag}_v{v}"], rows[f"{nm}_width_{tag}_v{v}"] = inside[sel].mean(), w[sel].mean()
            for gname in np.unique(groups):
                sel = grp_y == gname
                if sel.sum() > 0:
                    rows[f"{nm}_cov_{tag}_g{gname}"] = inside[sel].mean()
            # per-feature coverage (worst feature) for the main level
            if a == 0.10:
                feat_cov = [inside[tj == j].mean() for j in np.unique(tj) if (tj == j).sum() >= 20]
                rows[f"{nm}_cov_{tag}_minfeat"] = float(np.min(feat_cov))
                interval_sets[nm] = (lo, hi, w)
        # CQR (quantile GBMs of the true value), Mondrian by modality
        qlo = HistGradientBoostingRegressor(loss="quantile", quantile=a / 2, max_iter=200, learning_rate=0.05,
                                            categorical_features=cat, random_state=seed).fit(fc[fit], Ztrue[ci, cj][fit])
        qhi = HistGradientBoostingRegressor(loss="quantile", quantile=1 - a / 2, max_iter=200, learning_rate=0.05,
                                            categorical_features=cat, random_state=seed).fit(fc[fit], Ztrue[ci, cj][fit])
        lc, hc = qlo.predict(fc[B]), qhi.predict(fc[B])
        lt, ht = qlo.predict(ft), qhi.predict(ft)
        lo, hi = np.empty(len(ti)), np.empty(len(ti))
        for v in np.unique(gT):
            q = F.conformal_quantile(np.maximum(lc - Ztrue[ci, cj][B], Ztrue[ci, cj][B] - hc)[gB == v], a)
            s_ = gT == v
            lo[s_], hi[s_] = lt[s_] - q, ht[s_] + q
        inside, w = cov_width(Ztrue[ti, tj], lo, hi)
        rows[f"cqr_cov_{tag}"], rows[f"cqr_width_{tag}"] = inside.mean(), w.mean()
        for v in range(V):
            sel = gT == v
            rows[f"cqr_cov_{tag}_v{v}"], rows[f"cqr_width_{tag}_v{v}"] = inside[sel].mean(), w[sel].mean()
        for gname in np.unique(groups):
            sel = grp_y == gname
            if sel.sum() > 0:
                rows[f"cqr_cov_{tag}_g{gname}"] = inside[sel].mean()

    # ---------------- downstream task on the original-mask data (calibration blocks are observed)
    if extras and ylab is not None:
        Xorig = np.where(obs_o, Z, np.nan)
        variants = {"relit": imp, "mice": preds["mice"], "knn": preds["knn"], "mean": preds["mean"],
                    "oracle": np.where(known, Ztrue, 0.0)}
        for nm, M in variants.items():
            Mfull = np.where(obs_o, Z, M) if nm != "oracle" else M
            idx, ys, out, score = downstream_scores(Mfull, ylab, task, seed)
            rows[f"ds_{nm}"] = score
            if nm == "relit":
                # selective prediction: abstain on the 20% of subjects whose imputed values are least reliable
                width_subj = np.zeros(n)
                wt = interval_sets["learned"][2]
                np.add.at(width_subj, ti, wt)
                cnt = np.bincount(ti, minlength=n)
                width_subj = np.where(cnt > 0, width_subj / np.maximum(cnt, 1), 0.0)
                ws = width_subj[idx]
                keep = ws <= np.quantile(ws, 0.8)
                def sc(sel):
                    return roc_auc_score(ys[sel], out[sel]) if task == "binary" else accuracy_score(ys[sel], out[sel])
                rows["ds_relit_selective80"] = sc(keep)
                r2 = np.random.default_rng(seed)
                rows["ds_relit_random80"] = np.mean([sc(r2.random(len(ys)) < 0.8) for _ in range(50)])
    rows["time_total_s"] = time.time() - t0
    return rows, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--adni")
    ap.add_argument("--uci")
    ap.add_argument("--out", default="results_feat")
    ap.add_argument("--mode", default="mcar")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--rates", type=float, nargs="*", default=RATES)
    ap.add_argument("--sensitivity", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.dataset == "adni":
        X, voc, vnames, names, groups, conv = load_adni(a.adni)
        ylab, task, default = conv, "binary", dict(rank=5, T=20, noise=0.04, cal_frac=0.10)
    else:
        X, voc, vnames, names, groups, y = load_uci_full(a.uci)
        ylab, task, default = y, "multiclass", dict(rank=20, T=20, noise=0.04, cal_frac=0.10)
    configs = [("default", {})]
    if a.sensitivity:
        r0 = default["rank"]
        configs = [("rank", {"rank": r}) for r in sorted({max(2, r0 // 2), r0 * 2} - {r0})] + \
                  [("T", {"T": t}) for t in [5, 10, 40]] + [("cal_frac", {"cal_frac": c}) for c in [0.05, 0.20]] + \
                  [("noise", {"noise": s}) for s in [0.02, 0.08]]
    tag = f"{a.dataset}_{a.mode}{'_sens' if a.sensitivity else ''}"
    recs, curves_all = [], []
    for cname, over in configs:
        cfg = {**default, **over}
        for rate in a.rates:
            for seed in a.seeds:
                rows, curves = run_setting(X, voc, groups, ylab, task, rate, seed, cfg, a.mode, extras=not a.sensitivity)
                rows.update({"config": cname, **{f"cfg_{k}": v for k, v in cfg.items()}, "n": X.shape[0], "p": X.shape[1]})
                recs.append(rows)
                curves_all.append({"rate": rate, "seed": seed, "config": cname, **curves})
                print(f"{tag} {cname}{over} rate={rate} seed={seed} {rows['time_total_s']:.0f}s", flush=True)
                pd.DataFrame(recs).to_csv(os.path.join(a.out, f"{tag}.csv"), index=False)
                with open(os.path.join(a.out, f"{tag}_curves.json"), "w") as f:
                    json.dump({"grid": CURVE_GRID.tolist(), "views": vnames, "runs": curves_all}, f)


if __name__ == "__main__":
    main()
