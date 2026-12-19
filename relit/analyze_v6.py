"""Build every number, table and figure of the revised manuscript from the run_v6 outputs.

Usage: python analyze_v6.py <results_dir> <out_dir>
Writes numbers.json (all reported values), tables (LaTeX snippets) and figures (PNG).
Coverage summaries are means across settings of the per-setting coverage, in which every imputed value has
equal weight; 95% confidence intervals resample participants (cluster bootstrap, 2000 replicates) with the
same participant weights applied to every setting of a scenario, so they describe uncertainty from the fixed
cohort's participants, not from the missingness masks.
"""
import glob, json, os, re, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
B = 2000
rng = np.random.default_rng(2026)
NUM = {}


def load(pattern):
    fs = sorted(glob.glob(os.path.join(RES, pattern)))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


adni = {"mcar": load("adni_mcar_[a-z].csv"), "mar": load("adni_mar*.csv"), "real": load("adni_real*.csv"),
        "nodx": load("adni_mcar_nodx*.csv")}
sens = load("adni_mcar_sens*.csv")
uci = load("uci_mcar*.csv")
for k, d in list(adni.items()):
    if d is not None:
        adni[k] = d[d.get("config", "default") == "default"].drop_duplicates(["rate", "seed"]).reset_index(drop=True)
if uci is not None:
    uci = uci.drop_duplicates(["rate", "seed"]).reset_index(drop=True)


def f3(x):
    return f"{x:.3f}"


def pfmt(p):
    return "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}")


def signflip(d, n=20000):
    """Two-sided paired sign-flip permutation test on setting-level differences."""
    d = np.asarray(d, float)
    obs = abs(d.mean())
    s = rng.choice([-1, 1], size=(n, len(d)))
    return float((np.abs((s * d).mean(1)) >= obs - 1e-12).mean())


def paired(df, a, b):
    """Mean difference a-b with 95% bootstrap CI over settings, Wilcoxon and permutation p-values."""
    d = (df[a] - df[b]).values
    bs = [rng.choice(d, len(d)).mean() for _ in range(B)]
    return dict(diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                p_wil=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0, p_perm=signflip(d), n=len(d))


def pct_red(df, a, b):
    """Two summaries of relative width reduction of a versus b: ratio of mean widths, and mean of per-setting reductions."""
    return dict(of_means=float(100 * (1 - df[a].mean() / df[b].mean())),
                mean_of_paired=float(100 * (1 - df[a] / df[b]).mean()))


# ----------------------------------------------------------------------------- per-value data for bootstraps
def pervalue(tag):
    fs = sorted(glob.glob(os.path.join(RES, "pervalue", f"{tag}_r*_s*.npz")))
    return [dict(np.load(f, allow_pickle=True)) for f in fs]


def cluster_ci(pvs, method, n_part, groups=None, which=None):
    """Cluster-bootstrap 95% CI of mean-across-settings coverage (optionally within dx group)."""
    sums, cnts = [], []
    for pv in pvs:
        sel = np.ones(len(pv["i"]), bool) if which is None else (pv["dx"] == which)
        c = pv[f"cov_{method}"][sel].astype(float)
        ii = pv["i"][sel]
        sums.append(np.bincount(ii, c, minlength=n_part))
        cnts.append(np.bincount(ii, minlength=n_part).astype(float))
    S, C = np.array(sums), np.array(cnts)  # settings x participants
    W = rng.multinomial(n_part, np.full(n_part, 1 / n_part), size=B).astype(float)  # B x participants
    est = (W @ S.T) / np.maximum(W @ C.T, 1e-12)  # B x settings
    m = est.mean(1)
    point = float((S.sum(1) / C.sum(1)).mean())
    return point, float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


METH = [("pm_relit", "Per-modality, RELiT imputation"), ("pm_sigma", r"Per-modality, $\sigma$-normalized"),
        ("pm_learned", "Per-modality, learned score"), ("pm_cqr", "Per-modality CQR"),
        ("pm_knn", r"Per-modality, $k$NN"), ("pm_mice", "Per-modality, MICE"),
        ("grp_cqr", r"Group-cond.\ CQR"), ("grp_mice", "Group-cond., MICE"), ("relit", "RELiT")]
ABL = [("relit", "RELiT"), ("relit_det", "Deterministic final imputation"), ("relit_modonly", "Groups by modality only"),
       ("relit_split", "Single pattern-matched split (same imputer)"),
       ("relit_randhide", "Random instead of pattern-matched hiding"), ("relit_mice", "MICE inside RELiT")]
IMP = [("mean", "Mean"), ("knn", r"$k$NN"), ("mice", "MICE"), ("missforest", "MissForest"), ("dae", "Autoencoder"),
       ("relit", "RELiT")]

# ----------------------------------------------------------------------------- accuracy
acc_cols = {"MCAR": adni["mcar"], "Dx-dep.": adni["mar"], "Real": adni["real"], "No dx": adni["nodx"], "UCI": uci}
lines = []
best = {k: min([m for m, _ in IMP if f"rmse_{m}" in d], key=lambda m: d[f"rmse_{m}"].mean())
        for k, d in acc_cols.items() if d is not None}
for m, lab in IMP:
    cells = []
    for k, d in acc_cols.items():
        if d is None or f"rmse_{m}" not in d:
            cells.append("--"); continue
        v = f3(d[f"rmse_{m}"].mean())
        v = r"\textbf{" + v + "}" if best[k] == m else v
        cells.append(f"{v} ({d[f'rmse_{m}'].std():.3f})")
    lines.append(f"    {lab} & " + " & ".join(cells) + r" \\")
open(os.path.join(OUT, "tab_accuracy.tex"), "w").write("\n".join(lines))
NUM["accuracy"] = {k: {m: float(d[f"rmse_{m}"].mean()) for m, _ in IMP if d is not None and f"rmse_{m}" in d}
                   for k, d in acc_cols.items() if d is not None}
NUM["accuracy_tests"] = {}
for k, d in acc_cols.items():
    if d is None:
        continue
    NUM["accuracy_tests"][k] = {m: paired(d, "rmse_relit", f"rmse_{m}") for m, _ in IMP
                                if m != "relit" and f"rmse_{m}" in d}
NUM["accuracy_by_rate"] = {k: d.groupby("rate")[[f"rmse_{m}" for m, _ in IMP if f"rmse_{m}" in d]].mean().round(4)
                           .to_dict() for k, d in [("MCAR", adni["mcar"]), ("UCI", uci)] if d is not None}
NUM["accuracy_by_modality_mcar"] = {m: [float(adni["mcar"][f"rmse_{m}_v{v}"].mean()) for v in range(4)]
                                    for m, _ in IMP if f"rmse_{m}_v0" in adni["mcar"]}

# ----------------------------------------------------------------------------- intervals (ADNI)
pv_tags = {"mcar": "adni_mcar_a", "mar": "adni_mar", "real": "adni_real", "nodx": "adni_mcar_nodx"}
PV = {}
PVPAT = {"mcar": "adni_mcar_[a-z]_r*_s*.npz", "mar": "adni_mar*_r*_s*.npz", "real": "adni_real*_r*_s*.npz",
         "nodx": "adni_mcar_nodx_r*_s*.npz"}
for k, pat in PVPAT.items():
    PV[k] = [dict(np.load(f, allow_pickle=True)) for f in sorted(glob.glob(os.path.join(RES, "pervalue", pat)))]
n_part = 805
lines = []
NUM["intervals"] = {}
for k, title in [("mcar", "MCAR"), ("mar", "Diagnosis-dependent"), ("real", "Simulated real patterns")]:
    d = adni[k]
    if d is None:
        continue
    lines.append(r"    \multicolumn{7}{@{}l}{\textit{" + title + r"}} \\")
    NUM["intervals"][k] = {}
    for m, lab in METH:
        if f"{m}_cov" not in d:
            continue
        r = {x: float(d[f"{m}_{x}"].mean()) for x in ["cov", "width", "cov_gCN", "cov_gMCI", "cov_gAD", "minfeat", "cov_ptw"]}
        r["width_sd"] = float(d[f"{m}_width"].std())
        NUM["intervals"][k][m] = r
        wf = f3(r["width"])
        lines.append(f"    {lab} & {f3(r['cov'])} & {wf} & {f3(r['cov_gCN'])} & {f3(r['cov_gMCI'])} & "
                     f"{f3(r['cov_gAD'])} & {f3(r['minfeat'])} \\\\")
    lines.append(r"    \addlinespace")
open(os.path.join(OUT, "tab_intervals.tex"), "w").write("\n".join(lines[:-1]))

# cluster-bootstrap CIs for RELiT and main comparators
NUM["ci"] = {}
for k in ["mcar", "mar", "real", "nodx"]:
    if not PV[k]:
        continue
    NUM["ci"][k] = {}
    for m in ["relit", "grp_mice", "grp_cqr", "pm_relit", "pm_mice", "relit_split"]:
        if f"cov_{m}" not in PV[k][0]:
            continue
        NUM["ci"][k][m] = {"all": cluster_ci(PV[k], m, n_part)}
        for g in ["CN", "MCI", "AD"]:
            NUM["ci"][k][m][g] = cluster_ci(PV[k], m, n_part, which=g)
# per-rate MAR AD coverage with CIs
NUM["mar_rate"] = {}
if adni["mar"] is not None:
    fs = sorted(glob.glob(os.path.join(RES, "pervalue", "adni_mar*_r*_s*.npz")))
    byrate = {}
    for f in fs:
        rate = float(re.search(r"_r([0-9.]+|nan)_s", os.path.basename(f)).group(1))
        byrate.setdefault(rate, []).append(dict(np.load(f, allow_pickle=True)))
    for rate, pvs in byrate.items():
        NUM["mar_rate"][str(rate)] = {m: cluster_ci(pvs, m, n_part, which="AD")
                                      for m in ["relit", "grp_mice", "grp_cqr", "pm_relit", "pm_mice", "relit_split"]}

# width comparisons
NUM["width_tests"] = {}
for k in ["mcar", "mar", "real"]:
    d = adni[k]
    if d is None:
        continue
    NUM["width_tests"][k] = {}
    for b in ["grp_mice", "grp_cqr", "pm_relit", "pm_mice", "relit_split", "relit_mice", "relit_randhide"]:
        if f"{b}_width" in d:
            NUM["width_tests"][k][b] = {**paired(d, "relit_width", f"{b}_width"), **pct_red(d, "relit_width", f"{b}_width")}
NUM["width_by_rate_mcar"] = adni["mcar"].groupby("rate")[[f"{m}_width" for m in ["relit", "grp_mice", "grp_cqr", "pm_relit", "pm_mice", "relit_split"]]].agg(["mean", "std"]).round(4).to_dict()
NUM["adcov_by_rate_mcar"] = adni["mcar"].groupby("rate")[["relit_cov_gAD", "grp_mice_cov_gAD"]].mean().round(4).to_dict()

# ----------------------------------------------------------------------------- MAR table + flags + realised rates
lines = []
d = adni["mar"]
if d is not None:
    g = d.groupby("rate")
    for m, lab in [("pm_relit", "Per-modality conformal (RELiT imputation)"), ("pm_mice", "Per-modality, MICE imputation"),
                   ("grp_cqr", "Group-conditional CQR"), ("grp_mice", "Group-conditional, MICE imputation"),
                   ("relit_split", "RELiT, single pattern-matched split"), ("relit", "RELiT")]:
        vals = g[f"{m}_cov_gAD"].mean()
        lines.append(f"    {lab} & " + " & ".join(f3(v) for v in vals) + r" \\")
    lines.append(r"    \addlinespace")
    lines.append("    RELiT values with fallback quantile (\\%) & " +
                 " & ".join(f"{100 * v:.1f}" for v in g["relit_flag_frac"].mean()) + r" \\")
    open(os.path.join(OUT, "tab_mar.tex"), "w").write("\n".join(lines))
    NUM["mar_table"] = {m: g[f"{m}_cov_gAD"].mean().round(4).to_dict() for m in
                        ["pm_relit", "pm_mice", "grp_cqr", "grp_mice", "relit_split", "relit"]}
    NUM["mar_flag_frac"] = g["relit_flag_frac"].mean().round(4).to_dict()
# flagged vs unflagged coverage with counts by dx and modality (all scenarios)
NUM["flags"] = {}
for k in ["mcar", "mar", "real"]:
    rows = []
    pat = "adni_mcar_[a-z]_r*_s*.npz" if k == "mcar" else f"adni_{k}*_r*_s*.npz"
    fs = sorted(glob.glob(os.path.join(RES, "pervalue", pat)))
    for f in fs:
        rate = re.search(r"_r([0-9.]+|nan)_s", os.path.basename(f)).group(1)
        pv = dict(np.load(f, allow_pickle=True))
        rows.append(pd.DataFrame({"rate": rate, "dx": pv["dx"], "mod": pv["mod"], "flag": pv["flag_relit"] > 0,
                                  "cov": pv["cov_relit"]}))
    if not rows:
        continue
    t = pd.concat(rows)
    agg = t.groupby(["rate", "flag", "dx", "mod"]).agg(n=("cov", "size"), cov=("cov", "mean")).reset_index()
    agg.to_csv(os.path.join(OUT, f"flags_{k}.csv"), index=False)
    tot = t.groupby(["rate", "flag"]).agg(n=("cov", "size"), cov=("cov", "mean")).reset_index()
    totdx = t.groupby(["rate", "dx"]).agg(n=("cov", "size"), nflag=("flag", "sum")).reset_index()
    NUM["flags"][k] = {"by_rate": tot.to_dict("records"), "by_rate_dx": totdx.to_dict("records")}
# realised missingness
NUM["realised"] = {}
for k in ["mcar", "mar", "real"]:
    d = adni[k]
    if d is None:
        continue
    cols = ["init_prob_mean", "real_block_missing"] + [c for c in d.columns if c.startswith(("init_prob_", "real_block_missing_"))
                                                       and c != "init_prob_mean"]
    NUM["realised"][k] = d.groupby(d.rate.fillna(-1))[sorted(set(cols))].mean().round(4).to_dict("index")
if uci is not None:
    NUM["realised"]["uci"] = uci.groupby("rate")[["real_block_missing"]].mean().round(4).to_dict("index")

# calibration sizes (residual scores and contributing participants per modality x dx)
NUM["calsize"] = {}
for k in ["mcar", "mar", "real"]:
    d = adni[k]
    if d is None:
        continue
    out = {}
    for rate, sub in d.groupby(d.rate.fillna(-1)):
        acc = {}
        for js in sub.calsize:
            for key, (ns, npart, fl) in json.loads(js).items():
                acc.setdefault(key, []).append((ns, npart, fl))
        out[str(rate)] = {key: [float(np.mean([a[0] for a in v])), float(np.mean([a[1] for a in v])),
                               float(np.mean([a[2] > 0 for a in v]))] for key, v in acc.items()}
    NUM["calsize"][k] = out
    NUM.setdefault("n_cal", {})[k] = d.groupby(d.rate.fillna(-1))[["n_cal_values", "n_cal_participants", "n_eligible",
                                                                      "n_split_cal_values", "n_test_values",
                                                                      "n_test_participants"]].mean().round(1).to_dict("index")

# pattern frequencies: test vs calibration within dx (real-pattern scenario and others)
NUM["patterns"] = {}
for k in ["real", "mar", "mcar"]:
    d = adni[k]
    if d is None:
        continue
    res = {}
    for rate, sub in d.groupby(d.rate.fillna(-1)):
        T, C = {}, {}
        for js in sub.patterns:
            pj = json.loads(js)
            for key, v in pj["test"].items():
                T[key] = T.get(key, 0) + v
            for key, v in pj["cal"].items():
                C[key] = C.get(key, 0) + v
        per = {}
        for g in ["CN", "MCI", "AD"]:
            keys = sorted({x.split("|")[1] for x in list(T) + list(C) if x.startswith(g + "|")})
            t = np.array([T.get(f"{g}|{x}", 0) for x in keys], float)
            c = np.array([C.get(f"{g}|{x}", 0) for x in keys], float)
            tp, cp = t / max(t.sum(), 1), c / max(c.sum(), 1)
            per[g] = {"tv": float(0.5 * np.abs(tp - cp).sum()),
                      "rows": {x: [float(a), float(b)] for x, a, b in zip(keys, tp, cp)}, "n_test": float(t.sum()),
                      "n_cal": float(c.sum())}
        res[str(rate)] = per
    NUM["patterns"][k] = res

# ----------------------------------------------------------------------------- ablations
NUM["ablation"] = {}
for k in ["mcar", "mar", "real"]:
    d = adni[k]
    if d is None:
        continue
    NUM["ablation"][k] = {m: {x: float(d[f"{m}_{x}"].mean()) for x in ["cov", "width", "cov_gAD", "minfeat"]}
                          for m, _ in ABL if f"{m}_cov" in d}
lines = []
for m, lab in ABL:
    cells = []
    for k in ["mcar", "mar", "real"]:
        a = NUM["ablation"].get(k, {}).get(m)
        cells += ["--", "--"] if a is None else [f3(a["cov_gAD"]), f3(a["width"])]
    lines.append(f"    {lab} & " + " & ".join(cells) + r" \\")
open(os.path.join(OUT, "tab_ablation.tex"), "w").write("\n".join(lines))
if adni["mar"] is not None:
    NUM["ablation_mar_by_rate"] = adni["mar"].groupby("rate")[[f"{m}_cov_gAD" for m, _ in ABL if f"{m}_cov_gAD" in adni["mar"]]].mean().round(4).to_dict()
NUM["alpha_levels"] = {k: {a: float(adni[k][f"relit_cov_a{a}"].mean()) for a in ["05", "20"]} for k in ["mcar"]}

# ----------------------------------------------------------------------------- UCI intervals
if uci is not None:
    NUM["uci"] = {m: {x: float(uci[f"{m}_{x}"].mean()) for x in ["cov", "width", "minfeat"]}
                  for m in ["relit", "relit_split", "grp_mice", "grp_cqr", "pm_relit", "pm_mice", "relit_randhide"]
                  if f"{m}_cov" in uci}
    NUM["uci_tests"] = {b: {**paired(uci, "relit_width", f"{b}_width"), **pct_red(uci, "relit_width", f"{b}_width")}
                        for b in ["grp_mice", "grp_cqr", "relit_split"]}
    NUM["uci_group_cov_range"] = [float(min(uci[f"relit_cov_g{g}"].mean() for g in range(10))),
                                  float(max(uci[f"relit_cov_g{g}"].mean() for g in range(10)))]

# ----------------------------------------------------------------------------- reliability
SIG = [("sigma", r"Instability $\sigma$"), ("deviation", "Deviation from mean"), ("fitresidual", "Fit residual"),
       ("fewobs", "Observed modalities"), ("learned", "Learned score")]
lines = []
NUM["reliability"] = {}
for s, lab in SIG:
    cells = []
    for nm, d in [("adni", adni["mcar"]), ("uci", uci)]:
        if d is None:
            cells += ["--"] * 3; continue
        r, e, red = d[f"{s}_spearman"].mean(), d[f"{s}_eaurc"].mean(), d[f"{s}_red50"].mean()
        NUM["reliability"].setdefault(nm, {})[s] = [float(r), float(e), float(red)]
        cells += [f"${r:.2f}$", f"{e:.3f}", f"${red:.1f}\\%$"]
    lines.append(f"    {lab} & " + " & ".join(cells) + r" \\")
open(os.path.join(OUT, "tab_reliability.tex"), "w").write("\n".join(lines))
NUM["learned_alt"] = {nm: {a: [float(d[f"learned_{a}_{x}"].mean()) for x in ["spearman", "eaurc", "red50"]]
                           for a in ["rf", "mlp", "ridge"] if f"learned_{a}_spearman" in d}
                      for nm, d in [("adni", adni["mcar"]), ("uci", uci)] if d is not None}
NUM["reliability_real"] = {s: float(adni["real"][f"{s}_spearman"].mean()) for s, _ in SIG} if adni["real"] is not None else {}

# ----------------------------------------------------------------------------- downstream
DS = [("mean", "Mean imputation"), ("knn", r"$k$NN imputation"), ("mice", "MICE"), ("missforest", "MissForest"),
      ("dae", "Autoencoder (MIDA-style)"), ("relit", "RELiT"), ("complete", "Complete data")]
lines = []
NUM["downstream"] = {}
for m, lab in DS:
    cells = []
    for nm, d in [("adni", adni["mcar"]), ("uci", uci)]:
        if d is None or f"ds_{m}" not in d:
            cells += ["--", "--"]; continue
        NUM["downstream"].setdefault(nm, {})[m] = [float(d[f"ds_{m}"].mean()), float(d[f"ds_{m}"].std()),
                                                   float(d[f"brier_{m}"].mean()), float(d[f"brier_{m}"].std())]
        cells += [f"{d[f'ds_{m}'].mean():.3f} ({d[f'ds_{m}'].std():.3f})", f"{d[f'brier_{m}'].mean():.3f}"]
    lines.append(f"    {lab} & " + " & ".join(cells) + r" \\")
open(os.path.join(OUT, "tab_downstream.tex"), "w").write("\n".join(lines))
dm = adni["mcar"]
if "ds_relit_narrow80" in dm:
    NUM["selective"] = [float(dm["ds_relit_narrow80"].mean()), float(dm["ds_relit_random80"].mean())]
NUM["downstream_tests"] = {nm: {m: paired(d, "ds_relit", f"ds_{m}") for m in ["mice", "mean", "knn", "missforest", "dae"]
                                if f"ds_{m}" in d} for nm, d in [("adni", adni["mcar"]), ("uci", uci)] if d is not None}

# ----------------------------------------------------------------------------- sensitivity
if sens is not None:
    order = ["default", "lam0.05", "lam0.20", "T5", "T10", "T40", "eps0.02", "eps0.08", "K3", "K10", "r5", "r20"]
    labs = {"default": "Default", "lam0.05": r"$\lambda_{\text{rel}}=0.05$", "lam0.20": r"$\lambda_{\text{rel}}=0.20$",
            "T5": "$T=5$", "T10": "$T=10$", "T40": "$T=40$", "eps0.02": r"$\epsilon=0.02$", "eps0.08": r"$\epsilon=0.08$",
            "K3": "$K=3$", "K10": "$K=10$", "r5": "$r=5$", "r20": "$r=20$"}
    g = sens.groupby("config")[["rmse_relit", "relit_cov", "relit_width", "relit_cov_gAD"]].mean()
    lines = [f"    {labs[c]} & {f3(g.loc[c, 'rmse_relit'])} & {f3(g.loc[c, 'relit_cov'])} & {f3(g.loc[c, 'relit_width'])} & "
             f"{f3(g.loc[c, 'relit_cov_gAD'])} \\\\" for c in order if c in g.index]
    open(os.path.join(OUT, "tab_sensitivity.tex"), "w").write("\n".join(lines))
    NUM["sensitivity"] = g.round(4).to_dict("index")
    NUM["sensitivity_n"] = int(sens.groupby("config").size().min())

# ----------------------------------------------------------------------------- runtime and misc
NUM["runtime"] = {nm: {c: float(d[c].mean()) for c in d.columns if c.startswith("time_")}
                  for nm, d in [("adni", adni["mcar"]), ("uci", uci)] if d is not None}
NUM["n_settings"] = {k: int(len(d)) for k, d in {**adni, "uci": uci}.items() if d is not None}

# ----------------------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {"pm_relit": "#9aa5b1", "pm_mice": "#c4b28f", "grp_cqr": "#8fb3c4", "grp_mice": "#d08c60", "relit_split": "#8a7fb8",
       "relit": "#b5332e"}
NAMES = {"pm_relit": "Per-modality (RELiT imp.)", "pm_mice": "Per-modality (MICE)", "grp_cqr": "Group-cond. CQR",
         "grp_mice": "Group-cond. MICE", "relit_split": "RELiT, single split", "relit": "RELiT"}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, (k, title) in zip(axes, [("mcar", "MCAR"), ("mar", "Diagnosis-dependent"), ("real", "Simulated real patterns")]):
    if k not in NUM["ci"]:
        continue
    ms = [m for m in ["pm_relit", "pm_mice", "grp_cqr", "grp_mice", "relit_split", "relit"] if m in NUM["ci"][k]]
    wdt = 0.8 / len(ms)
    for a, m in enumerate(ms):
        for b, gname in enumerate(["CN", "MCI", "AD"]):
            pt, lo, hi = NUM["ci"][k][m][gname]
            ax.bar(b + (a - len(ms) / 2 + 0.5) * wdt, pt, wdt, color=COL[m], label=NAMES[m] if b == 0 else None)
            ax.errorbar(b + (a - len(ms) / 2 + 0.5) * wdt, pt, yerr=[[pt - lo], [hi - pt]], fmt="none", ecolor="k",
                        elinewidth=0.6, capsize=1)
    ax.axhline(0.9, color="k", ls="--", lw=0.7)
    ax.set_xticks(range(3)); ax.set_xticklabels(["CN", "MCI", "AD"]); ax.set_title(title, fontsize=9)
    ax.set_ylim(0.5, 1.0)
axes[0].set_ylabel("Coverage of 90% intervals")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_group_coverage.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
for ax, (nm, d) in zip(axes, [("ADNI", adni["mcar"]), ("UCI Multiple Features", uci)]):
    if d is None:
        continue
    for m in ["pm_relit", "grp_cqr", "grp_mice", "relit_split", "relit"]:
        if f"{m}_width" not in d:
            continue
        g = d.groupby("rate")[f"{m}_width"]
        ax.errorbar(g.mean().index * 100, g.mean().values, yerr=g.std().values, marker="o", ms=3, lw=1.2, capsize=2,
                    color=COL[m], label=NAMES[m])
    ax.set_xlabel("Initial masking probability (%)"); ax.set_title(nm, fontsize=9); ax.set_xticks([10, 30, 50, 70])
axes[0].set_ylabel("Mean interval width (SD units)")
axes[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_width.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
for ax, (nm, fn) in zip(axes, [("ADNI", "adni_mcar_[a-z]_curves.json"), ("UCI Multiple Features", "uci_mcar*_curves.json")]):
    runs = []
    for f in sorted(glob.glob(os.path.join(RES, fn))):
        j = json.load(open(f)); grid = j["grid"]; runs += j["runs"]
    if not runs:
        continue
    for s, lab, c in [("oracle", "Oracle", "k"), ("learned", "Learned score", "#b5332e"), ("sigma", "Instability", "#8fb3c4"),
                      ("fitresidual", "Fit residual", "#c4b28f"), ("random", "Random", "#9aa5b1")]:
        ax.plot(np.array(grid) * 100, np.mean([r[s] for r in runs], 0), label=lab, color=c, lw=1.2,
                ls="--" if s in ("oracle", "random") else "-")
    ax.set_xlabel("Values retained (%)"); ax.set_title(nm, fontsize=9)
axes[0].set_ylabel("MAE of retained values"); axes[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_risk_coverage.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

def _clean(o):
    if isinstance(o, dict):
        return {("|".join(map(str, k)) if isinstance(k, tuple) else str(k)): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


NUM = _clean(NUM)
json.dump(NUM, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, default=float)
print("done; settings:", NUM["n_settings"])

# ----------------------------------------------------------------------------- extra tables: realised rates, calibration sizes
lines = []
for k, lab in [("mcar", "MCAR"), ("mar", "Dx-dep.")]:
    for rate, r in NUM["realised"].get(k, {}).items():
        lines.append(f"    {lab} & {100 * float(rate):.0f}\\% & " +
                     " & ".join(f"{r.get(f'init_prob_{g}', np.nan):.2f}" for g in ["CN", "MCI", "AD"]) + " & " +
                     " & ".join(f"{r[f'real_block_missing_{g}']:.3f}" for g in ["CN", "MCI", "AD"]) +
                     f" & {r['real_block_missing']:.3f} \\\\")
for rate, r in NUM["realised"].get("real", {}).items():
    lines.append("    Real patterns & -- & -- & -- & -- & " + " & ".join(f"{r[f'real_block_missing_{g}']:.3f}" for g in ["CN", "MCI", "AD"]) +
                 f" & {r['real_block_missing']:.3f} \\\\")
open(os.path.join(OUT, "tab_realised.tex"), "w").write("\n".join(lines))
MODN = ["Clinical", "Amyloid PET", "FDG-PET", "CSF"]
cols = [("mcar", "0.3"), ("mcar", "0.7"), ("mar", "0.5"), ("mar", "0.7"), ("real", "-1.0")]
lines = []
for v in range(4):
    for g in ["CN", "MCI", "AD"]:
        cells = []
        for k, rate in cols:
            c = NUM["calsize"].get(k, {}).get(rate, {}).get(f"{v}|{g}")
            cells.append("--" if c is None else (f"{c[0]:.0f} ({c[1]:.1f})" if c[1] < 10 else f"{c[0]:.0f} ({c[1]:.0f})"))
        lines.append(f"    {MODN[v] if g == 'CN' else ''} & {g} & " + " & ".join(cells) + r" \\")
    if v < 3:
        lines.append(r"    \addlinespace")
open(os.path.join(OUT, "tab_calsize.tex"), "w").write("\n".join(lines))
print("extra tables written")
