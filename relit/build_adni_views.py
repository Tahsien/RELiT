"""Build the four baseline ADNI views (clinical, amyloid PET, FDG-PET, CSF) from ADNIMERGE2.

Usage:
    python build_adni_views.py <ADNIMERGE2/data dir> <output .npz> [n_subset | all]

The output contains participant-level feature matrices only. It is derived from
ADNI data and must not be shared outside the ADNI data use agreement.
"""
import sys
import numpy as np
import pandas as pd
import pyreadr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SUBSET_SEED = 2026
N_SUBSET = 360


def load(data_dir, name):
    return list(pyreadr.read_r(f"{data_dir}/{name}.rda").values())[0]


def baseline(df, col="VISCODE2", codes=("bl", "sc")):
    d = df[df[col].astype(str).isin(codes)].copy()
    d["RID"] = d["RID"].astype(int)
    # prefer 'bl' over 'sc' when both exist
    d["_ord"] = d[col].astype(str).map({"bl": 0, "sc": 1}).fillna(2)
    return d.sort_values(["RID", "_ord"]).drop_duplicates("RID").set_index("RID")


def num(df, cols):
    return df[cols].apply(pd.to_numeric, errors="coerce")


def conversion_labels(dx_all, rids, horizon=36):
    """MCI-to-dementia conversion within `horizon` months: 1 converter, 0 stable, -1 not MCI/unknown."""
    d = dx_all.copy()
    d["RID"] = d["RID"].astype(int)
    vc = d["VISCODE2"].astype(str)
    month = np.where(vc.isin(["bl", "sc"]), 0, pd.to_numeric(vc.str.extract(r"m(\d+)")[0], errors="coerce"))
    d["month"] = month
    d["dx"] = d["DIAGNOSIS"].astype(str)
    out = {}
    for r in rids:
        g = d[(d.RID == r) & d.month.notna()]
        base = g[g.month == 0]["dx"]
        if not (base == "MCI").any():
            out[r] = -1
            continue
        early = g[(g.month > 0) & (g.month <= horizon)]
        if (early["dx"] == "Dementia").any():
            out[r] = 1
        elif ((g.month >= horizon) & (g.dx != "Dementia")).any():
            out[r] = 0
        else:
            out[r] = -1
    return np.array([out[r] for r in rids])


def main(data_dir, out_path, n_subset=N_SUBSET):
    mm = baseline(load(data_dir, "MMSE"))
    ad = baseline(load(data_dir, "ADAS"))
    fa = baseline(load(data_dir, "FAQ"))
    cd = baseline(load(data_dir, "CDR"))
    am = baseline(load(data_dir, "UCBERKELEY_AMY_6MM"), codes=("bl",))
    fd_raw = load(data_dir, "UCBERKELEYFDG_8mm")
    cs = baseline(load(data_dir, "UPENNBIOMK_MASTER"), col="VISCODE", codes=("bl",))
    dx = baseline(load(data_dir, "DXSUM"))

    # FDG: one row per ROI -> wide (MEAN, MAX, STDEV for MetaROI and Top50PonsVermis)
    fdb = fd_raw[fd_raw["VISCODE2"].astype(str) == "bl"].copy()
    fdb["RID"] = fdb["RID"].astype(int)
    fd = fdb.pivot_table(index="RID", columns="ROINAME", values=["MEAN", "MAX", "STDEV"], aggfunc="first")
    fd.columns = [f"{a}_{b}" for a, b in fd.columns]

    # Cohort: all four views at baseline, with a baseline FAQ total (809 -> 807)
    rids = set(mm.index) & set(ad.index) & set(fa.index) & set(cd.index) & set(am.index) & set(fd.index) & set(cs.index)
    faq_ok = set(num(fa, ["FAQTOTAL"]).dropna().index)
    rids = sorted(rids & faq_ok)

    clin = pd.concat([num(mm, ["MMSCORE"]), num(ad, ["TOTSCORE", "TOTAL13"]), num(fa, ["FAQTOTAL"]),
                      num(cd, ["CDGLOBAL", "CDRSB"])], axis=1).loc[rids]
    suvr_cols = [c for c in am.columns if c.endswith("_SUVR")]
    amy = num(am, suvr_cols).loc[rids]
    fdg = fd.loc[rids].apply(pd.to_numeric, errors="coerce")
    csf = num(cs, ["ABETA", "TAU", "PTAU"]).loc[rids]
    diag = dx["DIAGNOSIS"].astype(str).reindex(rids)

    lab = diag.values
    if n_subset is None:
        idx = np.arange(len(rids))
    else:
        # Stratified subset by baseline diagnosis (proportional allocation)
        rng = np.random.default_rng(SUBSET_SEED)
        classes, counts = np.unique(lab, return_counts=True)
        alloc = np.floor(counts / counts.sum() * n_subset).astype(int)
        for i in np.argsort(-(counts / counts.sum() * n_subset - alloc))[: n_subset - alloc.sum()]:
            alloc[i] += 1
        idx = np.sort(np.concatenate([rng.choice(np.where(lab == c)[0], a, replace=False) for c, a in zip(classes, alloc)]))
    amy_imputed = np.isnan(amy.values[idx][:, np.isnan(amy.values[idx]).mean(0) <= 0.5]).any(axis=1)
    conv = conversion_labels(load(data_dir, "DXSUM"), list(np.array(rids)[idx]))

    views, names, info = [], ["clinical", "amyloid_pet", "fdg_pet", "csf"], {}
    for name, df in zip(names, [clin, amy, fdg, csf]):
        X = df.values[idx].astype(float)
        # drop features missing for more than 50% of participants (e.g. sparse amyloid regions)
        keep = np.isnan(X).mean(axis=0) <= 0.50
        info[f"{name}_dropped_sparse_features"] = int((~keep).sum())
        X = X[:, keep]
        n_imp = int(np.isnan(X).sum())
        complete_cols = ~np.isnan(X).any(axis=0)
        if name == "amyloid_pet" and complete_cols.sum() >= 2:
            # participants lacking regional SUVRs: predict each region from the always-available
            # summary SUVRs with a linear model fitted on participants with complete regional data
            from sklearn.linear_model import LinearRegression
            Xc = X[:, complete_cols]
            rows_ok = ~np.isnan(X).any(axis=1)
            for j in np.where(~complete_cols)[0]:
                miss = np.isnan(X[:, j])
                if miss.any():
                    reg = LinearRegression().fit(Xc[rows_ok], X[rows_ok, j])
                    X[miss, j] = reg.predict(Xc[miss])
        # within-view median imputation of any remaining isolated missing values
        med = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), med, X)
        X = X[:, np.nanstd(X, axis=0) > 0]
        if name == "amyloid_pet":
            Z = StandardScaler().fit_transform(X)
            pca = PCA(n_components=0.90, svd_solver="full").fit(Z)
            X = pca.transform(Z)
            info["amyloid_raw_features"] = len(suvr_cols)
        views.append(X)
        info[f"{name}_features"] = X.shape[1]
        info[f"{name}_imputed_values"] = n_imp

    y = lab[idx]
    np.savez(out_path, *views, y=y, rids=np.array(rids)[idx], names=np.array(names), cohort_rids=np.array(rids),
             amy_imputed=amy_imputed, conversion=conv)
    print("amyloid regional values imputed for", int(amy_imputed.sum()), "participants")
    print("MCI conversion labels (36 mo):", dict(zip(*np.unique(conv, return_counts=True))))
    print("cohort:", len(rids), "dx counts:", dict(zip(*np.unique(lab, return_counts=True))))
    print("subset:", len(idx), "dx counts:", dict(zip(*np.unique(y, return_counts=True))))
    print(info)


if __name__ == "__main__":
    n = N_SUBSET
    if len(sys.argv) > 3:
        n = None if sys.argv[3] == "all" else int(sys.argv[3])
    main(sys.argv[1], sys.argv[2], n)
