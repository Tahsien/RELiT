"""Build the baseline ADNI feature matrix (four modalities) for feature-level imputation.

Usage:
    python build_adni_features.py <ADNIMERGE2/data dir> <output .npz>

Cohort: participants with all four modalities at baseline and a baseline FAQ total.
No preprocessing imputation is applied: the few raw values that are genuinely missing stay NaN
and are excluded from evaluation. The output is derived ADNI data and must remain private.
"""
import sys
import numpy as np
import pandas as pd
import pyreadr

from build_adni_views import load, baseline, num, conversion_labels

FEATURES = [
    ("clinical", "MMSE", "MMSE", "MMSCORE"),
    ("clinical", "ADAS-Cog 11", "ADAS", "TOTSCORE"),
    ("clinical", "ADAS-Cog 13", "ADAS", "TOTAL13"),
    ("clinical", "FAQ", "FAQ", "FAQTOTAL"),
    ("clinical", "CDR global", "CDR", "CDGLOBAL"),
    ("clinical", "CDR-SB", "CDR", "CDRSB"),
    ("amyloid", "Amyloid SUVR (whole cerebellum)", "AMY", "SUMMARY_SUVR"),
    ("amyloid", "Amyloid SUVR (composite reference)", "AMY", "COMPOSITE_REF_SUVR"),
    ("fdg", "FDG meta-ROI mean", "FDG", "MEAN_MetaROI"),
    ("fdg", "FDG meta-ROI max", "FDG", "MAX_MetaROI"),
    ("fdg", "FDG meta-ROI SD", "FDG", "STDEV_MetaROI"),
    ("fdg", "FDG pons-vermis mean", "FDG", "MEAN_Top50PonsVermis"),
    ("fdg", "FDG pons-vermis max", "FDG", "MAX_Top50PonsVermis"),
    ("fdg", "FDG pons-vermis SD", "FDG", "STDEV_Top50PonsVermis"),
    ("csf", "CSF Abeta42", "CSF", "ABETA"),
    ("csf", "CSF total tau (log)", "CSF", "TAU"),
    ("csf", "CSF p-tau181 (log)", "CSF", "PTAU"),
]


def main(data_dir, out_path):
    src = {
        "MMSE": baseline(load(data_dir, "MMSE")),
        "ADAS": baseline(load(data_dir, "ADAS")),
        "FAQ": baseline(load(data_dir, "FAQ")),
        "CDR": baseline(load(data_dir, "CDR")),
        "AMY": baseline(load(data_dir, "UCBERKELEY_AMY_6MM"), codes=("bl",)),
        "CSF": baseline(load(data_dir, "UPENNBIOMK_MASTER"), col="VISCODE", codes=("bl",)),
    }
    fd = load(data_dir, "UCBERKELEYFDG_8mm")
    fd = fd[fd["VISCODE2"].astype(str) == "bl"].copy()
    fd["RID"] = fd["RID"].astype(int)
    fdw = fd.pivot_table(index="RID", columns="ROINAME", values=["MEAN", "MAX", "STDEV"], aggfunc="first")
    fdw.columns = [f"{a}_{b}" for a, b in fdw.columns]
    src["FDG"] = fdw
    dx = baseline(load(data_dir, "DXSUM"))

    rids = set.intersection(*[set(src[k].index) for k in src])
    rids = sorted(rids & set(num(src["FAQ"], ["FAQTOTAL"]).dropna().index))

    cols = []
    for view, label, s, c in FEATURES:
        x = pd.to_numeric(src[s][c], errors="coerce").reindex(rids).astype(float)
        if c in ("TAU", "PTAU"):
            x = np.log(x)
        cols.append(x.values)
    X = np.column_stack(cols)
    views = np.array([f[0] for f in FEATURES])
    names = np.array([f[1] for f in FEATURES])
    y = dx["DIAGNOSIS"].astype(str).reindex(rids).replace({"Dementia": "AD"}).values
    conv = conversion_labels(load(data_dir, "DXSUM"), rids)
    np.savez(out_path, X=X, views=views, names=names, y=y, conversion=conv, rids=np.array(rids))
    print("participants:", len(rids), dict(zip(*np.unique(y, return_counts=True))))
    print("raw missing values per feature:", dict(zip(names, np.isnan(X).sum(0).tolist())))
    print("conversion labels:", dict(zip(*np.unique(conv, return_counts=True))))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
