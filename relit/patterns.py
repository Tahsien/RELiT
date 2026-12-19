"""Empirical baseline modality-availability patterns of ADNI-GO/ADNI-2 participants, by diagnosis."""
import sys, numpy as np, pandas as pd
from build_adni_views import load, baseline, num
d = sys.argv[1]
dx = baseline(load(d, "DXSUM"))
dx = dx[dx["ORIGPROT"].astype(str).isin(["ADNIGO", "ADNI2"])]
dg = dx["DIAGNOSIS"].astype(str).replace({"Dementia": "AD"})
rids = dg[dg.isin(["CN", "MCI", "AD"])].index
mm = baseline(load(d, "MMSE")); fa = baseline(load(d, "FAQ"))
am = baseline(load(d, "UCBERKELEY_AMY_6MM"), codes=("bl",))
cs = baseline(load(d, "UPENNBIOMK_MASTER"), col="VISCODE", codes=("bl",))
fd = load(d, "UCBERKELEYFDG_8mm"); fd = set(fd[fd["VISCODE2"].astype(str) == "bl"]["RID"].astype(int))
C = set(num(mm, ["MMSCORE"]).dropna().index)
pat = pd.DataFrame({"C": [r in C for r in rids], "A": [r in am.index for r in rids],
                    "F": [r in fd for r in rids], "S": [r in cs.index for r in rids], "dx": dg[rids].values}, index=rids)
pat["key"] = pat[["C","A","F","S"]].astype(int).astype(str).agg("".join, axis=1)
tab = pd.crosstab(pat.key, pat.dx)[["CN","MCI","AD"]]
tab["All"] = tab.sum(1); print(tab.sort_values("All", ascending=False)); print("total", tab.All.sum())
tab.to_csv(sys.argv[2])
