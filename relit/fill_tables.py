"""Insert the generated table bodies into results_new.tex and splice the Results section into main.tex.

Usage: python fill_tables.py <analysis_dir> <paper_dir>
"""
import os, sys

A, P = sys.argv[1], sys.argv[2]
res = open(os.path.join(P, "results_new.tex")).read()
for tok, fn in [("@@TAB_ACCURACY@@", "tab_accuracy.tex"), ("@@TAB_INTERVALS@@", "tab_intervals.tex"),
                ("@@TAB_ABLATION@@", "tab_ablation.tex"), ("@@TAB_MAR@@", "tab_mar.tex"),
                ("@@TAB_REALISED_BODY@@", "tab_realised.tex"), ("@@TAB_CALSIZE_BODY@@", "tab_calsize.tex"),
                ("@@TAB_RELIABILITY@@", "tab_reliability.tex"), ("@@TAB_DOWNSTREAM@@", "tab_downstream.tex"),
                ("@@TAB_SENS@@", "tab_sensitivity.tex")]:
    res = res.replace(tok, open(os.path.join(A, fn)).read().rstrip())
main = open(os.path.join(P, "main.tex")).read()
i = main.index(r"\subsection{Imputation accuracy}")
j = main.index(r"\section{Discussion}")
main = main[:i] + res.rstrip() + "\n\n\n% =====================================================================\n" + main[j:]
open(os.path.join(P, "main_filled.tex"), "w").write(main)
left = sorted(set(t for t in main.split("@@")[1::2]))
print("remaining tokens:", left)
