"""Feature-level coverage and original-unit half-widths of RELiT under MCAR (ADNI)."""
import glob, sys, json, numpy as np, pandas as pd
z = np.load('../data_private/adni_features.npz', allow_pickle=True)
X, names = z['X'].astype(float), z['names'].astype(str)
sd = np.nanstd(X, 0)
rows = []
for f in sorted(glob.glob('../results_private/pervalue/adni_mcar_[a-z]_r*_s*.npz')):
    pv = np.load(f)
    rows.append(pd.DataFrame({'j': pv['j'], 'cov': pv['cov_relit'], 'w': pv['w_relit'], 'i': pv['i'],
                              'covg': pv['cov_grp_mice'], 'setting': f}))
t = pd.concat(rows)
per = t.groupby('j').agg(cov=('cov', 'mean'), w=('w', 'mean'))
per['name'] = names[per.index]
per['halfw_orig'] = per.w / 2 * sd[per.index]
print(per.round(3).to_string())
# participant-weighted coverage
print('participant-weighted', t.groupby(['setting','i']).cov.mean().groupby('setting').mean().mean())
