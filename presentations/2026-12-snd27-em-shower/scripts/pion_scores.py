import sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, xgboost as xgb
B, out = sys.argv[1], sys.argv[2]
d = dict(np.load(B + '/events.npz', allow_pickle=False))
names = json.load(open(B + '/shower/summary.json'))['features']
X = np.column_stack([d[n] for n in names]).astype(float); X[X <= -900] = np.nan
m = xgb.XGBClassifier(); m.load_model(B + '/shower/model.json')
s = m.predict_proba(X)[:, 1]
MC = 'testbeam_mc_2024'; test = (d['domain'] == MC) & (d['split'] >= 0.5)
bins = np.linspace(0, 1, 41)
def sel(dom, pdg, e):
    k = (d['domain'] == dom) & (d['pdg'] == pdg) & (d['energy'] == e)
    return k & test if dom == MC else k
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
def h(ax, k, lab, **kw):
    if k.sum(): ax.hist(s[k], bins=bins, histtype='step', density=True, lw=1.6, label='%s (N=%d, <s>=%.3f)' % (lab, k.sum(), s[k].mean()), **kw)
ax = axes[0]
for e, c in zip((100., 150., 180., 200.), ('#9ecae1', '#4292c6', '#2171b5', '#08306b')):
    h(ax, sel(MC, 211, e), 'MC $\\pi$ %g GeV' % e, color=c)
h(ax, sel(MC, 11, 150.), 'MC e 150 GeV', color='tab:orange', ls='--')
ax.set_title('Pions, MC 2024 W (test half)')
ax = axes[1]
h(ax, sel(MC, 211, 180.), 'MC $\\pi$ 180 GeV', color='#2171b5')
h(ax, sel('testbeam_data_2024', 211, 180.), 'data 2024 W $\\pi$ 180', color='black')
for e, c in zip((100., 140., 180.), ('#fdae6b', '#e6550d', '#a63603')):
    h(ax, sel('testbeam_data_2023_h8', 211, e), 'data 2023 Fe $\\pi$ %g' % e, color=c, ls=':')
ax.set_title('Pions, data vs MC')
for ax in axes:
    ax.set_yscale('log'); ax.set_xlabel('BDT score'); ax.set_ylabel('Normalised'); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(out, dpi=200)
for dom in (MC, 'testbeam_data_2024', 'testbeam_data_2023_h8'):
    for e in sorted(set(d['energy'][(d['domain'] == dom) & (d['pdg'] == 211)])):
        k = sel(dom, 211, e); print(dom, e, k.sum(), round(float(s[k].mean()), 4), 'frac>0.836:', round(float((s[k] > 0.8358).mean()), 4))
