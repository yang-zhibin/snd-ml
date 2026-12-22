#!/usr/bin/env python3
"""Section 2 of testing_feature_value.md: how well does each feature separate nue CC from NC on its own?

Signal: CC nue. Background: NC nue + NC numu (original physics weights, 20 fb^-1).
Preselection: 0 <= count_ds <= 6. CC numu is not used here (it is tracked in section 5).

Every curve uses the same events: those with a valid value of *all* features (missing values such as
-999 are counted per class and excluded; valid zeros are kept). Cut direction, binning and the frozen
70% threshold are fixed on the development half (split < 0.5); AUC, ROC and NC acceptance are reported
on the held-out half (split >= 0.5). The feature list was chosen after looking at plots of the full
sample, so the result is labelled exploratory.

Outputs in --output: distributions.{pdf,png} (one panel per feature, weighted unit-area nue CC vs NC,
held-out half, common bin edges), roc.{pdf,png} (NC efficiency on x, signal efficiency on y, AUC in the
legend), ranking.csv, validity.csv, summary.json.

Run from the repository root in the LCG environment:
  set +u; source snakemake/envs/env_lcg.sh; export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
  python3 feature_production/notes/single_feature.py \
      --run /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/yield-20fb-v13-width-all \
      --output /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/study-section2
The first run reads all sources from EOS and writes <output>/events.npz (reused afterwards).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import bdt_cc_nue as reader  # noqa: E402

# Feature, label, validity test. Order = plotting order (reference D first).
FEATURES = [
    ('density_sndsw_scifi', 'SND density D', lambda x: x >= 0),
    ('silvia__scifi_horizontal_cluster1_density_fraction', 'H cluster 1 density fraction F', lambda x: (x >= 0) & (x <= 1)),
    ('silvia__scifi_vertical_cluster1_density_fraction', 'V cluster 1 density fraction', lambda x: (x >= 0) & (x <= 1)),
    ('silvia__scifi_horizontal_cluster1_width', 'H cluster 1 width', lambda x: x >= 1),
    ('silvia__scifi_vertical_cluster1_width', 'V cluster 1 width', lambda x: x >= 1),
    ('scifi_cluster_qdc_per_hit', 'Cluster QDC per hit', lambda x: x > -900),
]
SIGNAL, NC = (0,), (2, 3)  # reader.NAMES = CC_nue, CC_numu, NC_nue, NC_numu


def roc(y, s, w):
    """NC efficiency (x) and signal efficiency (y) for cuts 'score >= t', higher score = signal."""
    from sklearn.metrics import roc_curve
    b, e, t = roc_curve(y, s, sample_weight=w, drop_intermediate=False)
    return b, e, t


def nc_at(y, s, w, target):
    b, e, _ = roc(y, s, w)
    return float(np.interp(target, e, b))


def auc(y, s, w):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s, sample_weight=w))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True, help='v13 yield run (plan.json, plots/normalization.json)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--target', type=float, default=0.70, help='signal efficiency of the comparison (proposal: 0.70)')
    p.add_argument('--bins', type=int, default=40)
    p.add_argument('--bootstrap', type=int, default=200, help='replicas for the statistical uncertainty')
    a = p.parse_args()

    reader.FEATURES = {f: reader.KNOWN[f] for f, _, _ in FEATURES}
    ev = reader.load(a.run.resolve(), a.output / 'events.npz')
    g, ds, w, split = ev['group'], ev['count_ds'], ev['weight'], ev['split']
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('check the physics weights')

    pre = np.isin(g, SIGNAL + NC) & (ds >= 0) & (ds <= 6)
    y = np.isin(g, SIGNAL)
    valid = {f: np.isfinite(ev[f]) & test(ev[f]) for f, _, test in FEATURES}
    common = pre & np.logical_and.reduce(list(valid.values()))

    # Validity per feature and class (raw counts and weight at 20 fb^-1).
    rows = []
    for f, label, _ in FEATURES:
        for cls, m in (('CC nue', pre & y), ('NC', pre & ~y)):
            rows.append(dict(feature=f, cls=cls, events=int(m.sum()), invalid=int((m & ~valid[f]).sum()),
                             weight=float(w[m].sum()), invalid_weight=float(w[m & ~valid[f]].sum())))
    for cls, m in (('CC nue', pre & y), ('NC', pre & ~y)):
        rows.append(dict(feature='ALL (common sample)', cls=cls, events=int(m.sum()), invalid=int((m & ~common).sum()),
                         weight=float(w[m].sum()), invalid_weight=float(w[m & ~common].sum())))
    a.output.mkdir(parents=True, exist_ok=True)
    with open(a.output / 'validity.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

    dev, test = common & (split < 0.5), common & (split >= 0.5)
    rng = np.random.default_rng(42)
    strata = [np.flatnonzero(test & y), np.flatnonzero(test & ~y)]
    results = []
    for f, label, _ in FEATURES:
        x = ev[f]
        sign = 1.0 if auc(y[dev], x[dev], w[dev]) >= 0.5 else -1.0  # cut direction fixed on dev
        s = sign * x
        # Frozen threshold on dev: tightest cut keeping >= target of the signal weight.
        b_d, e_d, t_d = roc(y[dev], s[dev], w[dev])
        threshold = float(t_d[np.searchsorted(e_d, a.target)])
        passed = s >= threshold
        eff = lambda m: float(np.average(passed[m], weights=w[m]))
        r = dict(feature=f, label=label, direction='>=' if sign > 0 else '<=',
                 auc=auc(y[test], s[test], w[test]),
                 nc_at_target=nc_at(y[test], s[test], w[test], a.target),
                 frozen_cut=sign * threshold, frozen_signal_eff=eff(test & y), frozen_nc_eff=eff(test & ~y))
        boot_auc, boot_nc = [], []
        for _ in range(a.bootstrap):
            m = np.concatenate([rng.choice(k, len(k)) for k in strata])
            boot_auc.append(auc(y[m], s[m], w[m])); boot_nc.append(nc_at(y[m], s[m], w[m], a.target))
        r['auc_err'], r['nc_at_target_err'] = float(np.std(boot_auc)), float(np.std(boot_nc))
        results.append(r)

    with open(a.output / 'ranking.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(results[0])); wr.writeheader()
        wr.writerows(sorted(results, key=lambda r: r['nc_at_target']))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # 1) Distributions, held-out half, weighted unit area, common edges from the dev half.
    n = len(FEATURES); cols = 3
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(4.6 * cols, 3.6 * ((n + cols - 1) // cols)))
    for ax, (f, label, _) in zip(axes.flat, FEATURES):
        x = ev[f]
        lo, hi = np.percentile(x[dev], [0.5, 99.5])
        if 'fraction' in f:
            lo, hi = 0.0, 1.0
        edges = np.linspace(lo, hi, a.bins + 1)
        for m, c, name in ((test & y, 'tab:blue', r'$\nu_e$ CC'), (test & ~y, 'tab:red', 'NC')):
            ax.hist(np.clip(x[m], lo, hi), bins=edges, weights=w[m], density=True, histtype='step', lw=1.6,
                    color=c, label='%s (N=%d)' % (name, m.sum()))
        ax.set_xlabel(label); ax.set_ylabel('Unit area'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    for ax in list(axes.flat)[n:]:
        ax.axis('off')
    fig.suptitle(r'$\nu_e$ CC vs NC, 0 $\leq$ DS hits $\leq$ 6, held-out half, weights 20 fb$^{-1}$', fontsize=11)
    fig.tight_layout()
    reader.save(fig, a.output / 'distributions'); plt.close(fig)

    # 2) ROC curves, held-out half.
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for r in results:
        s = (1 if r['direction'] == '>=' else -1) * ev[r['feature']]
        b, e, _ = roc(y[test], s[test], w[test])
        ax.plot(b, e, lw=1.6, label='%s: AUC %.3f, NC %.1f%%' % (r['label'], r['auc'], 100 * r['nc_at_target']))
    ax.axhline(a.target, color='grey', ls='--', lw=1)
    ax.text(0.98, a.target + 0.01, '%d%% signal' % round(100 * a.target), ha='right', fontsize=8, color='grey')
    ax.set_xlabel('NC efficiency'); ax.set_ylabel(r'$\nu_e$ CC efficiency')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc='lower right')
    ax.set_title(r'Single-feature ROC, held-out half (exploratory)', fontsize=10)
    reader.save(fig, a.output / 'roc'); plt.close(fig)

    summary = dict(run=str(a.run), target=a.target, signal='CC_nue', background=['NC_nue', 'NC_numu'],
                   preselection='0 <= count_ds <= 6', exploratory=True,
                   events=dict(dev_signal=int((dev & y).sum()), dev_nc=int((dev & ~y).sum()),
                               test_signal=int((test & y).sum()), test_nc=int((test & ~y).sum())),
                   results=sorted(results, key=lambda r: r['nc_at_target']))
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print('events dev S/B %d/%d, test S/B %d/%d' % tuple(summary['events'].values()))
    print('%-34s %4s %14s %22s' % ('feature', 'dir', 'AUC', 'NC at %d%% signal' % round(100 * a.target)))
    for r in summary['results']:
        print('%-34s %4s %6.3f +- %.3f %9.1f%% +- %.1f%%' % (r['label'], r['direction'], r['auc'], r['auc_err'],
                                                          100 * r['nc_at_target'], 100 * r['nc_at_target_err']))


if __name__ == '__main__':
    main()
