#!/usr/bin/env python3
"""BDT separating CC nue (signal) from CC numu, NC nue and NC numu (background) in the v12 neutrino MC.

Inputs: the converted v12 sources (plan source_directory of --run) and the per (group, geometry)
20 fb^-1 scales of that yield run (plots/normalization.json). Truth variables are not used.
Missing values (-999 sentinels) are passed to XGBoost as NaN.

Split: 50/50 train/test by a hash of (runId, eventId, eventIndex, source); 20% of the training half
is used for early stopping. Training weights: physics weights rescaled so that signal and
background have equal total weight. ROC/AUC on the test half with physics weights (20 fb^-1).

Outputs in --output/<variant>/: roc.{pdf,png}, feature_importance.{pdf,png} (XGBoost gain),
feature_importance_permutation.{pdf,png} (test AUC loss when a variable is shuffled),
correlation_{signal,background}.{pdf,png} (Pearson, events with both values valid),
score.{pdf,png} (train/test BDT score), summary.json, model.json.

Run in LCG (xgboost, scikit-learn, uproot, matplotlib):
  source snakemake/envs/env_lcg.sh
  python3 feature_production/tools/bdt_cc_nue.py --run <yield run dir> --output <dir>
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

GROUPS = {12: 'CC_nue', 14: 'CC_numu', 112: 'NC_nue', 114: 'NC_numu'}
NAMES = list(GROUPS.values())
FRAC = 'silvia__scifi_%s_cluster%d_density_fraction'
# Shower variables of the presentation (slide 6) and of the v12 plots; label for the plots.
FEATURES = {
    #'silvia__scifi_vertical_cluster1_density': 'V cluster 1 density',
    #'silvia__scifi_horizontal_cluster1_density': 'H cluster 1 density',
    'silvia__scifi_vertical_cluster1_density_fraction': 'V cluster 1 density fraction',
    'silvia__scifi_horizontal_cluster1_density_fraction': 'H cluster 1 density fraction',
    'other_density_fraction': 'Other density fraction',
    #'scifi_cluster_qdc_per_hit': 'Cluster QDC per hit',
    #'silvia__leading_charge_fraction': 'Leading charge fraction',
    'scifi_cluster_total_count': 'Total cluster count',
    #'scifi_orientation_qdc_asymmetry': 'QDC asymmetry V/H',
    #'scifi_other_clusters_qdc_fraction': 'Other clusters QDC fraction',
    #'density_sndsw_scifi': 'SND density',
    'count_scifi': 'SciFi hits',
    #'qdc_scifi': 'SciFi QDC',
    'silvia__scifi_vertical_cluster1_station': 'V cluster 1 station',
    'silvia__scifi_horizontal_cluster1_station': 'H cluster 1 station',
}
EXTRA = {'count_ds': 'DS hits'}
# Every variable --add can use (also the ones commented out above), with its plot label.
KNOWN = {
    'silvia__scifi_vertical_cluster1_density': 'V cluster 1 density',
    'silvia__scifi_horizontal_cluster1_density': 'H cluster 1 density',
    'silvia__scifi_vertical_cluster1_density_fraction': 'V cluster 1 density fraction',
    'silvia__scifi_horizontal_cluster1_density_fraction': 'H cluster 1 density fraction',
    'other_density_fraction': 'Other density fraction',
    'scifi_cluster_qdc_per_hit': 'Cluster QDC per hit',
    'silvia__leading_charge_fraction': 'Leading charge fraction',
    'scifi_cluster_total_count': 'Total cluster count',
    'scifi_orientation_qdc_asymmetry': 'QDC asymmetry V/H',
    'scifi_other_clusters_qdc_fraction': 'Other clusters QDC fraction',
    'density_sndsw_scifi': 'SND density',
    'count_scifi': 'SciFi hits',
    'qdc_scifi': 'SciFi QDC',
    'silvia__scifi_vertical_cluster1_station': 'V cluster 1 station',
    'silvia__scifi_horizontal_cluster1_station': 'H cluster 1 station',
    # v13 sources only (task/silvia-cluster-width).
    'silvia__scifi_vertical_cluster1_width': 'V cluster 1 width',
    'silvia__scifi_horizontal_cluster1_width': 'H cluster 1 width',
}


def read_list():
    # count_scifi and the cluster counts/fractions are always read (needed by other_density_fraction).
    names = [f for f in list(FEATURES) + list(EXTRA) if f != 'other_density_fraction'] + \
        ['count_scifi', 'scifi_vertical_cluster_count', 'scifi_horizontal_cluster_count'] + \
        [FRAC % (v, r) for v in ('vertical', 'horizontal') for r in (1, 2)]
    return list(dict.fromkeys(names))


def other_density_fraction(a):
    total = np.zeros(len(a['count_scifi'])); bad = np.zeros(len(total), bool)
    for v in ('vertical', 'horizontal'):
        for r in (1, 2):
            x = a[FRAC % (v, r)]; exists = a['scifi_%s_cluster_count' % v] >= r
            bad |= exists & (x <= -900)
            total += np.where(exists & (x > -900), x, 0.)
    return np.where(bad, -999., 1. - total)


def load(run, cache):
    if cache.exists():
        d = np.load(cache)
        if set(FEATURES) | set(EXTRA) <= set(d.files):
            return {k: d[k] for k in d.files}
        print('cache', cache, 'lacks some variables: reading the sources again', flush=True)
    import uproot
    plan = json.loads((run/'plan.json').read_text())
    norms = json.loads((run/'plots/normalization.json').read_text())
    scale = {(n['group'], n['geometry']): float(n['scale']) for n in norms}
    cols = {k: [] for k in list(FEATURES) + list(EXTRA) + ['group', 'weight', 'split']}
    sources = sorted(Path(plan['source_directory']).iterdir(), key=lambda p: int(p.name))
    for i, src in enumerate(sources):
        geometry = json.loads((src/'validation.json').read_text())['source_geometry_id']
        with uproot.open(src/'features.root') as f:
            a = f['sndData'].arrays(read_list() + ['pdgCode', 'runId', 'eventId', 'eventIndex'], library='np')
        a['other_density_fraction'] = other_density_fraction(a)
        g = np.array([NAMES.index(GROUPS[abs(int(p))]) for p in a['pdgCode']], dtype=np.int8)
        for k in list(FEATURES) + list(EXTRA):
            cols[k].append(a[k].astype(float))
        cols['group'].append(g)
        cols['weight'].append(np.array([scale[(NAMES[k], geometry)] for k in g]))
        keys = ['%s:%d:%d:%d' % (src.name, r, e, x) for r, e, x in zip(a['runId'], a['eventId'], a['eventIndex'])]
        cols['split'].append(np.array([hashlib.sha256(k.encode()).digest()[0] / 256. for k in keys]))
        if i % 300 == 0:
            print('read', i, '/', len(sources), flush=True)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


def weighted_auc(y, s, w):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s, sample_weight=w))


def save(fig, path):
    for ext in ('pdf', 'png'):
        fig.savefig(path.with_suffix('.' + ext), dpi=150, bbox_inches='tight')


def correlation(X, labels, title, path, plt):
    import pandas as pd
    c = pd.DataFrame(X, columns=labels).corr(min_periods=100).to_numpy()
    n = len(labels)
    fig, ax = plt.subplots(figsize=(0.55 * n + 3, 0.55 * n + 2))
    im = ax.imshow(c, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=60, ha='right', fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=8)
    for i in range(n):
        for j in range(n):
            if np.isfinite(c[i, j]):
                ax.text(j, i, '%.0f' % (100 * c[i, j]), ha='center', va='center', fontsize=6,
                        color='white' if abs(c[i, j]) > 0.6 else 'black')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Pearson correlation')
    ax.set_title(title + ' (values in %)')
    save(fig, path); plt.close(fig)
    return c


def train_variant(d, names, out, args, plt):
    import xgboost as xgb
    from sklearn.metrics import roc_curve
    out.mkdir(parents=True, exist_ok=True)
    labels = [{**FEATURES, **EXTRA}[n] for n in names]
    X = np.column_stack([d[n] for n in names]); X[X <= -900] = np.nan
    y = (d['group'] == 0).astype(int); w = d['weight']
    test = d['split'] >= 0.5; valid = (d['split'] >= 0.4) & ~test; train = d['split'] < 0.4

    def balanced(mask):
        wb = w[mask].copy(); s = y[mask] == 1
        wb[s] *= 0.5 * len(wb) / w[mask][s].sum(); wb[~s] *= 0.5 * len(wb) / w[mask][~s].sum()
        return wb
    model = xgb.XGBClassifier(n_estimators=2000, max_depth=args.max_depth, learning_rate=args.learning_rate,
                              subsample=0.8, colsample_bytree=0.8, min_child_weight=5, tree_method='hist',
                              eval_metric='auc', early_stopping_rounds=50, n_jobs=args.jobs, random_state=1)
    model.fit(X[train], y[train], sample_weight=balanced(train), eval_set=[(X[valid], y[valid])],
              sample_weight_eval_set=[balanced(valid)], verbose=False)
    fit = train | valid
    s_fit, s_test = model.predict_proba(X[fit])[:, 1], model.predict_proba(X[test])[:, 1]
    auc_test, auc_fit = weighted_auc(y[test], s_test, w[test]), weighted_auc(y[fit], s_fit, w[fit])
    auc_test_unw = weighted_auc(y[test], s_test, None)

    # ROC: signal efficiency vs background rejection, physics weights.
    fpr, tpr, _ = roc_curve(y[test], s_test, sample_weight=w[test])
    fpr_f, tpr_f, _ = roc_curve(y[fit], s_fit, sample_weight=w[fit])
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(tpr, 1 - fpr, lw=2, label='Test  AUC = %.3f' % auc_test)
    ax.plot(tpr_f, 1 - fpr_f, lw=1, ls='--', label='Train AUC = %.3f' % auc_fit)
    ax.plot([0, 1], [1, 0], color='grey', lw=0.8, ls=':', label='Random (AUC = 0.5)')
    ax.set_xlabel('Signal efficiency (CC $\\nu_e$)'); ax.set_ylabel('Background rejection (CC $\\nu_\\mu$, NC)')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.grid(alpha=0.3); ax.legend(loc='lower left')
    ax.set_title('BDT ROC curve, MC v12, weights 20 fb$^{-1}$')
    save(fig, out/'roc'); plt.close(fig)

    # Importance: XGBoost total gain, normalised to 1.
    gain = model.get_booster().get_score(importance_type='total_gain')
    imp = np.array([gain.get('f%d' % i, 0.) for i in range(len(names))]); imp /= imp.sum()
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(names) + 1.5))
    ax.barh(range(len(names)), imp[order], color='#2b6cb0')
    ax.set_yticks(range(len(names))); ax.set_yticklabels([labels[i] for i in order])
    ax.set_xlabel('Relative importance (XGBoost total gain)'); ax.grid(axis='x', alpha=0.3)
    ax.set_title('BDT variable importance')
    save(fig, out/'feature_importance'); plt.close(fig)

    # Permutation importance: drop of the weighted test AUC when one variable is shuffled.
    rng = np.random.default_rng(1); Xt = X[test]; perm = []
    for i in range(len(names)):
        drops = []
        for _ in range(args.repeats):
            Xp = Xt.copy(); Xp[:, i] = rng.permutation(Xp[:, i])
            drops.append(auc_test - weighted_auc(y[test], model.predict_proba(Xp)[:, 1], w[test]))
        perm.append((float(np.mean(drops)), float(np.std(drops))))
    pm = np.array([p[0] for p in perm]); ps = np.array([p[1] for p in perm]); order_p = np.argsort(pm)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(names) + 1.5))
    ax.barh(range(len(names)), pm[order_p], xerr=ps[order_p], color='#b4581a')
    ax.set_yticks(range(len(names))); ax.set_yticklabels([labels[i] for i in order_p])
    ax.set_xlabel('Test AUC loss when the variable is shuffled'); ax.grid(axis='x', alpha=0.3)
    ax.set_title('BDT permutation importance')
    save(fig, out/'feature_importance_permutation'); plt.close(fig)

    # Correlations per class (all events, unweighted, pairwise valid values).
    correlation(X[y == 1], labels, 'Correlation, signal CC $\\nu_e$', out/'correlation_signal', plt)
    correlation(X[y == 0], labels, 'Correlation, background', out/'correlation_background', plt)

    # Score distributions (normalised), overtraining check.
    fig, ax = plt.subplots(figsize=(6.5, 5)); bins = np.linspace(0, 1, 41)
    for mask, sc, style, tag in ((fit, s_fit, 'step', 'train'), (test, s_test, 'points', 'test')):
        for cls, color, cname in ((1, '#b4581a', 'signal'), (0, '#2b6cb0', 'background')):
            m = y[mask] == cls
            h, _ = np.histogram(sc[m], bins, weights=w[mask][m]); h = h / h.sum() / np.diff(bins)
            c = 0.5 * (bins[1:] + bins[:-1])
            if style == 'step':
                ax.hist(c, bins, weights=h, histtype='stepfilled', alpha=0.25, color=color, label=f'{cname} ({tag})')
            else:
                ax.plot(c, h, 'o', ms=3, color=color, label=f'{cname} ({tag})')
    ax.set_xlabel('BDT score'); ax.set_ylabel('Normalised'); ax.set_yscale('log'); ax.legend(fontsize=8)
    ax.set_title('BDT score, weights 20 fb$^{-1}$')
    save(fig, out/'score'); plt.close(fig)

    model.save_model(str(out/'model.json'))
    summary = dict(variables=names, signal='CC_nue', background=['CC_numu', 'NC_nue', 'NC_numu'],
                   auc_test_weighted=auc_test, auc_train_weighted=auc_fit, auc_test_unweighted=auc_test_unw,
                   best_iteration=int(model.best_iteration), max_depth=args.max_depth,
                   learning_rate=args.learning_rate,
                   events=dict(train=int(train.sum()), early_stopping=int(valid.sum()), test=int(test.sum())),
                   yields_20fb_all=dict(signal=float(w[y == 1].sum()), background=float(w[y == 0].sum())),
                   importance_gain=dict(zip(names, map(float, imp))),
                   importance_permutation=dict(zip(names, map(float, pm))))
    (out/'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(out.name, 'AUC test (weighted) %.4f, train %.4f, test unweighted %.4f, trees %d'
          % (auc_test, auc_fit, auc_test_unw, model.best_iteration + 1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True, help='yield run with plots/normalization.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-depth', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=0.05)
    p.add_argument('--repeats', type=int, default=3, help='shuffles per variable for permutation importance')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--drop', nargs='+', default=[], metavar='VAR', help='remove these variables from FEATURES')
    p.add_argument('--add', nargs='+', default=[], metavar='VAR', help='add these variables (names in KNOWN)')
    a = p.parse_args()
    for name in a.drop:
        if name not in FEATURES:
            p.error(f'--drop {name}: not in FEATURES')
        del FEATURES[name]
    for name in a.add:
        if name not in KNOWN:
            p.error(f'--add {name}: unknown variable; choose from {sorted(KNOWN)}')
        FEATURES[name] = KNOWN[name]
    print('features', list(FEATURES), flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = load(a.run, a.output/'events.npz')
    print('events', len(d['group']), 'signal', int((d['group'] == 0).sum()), flush=True)
    train_variant(d, list(FEATURES), a.output/'shower', a, plt)
    train_variant(d, list(FEATURES) + list(EXTRA), a.output/'shower_plus_ds', a, plt)


if __name__ == '__main__':
    main()
