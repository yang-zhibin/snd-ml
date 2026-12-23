#!/usr/bin/env python3
"""Section 6 of testing_feature_value.md: does a BDT also benefit from the clustering features?

Signal: CC nue. Background: NC nue + NC numu (20 fb^-1 physics weights). Preselection 0 <= count_ds <= 6,
the same as sections 2-5. All preselected events are used by every model; missing values (-999) are
passed to XGBoost as NaN, so every model sees exactly the same events.

Models (input lists in BASELINE / CLUSTERING below):
  baseline    BDT 1  existing variables (no silvia__ clustering output)
  clustering  BDT 2  clustering variables only
  combined    BDT 3  baseline + clustering
  baseline_F  BDT 1 + H cluster 1 density fraction F only (isolates F)

Split (hash of the event key, as in sections 2-5): train split < 0.4, validation 0.4 <= split < 0.5
(early stopping = the only tuned quantity), test split >= 0.5 (= held-out half of sections 2-5).
Identical hyperparameters and seed for every model. Training weights: physics weights rescaled so that
signal and background have equal total weight. Evaluation on the test half with physics weights.

Outputs in --output: roc.{pdf,png}, relative_nc.{pdf,png} (NC acceptance of each model / baseline vs
signal efficiency, 68% paired bootstrap band), scores.{pdf,png}, importance.{pdf,png} (permutation, test
AUC loss; supplementary), results.csv, summary.json, run.log (stdout).

Run from the repository root in the LCG environment:
  set +u; source snakemake/envs/env_lcg.sh; export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
  python3 feature_production/notes/bdt_compare.py \
      --run /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/yield-20fb-v13-width-all \
      --output /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/study-section6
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

BASELINE = [
    'density_sndsw_scifi',
    'count_scifi',
    'qdc_scifi',
    'scifi_cluster_total_count',
    'scifi_cluster_qdc_per_hit',
    'scifi_orientation_qdc_asymmetry',
    'scifi_other_clusters_qdc_fraction',
    'count_ds',
]
CLUSTERING = [
    'silvia__scifi_vertical_cluster1_density',
    'silvia__scifi_horizontal_cluster1_density',
    'silvia__scifi_vertical_cluster1_density_fraction',
    'silvia__scifi_horizontal_cluster1_density_fraction',
    'other_density_fraction',
    'silvia__scifi_vertical_cluster1_width',
    'silvia__scifi_horizontal_cluster1_width',
    'silvia__scifi_vertical_cluster1_station',
    'silvia__scifi_horizontal_cluster1_station',
]
F = 'silvia__scifi_horizontal_cluster1_density_fraction'
MODELS = {
    'baseline': ('BDT 1: baseline', BASELINE),
    'clustering': ('BDT 2: clustering only', CLUSTERING),
    'combined': ('BDT 3: baseline + clustering', BASELINE + CLUSTERING),
    'baseline_F': ('BDT 1 + F', BASELINE + [F]),
}
COLORS = {'baseline': '#1f77b4', 'clustering': '#2ca02c', 'combined': '#d62728', 'baseline_F': '#9467bd'}
LABELS = {**reader.KNOWN, 'count_ds': 'DS hits'}
SIGNAL, NC = (0,), (2, 3)  # reader.NAMES = CC_nue, CC_numu, NC_nue, NC_numu
GRID = np.linspace(0.30, 0.95, 66)  # signal efficiencies of the relative-change curve


def nc_curve(y, s, w, eff):
    """NC acceptance at the given signal efficiencies for cuts 'score >= t'."""
    from sklearn.metrics import roc_curve
    b, e, _ = roc_curve(y, s, sample_weight=w)
    return np.interp(eff, e, b)


def save(fig, path):
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(path.with_suffix('.' + ext), dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--target', type=float, default=0.70)
    p.add_argument('--bootstrap', type=int, default=500)
    p.add_argument('--max-depth', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=0.05)
    p.add_argument('--repeats', type=int, default=3, help='shuffles per variable for permutation importance')
    p.add_argument('--jobs', type=int, default=4)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score

    reader.FEATURES = {f: LABELS[f] for f in BASELINE + CLUSTERING if f != 'count_ds'}
    ev = reader.load(a.run.resolve(), a.output / 'events.npz')
    g, ds, w, split = ev['group'], ev['count_ds'], ev['weight'], ev['split']
    pre = np.isin(g, SIGNAL + NC) & (ds >= 0) & (ds <= 6)
    y = np.isin(g, SIGNAL)[pre].astype(int)
    w, split = w[pre], split[pre]
    train, valid, test = split < 0.4, (split >= 0.4) & (split < 0.5), split >= 0.5
    print('preselected: signal %d, NC %d; test signal %d, NC %d'
          % (y.sum(), (1 - y).sum(), y[test].sum(), (1 - y[test]).sum()), flush=True)
    missing = {f: {c: float(np.mean(ev[f][pre][y == k] <= -900)) for c, k in (('signal', 1), ('NC', 0))}
               for f in BASELINE + CLUSTERING}

    def balanced(mask):
        wb = w[mask].copy(); s = y[mask] == 1
        wb[s] *= 0.5 * len(wb) / w[mask][s].sum(); wb[~s] *= 0.5 * len(wb) / w[mask][~s].sum()
        return wb

    yt, wt = y[test], w[test]
    scores, info = {}, {}
    for key, (title, names) in MODELS.items():
        X = np.column_stack([ev[n][pre] for n in names]).astype(float); X[X <= -900] = np.nan
        model = xgb.XGBClassifier(n_estimators=2000, max_depth=a.max_depth, learning_rate=a.learning_rate,
                                  subsample=0.8, colsample_bytree=0.8, min_child_weight=5, tree_method='hist',
                                  eval_metric='auc', early_stopping_rounds=50, n_jobs=a.jobs, random_state=1)
        model.fit(X[train], y[train], sample_weight=balanced(train), eval_set=[(X[valid], y[valid])],
                  sample_weight_eval_set=[balanced(valid)], verbose=False)
        s = model.predict_proba(X[test])[:, 1]
        auc = float(roc_auc_score(yt, s, sample_weight=wt))
        rng = np.random.default_rng(7); drops = []
        for j in range(len(names)):
            d = []
            for _ in range(a.repeats):
                Xp = X[test].copy(); Xp[:, j] = rng.permutation(Xp[:, j])
                d.append(auc - roc_auc_score(yt, model.predict_proba(Xp)[:, 1], sample_weight=wt))
            drops.append(float(np.mean(d)))
        model.save_model(str(a.output / f'model_{key}.json'))
        scores[key] = s
        info[key] = dict(title=title, inputs=names, trees=int(model.best_iteration) + 1, auc=auc,
                         nc_at_target=float(nc_curve(yt, s, wt, a.target)),
                         importance=dict(zip(names, drops)))
        print('%-12s AUC %.4f  NC at %.0f%% %.2f%%  trees %d'
              % (key, auc, 100 * a.target, 100 * info[key]['nc_at_target'], info[key]['trees']), flush=True)

    # Cut-based reference of sections 2-5: D alone on the same test events (missing D never passes).
    D = ev['density_sndsw_scifi'][pre][test]
    d_ref = float(nc_curve(yt, np.where(D >= 0, D, -1.), wt, a.target))
    print('reference D alone: NC at %.0f%% %.2f%%' % (100 * a.target, 100 * d_ref), flush=True)

    # Paired bootstrap on the test events: same resample for every model.
    rng = np.random.default_rng(11)
    idx = np.arange(len(yt))
    curves = {k: [] for k in MODELS}
    for _ in range(a.bootstrap):
        r = rng.choice(idx, len(idx))
        for k in MODELS:
            curves[k].append(nc_curve(yt[r], scores[k][r], wt[r], np.append(GRID, a.target)))
    curves = {k: np.array(v) for k, v in curves.items()}
    rel = {}
    for k in MODELS:
        if k == 'baseline':
            continue
        red = 1 - curves[k][:, -1] / curves['baseline'][:, -1]
        rel[k] = dict(reduction=float(1 - info[k]['nc_at_target'] / info['baseline']['nc_at_target']),
                      ci68=[float(x) for x in np.percentile(red, [16, 84])],
                      ci95=[float(x) for x in np.percentile(red, [2.5, 97.5])])
        print('%-12s vs baseline: NC reduction at %.0f%% %+.1f%% [95%%: %+.1f, %+.1f]'
              % (k, 100 * a.target, 100 * rel[k]['reduction'], 100 * rel[k]['ci95'][0], 100 * rel[k]['ci95'][1]),
              flush=True)

    # ROC.
    fig, ax = plt.subplots(figsize=(6, 5))
    from sklearn.metrics import roc_curve
    for k, (title, _) in MODELS.items():
        b, e, _ = roc_curve(yt, scores[k], sample_weight=wt)
        ax.plot(b, e, color=COLORS[k], label='%s (AUC %.3f)' % (title, info[k]['auc']))
    b, e, _ = roc_curve(yt, np.where(D >= 0, D, -1.), sample_weight=wt)
    ax.plot(b, e, color='gray', ls='--', label='Cut on D alone')
    ax.axhline(a.target, color='k', lw=0.6, ls=':')
    ax.set_xscale('log'); ax.set_xlim(1e-3, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel('NC acceptance'); ax.set_ylabel(r'$\nu_e$ CC efficiency')
    ax.set_title(r'Held-out half, 0-6 DS hits, 20 fb$^{-1}$ weights', fontsize=10)
    ax.legend(fontsize=8, loc='lower right'); ax.grid(alpha=0.3)
    save(fig, a.output / 'roc'); plt.close(fig)

    # Relative change of NC acceptance vs signal efficiency.
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    base_nom = nc_curve(yt, scores['baseline'], wt, GRID)
    for k, (title, _) in MODELS.items():
        if k == 'baseline':
            continue
        nom = nc_curve(yt, scores[k], wt, GRID) / base_nom - 1
        band = np.percentile(curves[k][:, :-1] / curves['baseline'][:, :-1] - 1, [16, 84], axis=0)
        ax.plot(GRID, 100 * nom, color=COLORS[k], label=title)
        ax.fill_between(GRID, 100 * band[0], 100 * band[1], color=COLORS[k], alpha=0.2, lw=0)
    ax.axhline(0, color='k', lw=0.8); ax.axvline(a.target, color='k', lw=0.6, ls=':')
    ax.set_xlabel(r'$\nu_e$ CC efficiency'); ax.set_ylabel('NC acceptance relative to BDT 1 - 1 [%]')
    ax.set_title('Negative = less NC than the baseline BDT (band: 68% paired bootstrap)', fontsize=9)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    save(fig, a.output / 'relative_nc'); plt.close(fig)

    # Score distributions (held-out, weighted, unit area).
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    bins = np.linspace(0, 1, 41)
    for ax, (k, (title, _)) in zip(axes.flat, MODELS.items()):
        for cls, color, name in ((1, '#1f77b4', r'$\nu_e$ CC'), (0, '#d62728', 'NC')):
            m = yt == cls
            ax.hist(scores[k][m], bins, weights=wt[m], density=True, histtype='step', color=color, lw=1.5, label=name)
        ax.set_yscale('log'); ax.set_title('%s, AUC %.3f' % (title, info[k]['auc']), fontsize=10)
        ax.set_xlabel('BDT score'); ax.legend(fontsize=8)
    save(fig, a.output / 'scores'); plt.close(fig)

    # Permutation importance (supplementary).
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.5))
    for ax, (k, (title, names)) in zip(axes, MODELS.items()):
        imp = info[k]['importance']; order = sorted(names, key=lambda n: imp[n])
        ax.barh([LABELS[n] for n in order], [imp[n] for n in order], color=COLORS[k])
        ax.set_title(title, fontsize=10); ax.set_xlabel('test AUC loss when shuffled'); ax.tick_params(labelsize=8)
    save(fig, a.output / 'importance'); plt.close(fig)

    with open(a.output / 'results.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['model', 'inputs', 'trees', 'auc', 'nc_at_target', 'reduction_vs_baseline', 'ci95_low', 'ci95_high'])
        for k in MODELS:
            r = rel.get(k, dict(reduction=0., ci95=[0., 0.]))
            wr.writerow([k, len(info[k]['inputs']), info[k]['trees'], '%.4f' % info[k]['auc'],
                         '%.4f' % info[k]['nc_at_target'], '%.4f' % r['reduction'],
                         '%.4f' % r['ci95'][0], '%.4f' % r['ci95'][1]])
    (a.output / 'summary.json').write_text(json.dumps(dict(
        target=a.target, preselection='0 <= count_ds <= 6, CC nue vs NC nue + NC numu',
        split='train <0.4, validation 0.4-0.5 (early stopping), test >=0.5',
        hyperparameters=dict(max_depth=a.max_depth, learning_rate=a.learning_rate, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, seed=1),
        events=dict(signal=int(y.sum()), nc=int((1 - y).sum()), test_signal=int(yt.sum()), test_nc=int((1 - yt).sum())),
        missing_fraction=missing, models=info, versus_baseline=rel, cut_D_alone_nc_at_target=d_ref,
        bootstrap=a.bootstrap), indent=1))


if __name__ == '__main__':
    main()
