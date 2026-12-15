#!/usr/bin/env python3
"""Learning curves and confusion matrices for already trained BDTs (bdt_cc_nue.py, bdt_testbeam.py).

Nothing is retrained: each <version>/<variant>/model.json is evaluated with its first k trees on
the same hash splits used in training (train < 0.4, early stopping 0.4-0.5, test >= 0.5).

  kind ccnue    : signal CC_nue vs CC_numu + NC. Weights: physics weights rescaled so signal and
                  background have equal total weight (as in training). Confusion matrix on the test
                  half, true group (4 rows) x predicted class, at score 0.5: fraction of each group
                  and expected events at 20 fb^-1 (test half scaled x2).
  kind testbeam : MC 2024 W electrons vs pions, equal weight per (class, energy) (as in training).
                  Confusion matrix rows: MC test e/pi per energy, then data samples (beam labels).

Outputs in each <variant>/: learning_curve.{pdf,png}, confusion_matrix.{pdf,png}, diagnostics.json.
Also --summary-dir: importance_vs_version.{pdf,png} (gain and permutation, versions x variables).

Run in LCG:
  python3 feature_production/tools/bdt_diagnostics.py --kind ccnue --versions <dir v1> <dir v2> ...
"""
import argparse
import json
from pathlib import Path

import numpy as np

VARIANTS = ('shower', 'shower_plus_ds')
GROUPS = ['CC_nue', 'CC_numu', 'NC_nue', 'NC_numu']


def find_events(version, all_versions, names):
    """events.npz of this version, else of another version that has every variable."""
    for v in [version] + [x for x in all_versions if x != version]:
        f = v/'events.npz'
        if f.exists():
            with np.load(f, allow_pickle=False) as d:
                if set(names) <= set(d.files):
                    return f
    raise SystemExit('no events.npz with %s' % names)


def weights_ccnue(d, y):
    w = d['weight'].astype(float).copy()
    for mask in (d['split'] < 0.4, (d['split'] >= 0.4) & (d['split'] < 0.5), d['split'] >= 0.5):
        s = mask & (y == 1); b = mask & (y == 0)
        w[s] *= 0.5 * mask.sum() / d['weight'][s].sum(); w[b] *= 0.5 * mask.sum() / d['weight'][b].sum()
    return w


def weights_testbeam(d, y, mc):
    w = np.zeros(len(y))
    for cls in (0, 1):
        es = np.unique(d['energy'][mc & (y == cls)])
        for e in es:
            m = mc & (y == cls) & (d['energy'] == e)
            w[m] = 1. / m.sum() / len(es)
    for mask in (mc & (d['split'] < 0.4), mc & (d['split'] >= 0.4) & (d['split'] < 0.5), mc & (d['split'] >= 0.5)):
        s = mask & (y == 1); b = mask & (y == 0)
        w[s] *= 0.5 * mask.sum() / w[s].sum(); w[b] *= 0.5 * mask.sum() / w[b].sum()
    return w


def wlogloss(y, p, w):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())


def run_variant(kind, vdir, events, plt):
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score
    summ = json.loads((vdir/'summary.json').read_text())
    names = summ.get('variables') or summ.get('features')
    d = dict(np.load(events, allow_pickle=False))
    X = np.column_stack([d[n].astype(float) for n in names]); X[X <= -900] = np.nan
    if kind == 'ccnue':
        y = (d['group'] == 0).astype(int); mc = np.ones(len(y), bool); w = weights_ccnue(d, y)
    else:
        y = (d['pdg'] == 11).astype(int); mc = d['domain'] == 'testbeam_mc_2024'; w = weights_testbeam(d, y, mc)
    sets = {'train': mc & (d['split'] < 0.4), 'early stopping': mc & (d['split'] >= 0.4) & (d['split'] < 0.5),
            'test': mc & (d['split'] >= 0.5)}
    booster = xgb.Booster(); booster.load_model(str(vdir/'model.json'))
    n_trees = booster.num_boosted_rounds()
    best = int(summ.get('best_iteration', summ.get('trees', n_trees) - 1))
    dm = {k: xgb.DMatrix(X[m], missing=np.nan) for k, m in sets.items()}
    ks = np.unique(np.linspace(1, n_trees, min(n_trees, 60)).astype(int))
    curve = {k: {'logloss': [], 'auc': []} for k in sets}
    for k in ks:
        for name, m in sets.items():
            p = booster.predict(dm[name], iteration_range=(0, int(k)))
            curve[name]['logloss'].append(wlogloss(y[m], p, w[m]))
            curve[name]['auc'].append(float(roc_auc_score(y[m], p, sample_weight=w[m])))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, c in curve.items():
        axes[0].plot(ks, c['logloss'], label=name); axes[1].plot(ks, c['auc'], label=name)
    for ax, lab in zip(axes, ('Weighted log-loss', 'Weighted AUC')):
        ax.axvline(best + 1, color='grey', ls=':', label='best iteration (%d trees)' % (best + 1))
        ax.set_xlabel('Number of trees'); ax.set_ylabel(lab); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    gap = curve['train']['auc'][-1] - curve['test']['auc'][-1]
    fig.suptitle('%s / %s: learning curve (train - test AUC at end %.3f)' % (vdir.parent.name, vdir.name, gap))
    fig.tight_layout(); save(fig, vdir/'learning_curve'); plt.close(fig)

    p_all = booster.predict(xgb.DMatrix(X, missing=np.nan), iteration_range=(0, best + 1))
    passed = p_all >= 0.5
    test = sets['test']
    if kind == 'ccnue':
        rows = []
        for gi, g in enumerate(GROUPS):
            m = test & (d['group'] == gi); wt = d['weight'][m] * 2.
            rows.append(dict(sample=g, events=int(m.sum()), frac_signal=float((wt * passed[m]).sum() / wt.sum()),
                             yield_signal=float((wt * passed[m]).sum()), yield_background=float((wt * ~passed[m]).sum())))
    else:
        rows = []
        lab = {'testbeam_mc_2024': 'MC test', 'testbeam_data_2024': 'data 2024 W', 'testbeam_data_2023_h8': 'data 2023 Fe'}
        for dom in lab:
            for pdg in (11, 211):
                for e in sorted(np.unique(d['energy'][(d['domain'] == dom) & (d['pdg'] == pdg)])):
                    m = (d['domain'] == dom) & (d['pdg'] == pdg) & (d['energy'] == e)
                    if dom == 'testbeam_mc_2024':
                        m &= test
                    if m.any():
                        rows.append(dict(sample='%s %s %g' % (lab[dom], 'e' if pdg == 11 else 'pi', e),
                                         events=int(m.sum()), frac_signal=float(passed[m].mean())))
    M = np.array([[r['frac_signal'], 1 - r['frac_signal']] for r in rows])
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(rows) + 1.8))
    ax.imshow(M, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for i, r in enumerate(rows):
        for j in (0, 1):
            txt = '%.3f' % M[i, j]
            if kind == 'ccnue':
                txt += '\n(%.1f ev)' % (r['yield_signal'] if j == 0 else r['yield_background'])
            ax.text(j, i, txt, ha='center', va='center', fontsize=8, color='white' if M[i, j] > 0.6 else 'black')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['predicted\nsignal' + (' (CC nue)' if kind == 'ccnue' else ' (e)'),
                                               'predicted\nbackground' + ('' if kind == 'ccnue' else ' (pi)')])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(['%s (N=%d)' % (r['sample'], r['events']) for r in rows], fontsize=8)
    ax.set_title('%s / %s: score >= 0.5\n%s' % (vdir.parent.name, vdir.name,
                 'MC test half, row-normalised; events at 20 fb$^{-1}$' if kind == 'ccnue'
                 else 'row-normalised; data rows use beam labels'), fontsize=9)
    fig.tight_layout(); save(fig, vdir/'confusion_matrix'); plt.close(fig)
    out = dict(variables=names, trees_saved=n_trees, best_trees=best + 1, events_file=str(events),
               learning_curve=dict(trees=ks.tolist(), **curve), confusion_at_0p5=rows)
    (vdir/'diagnostics.json').write_text(json.dumps(out, indent=1) + '\n')
    print('%-28s %-15s trees %4d  AUC train %.4f  ES %.4f  test %.4f' % (
        vdir.parent.name, vdir.name, best + 1, curve['train']['auc'][-1], curve['early stopping']['auc'][-1],
        curve['test']['auc'][-1]), flush=True)
    return names, summ


def save(fig, path):
    for ext in ('pdf', 'png'):
        fig.savefig(path.with_suffix('.' + ext), dpi=150, bbox_inches='tight')


def importance_summary(results, out, plt):
    for variant in VARIANTS:
        rs = [(v, s) for (v, var), (n, s) in results.items() if var == variant]
        if not rs:
            continue
        allvars = list(dict.fromkeys(n for (v, var), (names, s) in results.items() if var == variant for n in names))
        fig, axes = plt.subplots(1, 2, figsize=(16, 0.45 * len(allvars) + 2.5))
        for ax, key, title in zip(axes, ('importance_gain', 'importance_permutation'),
                                  ('XGBoost total gain (normalised)', 'Permutation: test AUC loss')):
            M = np.full((len(allvars), len(rs)), np.nan)
            for j, (v, s) in enumerate(rs):
                for i, n in enumerate(allvars):
                    if n in s.get(key, {}):
                        M[i, j] = s[key][n]
            im = ax.imshow(M, cmap='viridis', aspect='auto')
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if not np.isnan(M[i, j]):
                        ax.text(j, i, '%.3f' % M[i, j], ha='center', va='center', fontsize=7,
                                color='white' if M[i, j] < np.nanmax(M) * 0.6 else 'black')
            ax.set_xticks(range(len(rs))); ax.set_xticklabels([v for v, s in rs], rotation=30, ha='right', fontsize=8)
            ax.set_yticks(range(len(allvars))); ax.set_yticklabels([n.replace('silvia__scifi_', '') for n in allvars], fontsize=8)
            ax.set_title(title); fig.colorbar(im, ax=ax, pad=0.02)
        fig.suptitle('Feature importance per version (%s); empty = variable not used' % variant)
        fig.tight_layout(); save(fig, out/('importance_vs_version_' + variant)); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--kind', choices=('ccnue', 'testbeam'), required=True)
    p.add_argument('--versions', type=Path, nargs='+', required=True)
    p.add_argument('--summary-dir', type=Path)
    a = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    results = {}
    for v in a.versions:
        for variant in VARIANTS:
            vdir = v/variant
            if not (vdir/'model.json').exists():
                continue
            s = json.loads((vdir/'summary.json').read_text())
            names = s.get('variables') or s.get('features')
            ev = find_events(v, a.versions, names + ['split'])
            results[(v.name, variant)] = run_variant(a.kind, vdir, ev, plt)
    if a.summary_dir:
        a.summary_dir.mkdir(parents=True, exist_ok=True)
        importance_summary(results, a.summary_dir, plt)


if __name__ == '__main__':
    main()
