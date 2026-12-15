#!/usr/bin/env python3
"""BDT separating electrons (signal) from pions (background) in the testbeam, trained on MC only.

Inputs: the converted sources of a testbeam production run (--run); particle, energy and
domain of each source come from its validation.json. Only sources with energy in
[--emin, --emax] are used.

Training: testbeam_mc_2024 (W target) electrons (|pdg| 11) vs pions (|pdg| 211). Split by a hash
of (source, runId, eventId, eventIndex): 40% train, 10% early stopping, 50% MC test.
Training weights: every (class, energy) gets the same total weight, so the BDT cannot learn the
beam energy from the different energy mixtures of electrons and pions.

Test: the MC test half and all data (testbeam_data_2024 W, testbeam_data_2023_h8 Fe; data labels
are the beam settings, not truth: beams are not pure). Outputs per variant in --output/<variant>/:
roc_mc.{pdf,png} (MC test, per energy and combined), roc_data.{pdf,png} (data pairs),
score_mc.{pdf,png}, score_data.{pdf,png}, score_data_vs_mc.{pdf,png} (same particle and energy),
feature_importance{,_permutation}.{pdf,png}, correlation_{signal,background}.{pdf,png} (MC),
efficiencies.csv (each sample at cuts giving 80/90/95% MC-test electron efficiency),
summary.json, model.json.

Run in LCG (xgboost, scikit-learn, uproot, matplotlib):
  source snakemake/envs/env_lcg.sh
  python3 feature_production/tools/bdt_testbeam.py --run <testbeam run dir> --output <dir>
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

FRAC = 'silvia__scifi_%s_cluster%d_density_fraction'
# Variables of the mc-neutrino BDT v7.
FEATURES = {
    'silvia__scifi_vertical_cluster1_density': 'V cluster 1 density',
    'count_scifi': 'SciFi hits',
    'other_density_fraction': 'Other density fraction',
    'silvia__scifi_vertical_cluster1_density_fraction': 'V cluster 1 density fraction',
    'silvia__scifi_horizontal_cluster1_density_fraction': 'H cluster 1 density fraction',
    'silvia__scifi_horizontal_cluster1_station': 'H cluster 1 station',
}
# Variables of the mc-neutrino BDT wH2 (v13 sample): v7 without V cluster 1 density, plus H cluster 1 width.
FEATURES_WH2 = {
    'silvia__scifi_vertical_cluster1_density_fraction': 'V cluster 1 density fraction',
    'silvia__scifi_horizontal_cluster1_density_fraction': 'H cluster 1 density fraction',
    'other_density_fraction': 'Other density fraction',
    'count_scifi': 'SciFi hits',
    'silvia__scifi_horizontal_cluster1_station': 'H cluster 1 station',
    'silvia__scifi_horizontal_cluster1_width': 'H cluster 1 width',
}
VARIABLE_SETS = {'v7': FEATURES, 'wH2': FEATURES_WH2}
EXTRA = {'count_ds': 'DS hits'}
MC = 'testbeam_mc_2024'
DOMAIN_LABEL = {MC: 'MC 2024 W', 'testbeam_data_2024': 'data 2024 W', 'testbeam_data_2023_h8': 'data 2023 H8 Fe'}
WORKING_POINTS = (0.80, 0.90, 0.95)


def read_list():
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


def load(run, cache, emin, emax):
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        if set(FEATURES) | set(EXTRA) <= set(d.files) and float(d['emin']) == emin and float(d['emax']) == emax:
            return {k: d[k] for k in d.files}
        print('cache', cache, 'does not match: reading the sources again', flush=True)
    import uproot
    plan = json.loads((run/'plan.json').read_text())
    cols = {k: [] for k in list(FEATURES) + list(EXTRA) + ['domain', 'pdg', 'energy', 'split']}
    sources = sorted((s for s in Path(plan['source_directory']).iterdir() if s.name.isdigit()), key=lambda p: int(p.name))
    used = 0
    for i, src in enumerate(sources):
        v = json.loads((src/'validation.json').read_text())
        energy, pdg, domain = float(v['source_energy_gev']), abs(int(v['source_pdg_code'])), v['source_domain']
        if not emin <= energy <= emax or pdg not in (11, 211):
            continue
        used += 1
        with uproot.open(src/'features.root') as f:
            a = f['sndData'].arrays(read_list() + ['runId', 'eventId', 'eventIndex'], library='np')
        a['other_density_fraction'] = other_density_fraction(a)
        n = len(a['count_scifi'])
        for k in list(FEATURES) + list(EXTRA):
            cols[k].append(a[k].astype(float))
        cols['domain'].append(np.full(n, domain, dtype='U32'))
        cols['pdg'].append(np.full(n, pdg, dtype=np.int16))
        cols['energy'].append(np.full(n, energy))
        keys = ['%s:%d:%d:%d' % (src.name, r, e, x) for r, e, x in zip(a['runId'], a['eventId'], a['eventIndex'])]
        cols['split'].append(np.array([hashlib.sha256(k.encode()).digest()[0] / 256. for k in keys]))
        if i % 100 == 0:
            print('read', i, '/', len(sources), flush=True)
    print('sources used', used, flush=True)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out['emin'] = np.array(emin); out['emax'] = np.array(emax)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


def auc(y, s, w=None):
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


def name(domain, pdg, energy):
    return '%s %s %g GeV' % (DOMAIN_LABEL.get(domain, domain), 'e' if pdg == 11 else 'pi', energy)


def train_variant(d, names, out, args, plt):
    import xgboost as xgb
    from sklearn.metrics import roc_curve
    out.mkdir(parents=True, exist_ok=True)
    labels = [{**FEATURES, **EXTRA}[n] for n in names]
    X = np.column_stack([d[n] for n in names]); X[X <= -900] = np.nan
    y = (d['pdg'] == 11).astype(int)
    mc = d['domain'] == MC
    test = mc & (d['split'] >= 0.5); valid = mc & (d['split'] >= 0.4) & (d['split'] < 0.5); train = mc & (d['split'] < 0.4)
    # Equal total weight for each (class, energy): energy cannot separate the classes.
    w = np.ones(len(y))
    for cls in (0, 1):
        es = np.unique(d['energy'][mc & (y == cls)])
        for e in es:
            m = mc & (y == cls) & (d['energy'] == e)
            w[m] = 1. / m.sum() / len(es)

    def norm(mask):
        wb = w[mask].copy(); s = y[mask] == 1
        wb[s] *= 0.5 * len(wb) / wb[s].sum(); wb[~s] *= 0.5 * len(wb) / wb[~s].sum()
        return wb
    model = xgb.XGBClassifier(n_estimators=2000, max_depth=args.max_depth, learning_rate=args.learning_rate,
                              subsample=0.8, colsample_bytree=0.8, eval_metric='auc', early_stopping_rounds=50,
                              n_jobs=args.jobs, tree_method='hist')
    model.fit(X[train], y[train], sample_weight=norm(train), eval_set=[(X[valid], y[valid])],
              sample_weight_eval_set=[norm(valid)], verbose=False)
    s = model.predict_proba(X)[:, 1]
    model.save_model(out/'model.json')
    auc_test = auc(y[test], s[test], w[test]); auc_train = auc(y[train | valid], s[train | valid], w[train | valid])

    # Cuts from the MC-test electron efficiency (energy-balanced weights).
    st, wt = s[test & (y == 1)], w[test & (y == 1)]
    order = np.argsort(st)[::-1]; cum = np.cumsum(wt[order]) / wt.sum()
    cuts = {wp: float(st[order][np.searchsorted(cum, wp)]) for wp in WORKING_POINTS}

    # Samples: every (domain, pdg, energy); MC uses only its test half.
    samples = []
    for dom in [MC, 'testbeam_data_2024', 'testbeam_data_2023_h8']:
        for pdg in (11, 211):
            for e in sorted(np.unique(d['energy'][(d['domain'] == dom) & (d['pdg'] == pdg)])):
                m = (d['domain'] == dom) & (d['pdg'] == pdg) & (d['energy'] == e)
                if dom == MC:
                    m &= test
                samples.append(dict(domain=dom, pdg=pdg, energy=float(e), mask=m))
    rows = []
    for smp in samples:
        sc = s[smp['mask']]
        row = dict(sample=name(smp['domain'], smp['pdg'], smp['energy']), domain=smp['domain'], pdg=smp['pdg'],
                   energy_gev=smp['energy'], events=int(sc.size), mean_score=float(sc.mean()) if sc.size else '')
        for wp, c in cuts.items():
            row['pass_at_mc_eff_%d' % round(100 * wp)] = float((sc >= c).mean()) if sc.size else ''
        rows.append(row)
    with (out/'efficiencies.csv').open('w', newline='') as f:
        wr = csv.DictWriter(f, list(rows[0])); wr.writeheader(); wr.writerows(rows)

    # ROC: MC test (combined + per energy, pions of the same energy) and data pairs.
    def pair_auc(sig, bkg):
        m = sig | bkg
        if not sig.any() or not bkg.any():
            return None
        return auc(y[m], s[m])
    by = {(x['domain'], x['pdg'], x['energy']): x['mask'] for x in samples}
    pairs_mc = [(e, e) for e in (100., 150., 200.)]
    pairs_data = [('testbeam_data_2024', 200., 'testbeam_data_2024', 180.),
                  ('testbeam_data_2024', 150., 'testbeam_data_2024', 180.),
                  ('testbeam_data_2024', 100., 'testbeam_data_2023_h8', 100.),
                  ('testbeam_data_2024', 150., 'testbeam_data_2023_h8', 140.),
                  ('testbeam_data_2024', 200., 'testbeam_data_2023_h8', 180.)]
    aucs = {'MC test all energies (balanced)': auc_test}
    fig, ax = plt.subplots(figsize=(6, 5))
    fpr, tpr, _ = roc_curve(y[test], s[test], sample_weight=w[test])
    ax.plot(fpr, tpr, 'k', label='MC all (AUC %.3f)' % auc_test)
    for es, eb in pairs_mc:
        sig, bkg = by.get((MC, 11, es)), by.get((MC, 211, eb))
        if sig is None or bkg is None:
            continue
        m = sig | bkg; a = pair_auc(sig, bkg); aucs['MC e%g / pi%g' % (es, eb)] = a
        fpr, tpr, _ = roc_curve(y[m], s[m]); ax.plot(fpr, tpr, label='MC e%g / pi%g (AUC %.3f)' % (es, eb, a))
    ax.set_xlabel('Pion efficiency'); ax.set_ylabel('Electron efficiency'); ax.set_title('BDT ROC, MC test half')
    ax.legend(fontsize=8); ax.grid(alpha=0.3); save(fig, out/'roc_mc'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    for ds, es, db, eb in pairs_data:
        sig, bkg = by.get((ds, 11, es)), by.get((db, 211, eb))
        if sig is None or bkg is None:
            continue
        m = sig | bkg; a = pair_auc(sig, bkg)
        label = 'e%g (2024 W) / pi%g (%s)' % (es, eb, '2024 W' if db == 'testbeam_data_2024' else '2023 Fe')
        aucs['data ' + label] = a
        fpr, tpr, _ = roc_curve(y[m], s[m]); ax.plot(fpr, tpr, label='%s (AUC %.3f)' % (label, a))
    ax.set_xlabel('Pion efficiency'); ax.set_ylabel('Electron efficiency')
    ax.set_title('BDT ROC, data (beam labels)'); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    save(fig, out/'roc_data'); plt.close(fig)

    # Score distributions (unit area).
    bins = np.linspace(0, 1, 41)

    def hist(ax, mask, label, **kw):
        if mask.any():
            ax.hist(s[mask], bins=bins, histtype='step', density=True, label='%s (N=%d)' % (label, mask.sum()), **kw)
    fig, ax = plt.subplots(figsize=(7, 5))
    hist(ax, train & (y == 1), 'MC e train', color='tab:blue', ls='--')
    hist(ax, train & (y == 0), 'MC pi train', color='tab:red', ls='--')
    hist(ax, test & (y == 1), 'MC e test', color='tab:blue')
    hist(ax, test & (y == 0), 'MC pi test', color='tab:red')
    ax.set_yscale('log'); ax.set_xlabel('BDT score'); ax.set_ylabel('Normalised'); ax.legend(fontsize=8)
    ax.set_title('BDT score, MC (unweighted)'); save(fig, out/'score_mc'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    for x in samples:
        if x['domain'] != MC:
            hist(ax, x['mask'], name(x['domain'], x['pdg'], x['energy']),
                 ls='-' if x['pdg'] == 11 else ':')
    ax.set_yscale('log'); ax.set_xlabel('BDT score'); ax.set_ylabel('Normalised'); ax.legend(fontsize=6)
    ax.set_title('BDT score, data'); save(fig, out/'score_data'); plt.close(fig)
    # Data vs MC for the same particle and energy (2024 W only: same detector as the MC).
    same = [(p, e) for p in (11, 211) for e in (100., 150., 180., 200.)
            if ('testbeam_data_2024', p, e) in by and (MC, p, e) in by]
    if same:
        fig, axes = plt.subplots(1, len(same), figsize=(4.5 * len(same), 4), squeeze=False)
        for ax, (p, e) in zip(axes[0], same):
            hist(ax, by[(MC, p, e)], 'MC test', color='tab:blue')
            hist(ax, by[('testbeam_data_2024', p, e)], 'data 2024', color='black')
            ax.set_yscale('log'); ax.set_xlabel('BDT score'); ax.legend(fontsize=7)
            ax.set_title('%s %g GeV' % ('e' if p == 11 else 'pi', e))
        save(fig, out/'score_data_vs_mc'); plt.close(fig)

    # Importance: XGBoost total gain and permutation (MC test AUC loss).
    gain = model.get_booster().get_score(importance_type='total_gain')
    imp = np.array([gain.get('f%d' % i, 0.) for i in range(len(names))]); imp /= imp.sum()
    rng = np.random.default_rng(1); Xt = X[test]; pm = np.zeros(len(names))
    for i in range(len(names)):
        for _ in range(args.repeats):
            Xp = Xt.copy(); Xp[:, i] = rng.permutation(Xp[:, i])
            pm[i] += (auc_test - auc(y[test], model.predict_proba(Xp)[:, 1], w[test])) / args.repeats
    for values, xlabel, fname in ((imp, 'Relative importance (XGBoost total gain)', 'feature_importance'),
                                  (pm, 'MC test AUC loss when shuffled', 'feature_importance_permutation')):
        order = np.argsort(values)
        fig, ax = plt.subplots(figsize=(7, 0.35 * len(names) + 1.5))
        ax.barh([labels[i] for i in order], values[order]); ax.set_xlabel(xlabel); ax.grid(axis='x', alpha=0.3)
        ax.set_title('Testbeam BDT e vs pi'); save(fig, out/fname); plt.close(fig)
    correlation(X[mc & (y == 1)], labels, 'Correlation, MC electrons', out/'correlation_signal', plt)
    correlation(X[mc & (y == 0)], labels, 'Correlation, MC pions', out/'correlation_background', plt)

    summary = dict(features=names, energy_range_gev=[args.emin, args.emax], trees=int(model.best_iteration + 1),
                   auc_mc_test_balanced=auc_test, auc_mc_train_balanced=auc_train, auc=aucs,
                   cuts_at_mc_electron_efficiency={str(k): v for k, v in cuts.items()},
                   events=dict(train=int(train.sum()), early_stopping=int(valid.sum()), mc_test=int(test.sum()),
                               data=int((~mc).sum())),
                   importance_gain=dict(zip(names, map(float, imp))),
                   importance_permutation=dict(zip(names, map(float, pm))),
                   max_depth=args.max_depth, learning_rate=args.learning_rate)
    (out/'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(out.name, 'AUC MC test %.4f, train %.4f, trees %d' % (auc_test, auc_train, model.best_iteration + 1), flush=True)
    for k, v in aucs.items():
        print('  AUC %-45s %s' % (k, 'n/a' if v is None else '%.4f' % v), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True, help='testbeam production run directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--emin', type=float, default=100.)
    p.add_argument('--emax', type=float, default=200.)
    p.add_argument('--max-depth', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=0.05)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--variables', choices=sorted(VARIABLE_SETS), default='v7', help='input variable set')
    a = p.parse_args()
    global FEATURES
    FEATURES = VARIABLE_SETS[a.variables]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = load(a.run, a.output/'events.npz', a.emin, a.emax)
    for dom in np.unique(d['domain']):
        for pdg in (11, 211):
            for e in np.unique(d['energy'][(d['domain'] == dom) & (d['pdg'] == pdg)]):
                print('events', name(dom, pdg, e), int(((d['domain'] == dom) & (d['pdg'] == pdg) & (d['energy'] == e)).sum()))
    train_variant(d, list(FEATURES), a.output/'shower', a, plt)
    train_variant(d, list(FEATURES) + list(EXTRA), a.output/'shower_plus_ds', a, plt)


if __name__ == '__main__':
    main()
