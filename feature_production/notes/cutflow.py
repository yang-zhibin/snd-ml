#!/usr/bin/env python3
"""Section 5 of testing_feature_value.md: how many signal and background events remain at 20 fb^-1?

Uses the thresholds frozen in section 4 (combined_cut.py summary.json) on the same events.npz. All four
neutrino classes are kept here (CC nue, NC nue, NC numu, CC numu). Rows of the cutflow:
  0-6 DS hits                 full weighted yield after the DS preselection
  Common valid features       events with every feature of the study valid
  A  D >= d1                  \
  B  X >= x1                   } full valid yield x held-out weighted efficiency of the frozen cut
  C  D >= d2 and X >= x2      /
The statistical error of each projected yield comes from bootstrap replicas of the held-out events of
that class. Purity = CC nue yield / sum of the four yields.

Outputs in --output, per feature X: cutflow_<X>.csv, yields_<X>.png (stacked yields of A, B, C),
purity_<X>.png (CC nue purity vs signal efficiency, held-out half, projected yields); summary.json.

Run from the repository root in the LCG environment, after combined_cut.py:
  python3 feature_production/notes/cutflow.py \
      --events /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/study-section2/events.npz \
      --section4 /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/study-section4/summary.json \
      --output /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/study-section5
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from single_feature import FEATURES  # noqa: E402

D = 'density_sndsw_scifi'
CLASSES = [(0, 'CC nue', 'tab:blue'), (2, 'NC nue', 'tab:green'), (3, 'NC numu', 'tab:purple'), (1, 'CC numu', 'tab:red')]
DEFAULT_X = ['scifi_cluster_qdc_per_hit', 'silvia__scifi_horizontal_cluster1_density_fraction']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--events', type=Path, required=True)
    p.add_argument('--section4', type=Path, required=True, help='summary.json of combined_cut.py (frozen cuts)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--features', nargs='+', default=DEFAULT_X)
    p.add_argument('--bootstrap', type=int, default=300)
    a = p.parse_args()
    ev = dict(np.load(a.events))
    cuts = {r['feature']: r for r in json.loads(a.section4.read_text())['results']}
    g, ds, w, split = ev['group'], ev['count_ds'], ev['weight'], ev['split']
    pre = (ds >= 0) & (ds <= 6)
    valid = np.logical_and.reduce([np.isfinite(ev[f]) & ok(ev[f]) for f, _, ok in FEATURES])
    common = pre & valid
    held = split >= 0.5
    d = ev[D]
    a.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def project(passed):
        """Full valid yield x held-out efficiency per class, with bootstrap error."""
        out = {}
        for k, name, _ in CLASSES:
            rows = common & (g == k)
            idx = np.flatnonzero(rows & held)
            full = w[rows].sum()
            eff = float(np.average(passed[idx], weights=w[idx]))
            boot = []
            for _ in range(a.bootstrap):
                j = rng.choice(idx, len(idx))
                boot.append(np.average(passed[j], weights=w[j]))
            out[name] = dict(yield_=float(full * eff), err=float(full * np.std(boot)), eff=eff)
        return out

    summary = {}
    for f in a.features:
        c = cuts[f]
        x = ev[f]
        sels = [('A: D >= %.0f' % c['d1'], (d >= c['d1'])),
                ('B: X >= %.3g' % c['x1'], (x >= c['x1'])),
                ('C: D >= %.0f and X >= %.3g' % (c['d2'], c['x2']), (d >= c['d2']) & (x >= c['x2']))]
        table = [dict(selection='0-6 DS hits', **{n: dict(yield_=float(w[pre & (g == k)].sum()), err=0.0, eff=None)
                                                  for k, n, _ in CLASSES}),
                 dict(selection='Common valid features', **{n: dict(yield_=float(w[common & (g == k)].sum()), err=0.0, eff=1.0)
                                                            for k, n, _ in CLASSES})]
        for name, passed in sels:
            table.append(dict(selection=name, **project(passed)))
        for r in table:
            bkg = sum(r[n]['yield_'] for _, n, _ in CLASSES[1:])
            r['background'] = bkg
            r['purity'] = r['CC nue']['yield_'] / (r['CC nue']['yield_'] + bkg)
        summary[f] = table

        short = f.replace('silvia__scifi_', '').replace('scifi_', '')
        with open(a.output / ('cutflow_%s.csv' % short), 'w', newline='') as fh:
            wr = csv.writer(fh)
            wr.writerow(['selection'] + ['%s%s' % (n, s) for _, n, _ in CLASSES for s in ('', ' err', ' eff')] +
                        ['NC + CC numu', 'purity'])
            for r in table:
                wr.writerow([r['selection']] + [v for _, n, _ in CLASSES for v in
                                                (r[n]['yield_'], r[n]['err'], r[n]['eff'])] + [r['background'], r['purity']])

        # Stacked yields of A, B, C.
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        labels = ['A: D alone', 'B: X alone', 'C: D and X']
        bottom = np.zeros(3)
        for _, n, col in CLASSES:
            v = np.array([r[n]['yield_'] for r in table[2:]])
            ax.bar(labels, v, bottom=bottom, color=col, label=n, alpha=0.85)
            bottom += v
        for i, r in enumerate(table[2:]):
            ax.text(i, bottom[i] + 0.5, 'purity %.2f' % r['purity'], ha='center', fontsize=8)
        ax.set_ylabel('Expected events at 20 fb$^{-1}$'); ax.set_title('X = %s, frozen cuts at 70%% signal' % c['label'], fontsize=10)
        ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')
        fig.savefig(a.output / ('yields_%s.png' % short), dpi=130, bbox_inches='tight'); fig.savefig(a.output / ('yields_%s.pdf' % short), bbox_inches='tight'); plt.close(fig)

        # Purity vs signal efficiency (held-out efficiencies x full valid yields).
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        full = {k: w[common & (g == k)].sum() for k, _, _ in CLASSES}
        for name, score, col in (('A: D alone', d, 'tab:blue'), ('B: X alone', x, 'tab:orange'),
                                 ('C: D, X >= %.3g' % c['x2'], np.where(x >= c['x2'], d, -np.inf), 'tab:green')):
            ths = np.unique(np.percentile(score[common & held & (g == 0) & np.isfinite(score)], np.linspace(0, 99.5, 150)))
            eff_s, pur = [], []
            for t in ths:
                ps = score >= t
                y = {k: full[k] * np.average(ps[common & held & (g == k)], weights=w[common & held & (g == k)]) for k in full}
                eff_s.append(np.average(ps[common & held & (g == 0)], weights=w[common & held & (g == 0)]))
                pur.append(y[0] / sum(y.values()))
            ax.plot(eff_s, pur, color=col, lw=1.6, label=name)
        ax.axvline(0.70, color='grey', ls='--', lw=1)
        ax.set_xlabel(r'$\nu_e$ CC efficiency (relative to the valid sample)'); ax.set_ylabel(r'$\nu_e$ CC purity')
        ax.set_xlim(0.3, 1.0); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        ax.set_title('X = %s (held-out efficiencies, 20 fb$^{-1}$)' % c['label'], fontsize=10)
        fig.savefig(a.output / ('purity_%s.png' % short), dpi=130, bbox_inches='tight'); fig.savefig(a.output / ('purity_%s.pdf' % short), bbox_inches='tight'); plt.close(fig)

        print('\nX = %s' % c['label'])
        print('%-34s %15s %15s %15s %15s %8s %7s' % ('selection', 'CC nue', 'NC nue', 'NC numu', 'CC numu', 'NC+CCmu', 'purity'))
        for r in table:
            print('%-34s ' % r['selection'] + ' '.join('%7.2f +- %4.2f' % (r[n]['yield_'], r[n]['err']) for _, n, _ in CLASSES)
                  + ' %8.2f %7.3f' % (r['background'], r['purity']))
        print('achieved CC nue efficiency (held-out): ' + ', '.join('%s %.3f' % (r['selection'][:1], r['CC nue']['eff']) for r in table[2:]))

    (a.output / 'summary.json').write_text(json.dumps(dict(events=str(a.events), section4=str(a.section4), cutflows=summary), indent=1) + '\n')


if __name__ == '__main__':
    main()
