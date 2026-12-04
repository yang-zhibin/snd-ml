#!/usr/bin/env python3
"""MC study of other_density_fraction, the density analogue of scifi_other_clusters_qdc_fraction.

other_density_fraction = 1 - (f_V1 + f_V2 + f_H1 + f_H2), with f = silvia__scifi_<view>_cluster<r>_density_fraction.
All four fractions share the denominator total density (all clusters, both views), so this equals
(density of clusters ranked >= 3 in each view) / (total density), exactly as other_clusters_qdc_fraction
uses ranked[2:] per view. A missing cluster (rank > cluster_count) contributes 0. The event is undefined
(-999) when an existing cluster has fraction -999 (total density 0 or missing coordinates).

Outputs: per-class shape plots and statistics, and FOM scans (signal CC_nue, cut value <= t, same FOM as
ds_cut_fom.py) without and with count_ds <= DS_CUT. Weights: per (group, geometry) scale of a yield run.

Run in LCG:
  source snakemake/envs/env_lcg.sh
  python3 feature_production/tools/other_density_fraction_study.py --run <yield run> --output <dir>
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

GROUPS = {12: 'CC_nue', 14: 'CC_numu', 112: 'NC_nue', 114: 'NC_numu'}
NAMES = list(GROUPS.values())
VIEWS, RANKS = ('vertical', 'horizontal'), (1, 2)
FRAC = 'silvia__scifi_%s_cluster%d_density_fraction'


def load(run, cache):
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    import uproot
    plan = json.loads((run/'plan.json').read_text())
    norms = json.loads((run/'plots/normalization.json').read_text())
    scale = {(n['group'], n['geometry']): float(n['scale']) for n in norms}
    branches = ['pdgCode', 'count_ds', 'scifi_other_clusters_qdc_fraction',
                'scifi_vertical_cluster_count', 'scifi_horizontal_cluster_count'] + \
               [FRAC % (v, r) for v in VIEWS for r in RANKS]
    cols = {k: [] for k in ('group', 'weight', 'count_ds', 'odf', 'oqf')}
    sources = sorted(Path(plan['source_directory']).iterdir(), key=lambda p: int(p.name))
    for i, src in enumerate(sources):
        geometry = json.loads((src/'validation.json').read_text())['source_geometry_id']
        with uproot.open(src/'features.root') as f:
            a = f['sndData'].arrays(branches, library='np')
        g = np.array([NAMES.index(GROUPS[abs(int(p))]) for p in a['pdgCode']], dtype=np.int8)
        total = np.zeros(len(g)); bad = np.zeros(len(g), bool)
        for v in VIEWS:
            for r in RANKS:
                x = a[FRAC % (v, r)]; exists = a['scifi_%s_cluster_count' % v] >= r
                bad |= exists & (x <= -900)
                total += np.where(exists & (x > -900), x, 0.)
        cols['odf'].append(np.where(bad, -999., 1. - total))
        cols['group'].append(g)
        cols['weight'].append(np.array([scale[(NAMES[k], geometry)] for k in g]))
        cols['count_ds'].append(a['count_ds'].astype(float))
        cols['oqf'].append(a['scifi_other_clusters_qdc_fraction'].astype(float))
        if i % 300 == 0:
            print('read', i, '/', len(sources), flush=True)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    np.savez(cache, **out)
    return out


def wstats(x, w):
    o = np.argsort(x); x, w = x[o], w[o]; c = np.cumsum(w)/w.sum()
    q = lambda p: float(x[np.searchsorted(c, p)])
    mean = float(np.average(x, weights=w))
    return dict(mean=mean, rms=float(math.sqrt(np.average((x-mean)**2, weights=w))),
                median=q(0.5), iqr=q(0.75)-q(0.25))


def scan(d, keep, a, divisor, cuts):
    sig = d['group'] == 0; valid = d['odf'] > -900
    s_tot = d['weight'][sig].sum()   # efficiency relative to all signal before this cut and any DS cut
    rows = []
    for t in cuts:
        p = keep & valid & (d['odf'] <= t)
        s = d['weight'][p & sig].sum(); b = d['weight'][p & ~sig].sum(); eff = s/s_tot
        row = dict(cut=float(t), S=float(s), B=float(b), eff_S=float(eff), fom=float(eff/(a/divisor + math.sqrt(b))),
                   fom_punzi=float(eff/(a/2 + math.sqrt(b))))
        for k, n in enumerate(NAMES):
            row['yield_'+n] = float(d['weight'][p & (d['group'] == k)].sum())
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--ds-cut', type=float, default=6.)
    ap.add_argument('--a', type=float, default=3.)
    ap.add_argument('--divisor', type=float, default=3.)
    ap.add_argument('--step', type=float, default=0.01)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    d = load(args.run, args.output/'events.npz')
    valid = d['odf'] > -900
    print('events', len(valid), 'undefined', int((~valid).sum()),
          'min/max valid %.4f %.4f' % (d['odf'][valid].min(), d['odf'][valid].max()))
    stats = {}
    for sel, keep in (('preselection', np.ones(len(valid), bool)), ('count_ds<=%g' % args.ds_cut, d['count_ds'] <= args.ds_cut)):
        stats[sel] = {}
        for k, n in enumerate(NAMES):
            m = keep & valid & (d['group'] == k)
            stats[sel][n] = dict(other_density_fraction=wstats(d['odf'][m], d['weight'][m]),
                                 other_qdc_fraction=wstats(d['oqf'][m], d['weight'][m]),
                                 yield_valid=float(d['weight'][m].sum()),
                                 undefined_fraction=float(d['weight'][keep & ~valid & (d['group'] == k)].sum() /
                                                          d['weight'][keep & (d['group'] == k)].sum()))
    cuts = np.round(np.arange(0, 1 + args.step/2, args.step), 6)
    scans = {'preselection': scan(d, np.ones(len(valid), bool), args.a, args.divisor, cuts),
             'count_ds<=%g' % args.ds_cut: scan(d, d['count_ds'] <= args.ds_cut, args.a, args.divisor, cuts)}
    best = {}
    for name, rows in scans.items():
        with open(args.output/('fom_scan_%s.csv' % name.replace('<=', '_le').replace(' ', '')), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        b = dict(max(rows, key=lambda r: r['fom'])); b['no_cut'] = rows[-1]
        near = [r['cut'] for r in rows if r['fom'] >= 0.98*b['fom']]; b['range_within_2pct'] = [min(near), max(near)]
        best[name] = b
    (args.output/'summary.json').write_text(json.dumps(dict(run=str(args.run), stats=stats, best=best), indent=1))
    for sel, st in stats.items():
        print('==', sel)
        for n, s in st.items():
            o, q = s['other_density_fraction'], s['other_qdc_fraction']
            print('  %-8s ODF mean %.3f rms %.3f median %.3f iqr %.3f | OQF mean %.3f median %.3f | undefined %.3f'
                  % (n, o['mean'], o['rms'], o['median'], o['iqr'], q['mean'], q['median'], s['undefined_fraction']))
    for name, b in best.items():
        print('FOM %-14s best t=%.2f eff_S=%.3f S=%.2f B=%.2f FOM=%.4f (no cut on ODF: FOM=%.4f) 98%%: %s'
              % (name, b['cut'], b['eff_S'], b['S'], b['B'], b['fom'], b['no_cut']['fom'], b['range_within_2pct']))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(CC_nue='blue', CC_numu='red', NC_nue='green', NC_numu='magenta')
    bins = np.linspace(0, 1, 51)
    for sel, keep in (('preselection', np.ones(len(valid), bool)), ('count_ds<=%g' % args.ds_cut, d['count_ds'] <= args.ds_cut)):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, var, title in ((axes[0], 'odf', 'Other cluster density fraction'), (axes[1], 'oqf', 'Other cluster QDC fraction')):
            for k, n in enumerate(NAMES):
                m = keep & valid & (d['group'] == k)
                ax.hist(d[var][m], bins=bins, weights=d['weight'][m], density=True, histtype='step', color=colors[n],
                        label='%s (median %.2f)' % (n.replace('_', ' '), stats[sel][n]['other_density_fraction' if var == 'odf' else 'other_qdc_fraction']['median']))
            ax.set_xlabel(title); ax.set_ylabel('Normalized to unit area'); ax.legend(frameon=False, fontsize=8)
        fig.suptitle('MC 2024, %s' % sel, fontsize=10); fig.tight_layout()
        tag = sel.replace('<=', '_le').replace(' ', '')
        for ext in ('pdf', 'png'):
            fig.savefig(args.output/('distributions_%s.%s' % (tag, ext)), dpi=150)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (name, rows), c in zip(scans.items(), ('C0', 'C1')):
        ax.plot([r['cut'] for r in rows], [r['fom'] for r in rows], color=c, label='%s (best t = %.2f)' % (name, best[name]['cut']))
        ax.plot(best[name]['cut'], best[name]['fom'], 'o', color=c, ms=4)
    ax.set_xlabel('Cut value t (other density fraction <= t)')
    ax.set_ylabel(r'FOM = $\varepsilon_S/(a/%g+\sqrt{B})$, a=%g' % (args.divisor, args.a))
    ax.set_title('Signal CC nue, 20 fb$^{-1}$', fontsize=10); ax.legend(frameon=False, fontsize=8); ax.set_xlim(0, 1)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(args.output/('fom_scan.'+ext), dpi=150)
    print('wrote', args.output)


if __name__ == '__main__':
    main()
