#!/usr/bin/env python3
"""Figure-of-merit scan of the DS-hit cut (count_ds <= t) for nu_e CC signal selection.

FOM(t) = eff_S(t) / (a/D + sqrt(B(t)))
  eff_S(t) = S(t) / S_tot   (S = weighted signal yield, S_tot = signal before the DS cut)
  B(t)     = weighted background yield passing the cut
  a = 3, D = 3 by default (user definition); D = 2 gives the Punzi FOM.
Yields are at the target exposure of a yield-normalized run (normalization.json
gives the per (group, geometry) scale). Events are those in the reused source
features.root files (baseline selection already applied by production).

Run in LCG (uproot, numpy, matplotlib):
  source snakemake/envs/env_lcg.sh
  python3 feature_production/tools/ds_cut_fom.py --run <yield run dir> --output <dir>
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

GROUPS = {12: 'CC_nue', 14: 'CC_numu', 112: 'NC_nue', 114: 'NC_numu'}


def load_events(run, cache):
    if cache.exists():
        data = np.load(cache)
        return data['count_ds'], data['group'], data['weight']
    import uproot
    plan = json.loads((run/'plan.json').read_text())
    norms = json.loads((run/'plots/normalization.json').read_text())
    scale = {(n['group'], n['geometry']): float(n['scale']) for n in norms}
    names = list(GROUPS.values())
    ds, grp, wgt = [], [], []
    sources = sorted(Path(plan['source_directory']).iterdir(), key=lambda p: int(p.name))
    for i, src in enumerate(sources):
        geometry = json.loads((src/'validation.json').read_text())['source_geometry_id']
        with uproot.open(src/'features.root') as f:
            a = f['sndData'].arrays(['count_ds', 'pdgCode'], library='np')
        g = np.array([names.index(GROUPS[abs(int(p))]) for p in a['pdgCode']], dtype=np.int8)
        w = np.array([scale[(names[k], geometry)] for k in g])
        ds.append(a['count_ds'].astype(float)); grp.append(g); wgt.append(w)
        if i % 200 == 0:
            print('read', i, '/', len(sources), flush=True)
    ds, grp, wgt = np.concatenate(ds), np.concatenate(grp), np.concatenate(wgt)
    np.savez(cache, count_ds=ds, group=grp, weight=wgt)
    return ds, grp, wgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--signal', default='CC_nue', help='comma-separated signal groups')
    ap.add_argument('--a', type=float, default=3.)
    ap.add_argument('--divisor', type=float, default=3., help='FOM denominator a/divisor (Punzi: 2)')
    ap.add_argument('--tmin', type=float, default=0.)
    ap.add_argument('--tmax', type=float, default=30.)
    ap.add_argument('--step', type=float, default=0.2)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    ds, grp, wgt = load_events(args.run, args.output/'events.npz')
    names = list(GROUPS.values())
    signal = [names.index(s) for s in args.signal.split(',')]
    is_sig = np.isin(grp, signal)
    totals = {n: float(wgt[grp == k].sum()) for k, n in enumerate(names)}
    raw = {n: int((grp == k).sum()) for k, n in enumerate(names)}
    print('Total yields:', {k: round(v, 2) for k, v in totals.items()}, 'raw MC events:', raw)
    s_tot = float(wgt[is_sig].sum())

    cuts = np.round(np.arange(args.tmin, args.tmax + args.step/2, args.step), 6)
    rows = []
    for t in cuts:
        keep = ds <= t
        s = float(wgt[keep & is_sig].sum()); b = float(wgt[keep & ~is_sig].sum())
        eff = s/s_tot
        row = dict(cut=t, S=s, B=b, eff_S=eff, eff_B=b/float(wgt[~is_sig].sum()),
                   fom=eff/(args.a/args.divisor + math.sqrt(b)),
                   fom_punzi=eff/(args.a/2 + math.sqrt(b)),
                   s_over_sqrt_b=s/math.sqrt(b) if b > 0 else float('nan'))
        for k, n in enumerate(names):
            row['yield_'+n] = float(wgt[keep & (grp == k)].sum())
        rows.append(row)
    with open(args.output/'fom_scan.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    best = max(rows, key=lambda r: r['fom'])
    best_p = max(rows, key=lambda r: r['fom_punzi'])
    summary = dict(run=str(args.run), signal=args.signal, a=args.a, divisor=args.divisor,
                   cut='count_ds <= t', totals=totals, raw_events=raw, best=best, best_punzi=best_p,
                   at_zero=rows[0])
    (args.output/'summary.json').write_text(json.dumps(summary, indent=1))
    print('Best cut (FOM a/%g):' % args.divisor, {k: round(v, 4) for k, v in best.items()})
    print('Best cut (Punzi a/2):', {k: round(v, 4) for k, v in best_p.items()})

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = np.array([r['cut'] for r in rows])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 7.5), sharex=True,
                                   gridspec_kw=dict(height_ratios=[1.2, 1]))
    mk = dict(marker='o', ms=3) if len(rows) <= 100 else {}
    ax1.step(t, [r['fom'] for r in rows], where='post', color='C0', **mk,
             label=r'$\varepsilon_S/(a/%g+\sqrt{B})$, a=%g' % (args.divisor, args.a))
    ax1.axvline(best['cut'], color='C0', ls=':', lw=1)
    ax1.set_ylabel('Figure of merit')
    ax1.set_title(r'DS hits cut scan, signal %s, 20 fb$^{-1}$' % args.signal.replace('_', ' '))
    ax1.legend(frameon=False)
    ax1.annotate('max at t = %.1f\nFOM = %.4f' % (best['cut'], best['fom']), xy=(best['cut'], best['fom']),
                 xytext=(0.55, 0.25), textcoords='axes fraction', arrowprops=dict(arrowstyle='->', lw=0.8))
    ax2.step(t, [r['eff_S'] for r in rows], where='post', color='C1', **mk, label=r'$\varepsilon_S$ (signal efficiency)')
    ax2.step(t, [r['eff_B'] for r in rows], where='post', color='C2', **mk, label=r'$\varepsilon_B$ (background efficiency)')
    ax2.set_ylim(0, 1.05); ax2.set_ylabel('Efficiency'); ax2.set_xlabel(r'Cut value $t$ on DS hit count')
    ax3 = ax2.twinx()
    ax3.step(t, [r['B'] for r in rows], where='post', color='grey', ls='--', label='B (events)')
    ax3.set_ylabel('Background events B at 20 fb$^{-1}$')
    h1, l1 = ax2.get_legend_handles_labels(); h3, l3 = ax3.get_legend_handles_labels()
    ax2.legend(h1+h3, l1+l3, frameon=False, loc='center right')
    ax2.set_xlim(args.tmin, args.tmax)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(args.output/('fom_ds_cut.'+ext), dpi=150)
    print('wrote', args.output)


if __name__ == '__main__':
    main()
