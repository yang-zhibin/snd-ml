#!/usr/bin/env python3
"""Per-energy FOM scan of a one-sided cut on a feature in testbeam MC: electrons = signal, pions = background.

FOM(t) = eff_S(t) / (a/D + sqrt(B(t)))   (same definition as ds_cut_fom.py; a = 3, D = 3 by default)
  eff_S(t) = S(t)/S_tot, S = MC electron events passing the cut, S_tot = all MC electron events at that energy
  B(t)     = MC pion events passing the cut (raw MC count, no normalization: testbeam runs are shape-only)
Cut: keep feature >= t (default) or feature <= t (--direction below). Sentinel values (e.g. -999,
no cluster) stay in the denominators and fail a >= cut with t >= 0.
Events: sources of a testbeam production run. Signal = |pdg| 11 records whose family contains
--signal-family, background = |pdg| 211 records whose family contains --background-family (default: MC
for both; for data e.g. --signal-family testbeam_data_2024 --background-family testbeam_data_2023_h8).

Run in LCG:
  source snakemake/envs/env_lcg.sh
  python3 feature_production/tools/testbeam_fom_scan.py --run <testbeam run dir> --output <dir>
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

SIGNAL_PDG, BACKGROUND_PDG = 11, 211


def load(run, feature, cache, sig_family, bkg_family):
    if cache.exists():
        d = np.load(cache)
        return {(int(p), float(e)): d['x_%d_%g' % (p, e)] for p, e in d['keys']}
    import uproot
    plan = json.loads((run/'plan.json').read_text())
    values = defaultdict(list)
    for i, job in enumerate(plan['jobs']):
        rec = job['record']
        pdg = abs(int(rec['source_pdg_code']))
        if not ((pdg == SIGNAL_PDG and sig_family in rec['family']) or
                (pdg == BACKGROUND_PDG and bkg_family in rec['family'])):
            continue
        src = run/'sources'/str(i)
        if not (src/'complete.json').exists():
            raise SystemExit('incomplete source %s' % src)
        with uproot.open(src/'features.root') as f:
            values[(pdg, float(rec['source_energy_gev']))].append(
                f['sndData'][feature].array(library='np').astype(float))
    out = {k: np.concatenate(v) for k, v in values.items()}
    np.savez(cache, keys=np.array(sorted(out)), **{'x_%d_%g' % k: v for k, v in out.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--feature', default='silvia__scifi_horizontal_cluster1_density_fraction')
    ap.add_argument('--label', default='Horizontal cluster 1 density fraction')
    ap.add_argument('--direction', choices=['above', 'below'], default='above', help='keep feature >= t or <= t')
    ap.add_argument('--a', type=float, default=3.)
    ap.add_argument('--divisor', type=float, default=3.)
    ap.add_argument('--tmin', type=float, default=0.)
    ap.add_argument('--tmax', type=float, default=1.)
    ap.add_argument('--step', type=float, default=0.01)
    ap.add_argument('--signal-family', default='testbeam_mc')
    ap.add_argument('--background-family', default='testbeam_mc')
    ap.add_argument('--signal-label', default='MC e$^-$')
    ap.add_argument('--background-label', default='MC $\\pi^+$')
    ap.add_argument('--pairs', default='', help="signal:background energies, e.g. '100:100,150:140'; default same energy")
    ap.add_argument('--fom-only', action='store_true', help='plot only the FOM panel (no efficiencies)')
    ap.add_argument('--trend', action='append', default=[],
                    help="repeatable: 'label|family:pdg:E|family:pdg:E+family:pdg:E' = label|signal|background sum")
    ap.add_argument('--signal-sample', default='',
                    help="explicit mode: one signal sample 'family:pdg:energy' (signed pdg), e.g. testbeam_data_2024:11:200")
    ap.add_argument('--background-samples', default='',
                    help="explicit mode: comma-separated 'family:pdg:energy[:label]'; each alone and all combined")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.trend:
        return trends(args)
    if args.signal_sample:
        return explicit(args)

    data = load(args.run, args.feature, args.output/'events.npz', args.signal_family, args.background_family)
    if args.pairs:
        pairs = [tuple(float(v) for v in item.split(':')) for item in args.pairs.split(',')]
        for es, eb in pairs:
            for key in ((SIGNAL_PDG, es), (BACKGROUND_PDG, eb)):
                if key not in data:
                    raise SystemExit('no events for |pdg| %d at %g GeV' % key)
    else:
        pairs = [(e, e) for e in sorted({e for p, e in data if p == SIGNAL_PDG} & {e for p, e in data if p == BACKGROUND_PDG})]
    used = {(SIGNAL_PDG, es) for es, _ in pairs} | {(BACKGROUND_PDG, eb) for _, eb in pairs}
    skipped = sorted(k for k in data if k not in used)
    name = lambda pr: '%g GeV' % pr[0] if pr[0] == pr[1] else 'e %g / pi %g GeV' % pr
    cuts = np.round(np.arange(args.tmin, args.tmax + args.step/2, args.step), 6)
    op = '>=' if args.direction == 'above' else '<='
    rows, best = [], {}
    for pr in pairs:
        xs, xb = data[(SIGNAL_PDG, pr[0])], data[(BACKGROUND_PDG, pr[1])]
        cand = []
        for t in cuts:
            ks = xs >= t if args.direction == 'above' else (xs <= t) & (xs > -900)
            kb = xb >= t if args.direction == 'above' else (xb <= t) & (xb > -900)
            s, b = int(ks.sum()), int(kb.sum())
            eff = s/len(xs)
            cand.append(dict(energy_gev=pr[0], bkg_energy_gev=pr[1], cut=t, S=s, B=b, S_tot=len(xs), B_tot=len(xb),
                             eff_S=eff, eff_B=b/len(xb), fom=eff/(args.a/args.divisor + math.sqrt(b)),
                             fom_punzi=eff/(args.a/2 + math.sqrt(b)),
                             B_tot_valid=int((xb > -900).sum()), S_tot_valid=int((xs > -900).sum())))
        rows += cand
        best[pr] = dict(max(cand, key=lambda r: r['fom']))
        best[pr]['best_punzi_cut'] = max(cand, key=lambda r: r['fom_punzi'])['cut']
    with open(args.output/'fom_scan.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = dict(run=str(args.run), feature=args.feature, cut='%s %s t' % (args.feature, op), a=args.a,
                   divisor=args.divisor, signal='%s, |pdg| 11' % args.signal_family,
                   background='%s, |pdg| 211, raw event counts' % args.background_family,
                   pairs=[list(pr) for pr in pairs], unused=[list(k) for k in skipped],
                   best={name(pr): best[pr] for pr in pairs})
    (args.output/'summary.json').write_text(json.dumps(summary, indent=1))
    print('cut: %s %s t; unused samples: %s' % (args.feature, op, skipped))
    print('%-18s %6s %6s %6s %6s %6s %8s %6s %s' % ('pair', 'best t', 'eff_S', 'eff_B', 'S', 'B', 'FOM', 'Punzi t', 'no-cluster frac S/B'))
    for pr in pairs:
        r = best[pr]
        print('%-18s %6.2f %6.3f %6.3f %6d %6d %8.5f %6.2f   %.3f / %.3f' % (name(pr), r['cut'], r['eff_S'], r['eff_B'], r['S'], r['B'],
              r['fom'], r['best_punzi_cut'], 1 - r['S_tot_valid']/r['S_tot'], 1 - r['B_tot_valid']/r['B_tot']))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(pairs)))
    if args.fom_only:
        fig, ax1 = plt.subplots(figsize=(7.5, 5)); ax2 = None
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 8), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1]))
    for pr, c in zip(pairs, colors):
        rr = [r for r in rows if (r['energy_gev'], r['bkg_energy_gev']) == pr]
        t = [r['cut'] for r in rr]
        ax1.plot(t, [r['fom'] for r in rr], color=c, label='%s (best t = %.2f)' % (name(pr), best[pr]['cut']))
        ax1.plot(best[pr]['cut'], best[pr]['fom'], 'o', color=c, ms=4)
        if ax2 is not None:
            ax2.plot(t, [r['eff_S'] for r in rr], color=c)
            ax2.plot(t, [r['eff_B'] for r in rr], color=c, ls='--')
    ax1.set_ylabel(r'FOM = $\varepsilon_S/(a/%g+\sqrt{B})$, a=%g' % (args.divisor, args.a))
    ax1.set_title('Testbeam: %s signal vs %s background\ncut %s %s t' % (args.signal_label, args.background_label, args.label, op), fontsize=10)
    ax1.legend(frameon=False, fontsize=8)
    if ax2 is not None:
        ax2.set_ylabel('Efficiency'); ax2.set_ylim(0, 1.05)
        ax2.plot([], [], 'k-', label=r'$\varepsilon_S$ (e$^-$)'); ax2.plot([], [], 'k--', label=r'$\varepsilon_B$ ($\pi^+$)')
        ax2.legend(frameon=False, fontsize=8)
    bottom = ax2 if ax2 is not None else ax1
    bottom.set_xlabel('Cut value t on ' + args.label); bottom.set_xlim(args.tmin, args.tmax)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(args.output/('fom_scan.'+ext), dpi=150)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([pr[0] for pr in pairs], [best[pr]['cut'] for pr in pairs], 'o-')
    ax.set_xlabel('Signal (e$^-$) beam energy (GeV)'); ax.set_ylabel('Optimal cut t (max FOM)')
    ax.set_title('%s %s t' % (args.label, op), fontsize=10)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(args.output/('best_cut_vs_energy.'+ext), dpi=150)
    print('wrote', args.output)


def load_samples(run, feature, specs):
    """specs: list of (family, signed pdg, energy). Returns one array per spec (exact family match)."""
    import uproot
    plan = json.loads((run/'plan.json').read_text())
    out = {spec: [] for spec in specs}
    for i, job in enumerate(plan['jobs']):
        rec = job['record']
        key = (rec['family'], int(rec['source_pdg_code']), float(rec['source_energy_gev']))
        if key not in out:
            continue
        src = run/'sources'/str(i)
        if not (src/'complete.json').exists():
            raise SystemExit('incomplete source %s' % src)
        with uproot.open(src/'features.root') as f:
            out[key].append(f['sndData'][feature].array(library='np').astype(float))
    for spec, parts in out.items():
        if not parts:
            raise SystemExit('no sources for %s' % (spec,))
    return {k: np.concatenate(v) for k, v in out.items()}


def explicit(args):
    """One signal sample against several background samples, each alone and all combined."""
    parse = lambda item: item.split(':')
    sig = parse(args.signal_sample); sig_key = (sig[0], int(sig[1]), float(sig[2]))
    bkgs = []
    for item in args.background_samples.split(','):
        f = parse(item)
        bkgs.append(((f[0], int(f[1]), float(f[2])), f[3] if len(f) > 3 else '%s %s %s GeV' % tuple(f[:3])))
    cache = args.output/'events.npz'
    specs = [sig_key] + [k for k, _ in bkgs]
    tag = lambda k: 'x_%s_%d_%g' % k
    if cache.exists():
        d = np.load(cache); values = {k: d[tag(k)] for k in specs}
    else:
        values = load_samples(args.run, args.feature, specs)
        np.savez(cache, **{tag(k): v for k, v in values.items()})
    xs = values[sig_key]
    curves = [(label, values[k]) for k, label in bkgs]
    if len(bkgs) > 1:
        curves.append(('combined: ' + ' + '.join(l for _, l in bkgs), np.concatenate([values[k] for k, _ in bkgs])))
    cuts = np.round(np.arange(args.tmin, args.tmax + args.step/2, args.step), 6)
    xs_sorted = np.sort(xs)
    rows, best = [], {}
    for label, xb in curves:
        xb_sorted = np.sort(xb)
        s = len(xs) - np.searchsorted(xs_sorted, cuts, side='left')   # events with x >= t
        b = len(xb) - np.searchsorted(xb_sorted, cuts, side='left')
        eff = s/len(xs)
        fom = eff/(args.a/args.divisor + np.sqrt(b)); punzi = eff/(args.a/2 + np.sqrt(b))
        cand = [dict(background=label, cut=float(t), S=int(si), B=int(bi), S_tot=len(xs), B_tot=len(xb),
                     eff_S=float(e), eff_B=bi/len(xb), fom=float(f), fom_punzi=float(p),
                     B_no_cluster=int((xb <= -900).sum()))
                for t, si, bi, e, f, p in zip(cuts, s, b, eff, fom, punzi)]
        rows += cand
        best[label] = dict(max(cand, key=lambda r: r['fom']))
        best[label]['best_punzi_cut'] = max(cand, key=lambda r: r['fom_punzi'])['cut']
        top = max(r['fom'] for r in cand)
        near = [r['cut'] for r in cand if r['fom'] >= 0.98*top]
        best[label]['range_within_2pct'] = [min(near), max(near)]
    with open(args.output/'fom_scan.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (args.output/'summary.json').write_text(json.dumps(dict(
        run=str(args.run), feature=args.feature, cut=args.feature + ' >= t', step=args.step, a=args.a,
        divisor=args.divisor, signal=list(sig_key), backgrounds=[list(k) + [l] for k, l in bkgs], best=best), indent=1))
    print('signal %s: %d events' % (sig_key, len(xs)))
    for label, r in best.items():
        print('%-45s t=%.3f eff_S=%.3f eff_B=%.3f S=%d B=%d/%d FOM=%.5f Punzi t=%.3f  FOM>=98%%max for t in [%.3f, %.3f]'
              % (label, r['cut'], r['eff_S'], r['eff_B'], r['S'], r['B'], r['B_tot'], r['fom'], r['best_punzi_cut'],
                 *r['range_within_2pct']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5))
    styles = ['C0', 'C3', 'k']
    for (label, _), c in zip(curves, styles):
        rr = [r for r in rows if r['background'] == label]
        ax.plot([r['cut'] for r in rr], [r['fom'] for r in rr], color=c, lw=1,
                label='%s (best t = %.3f)' % (label, best[label]['cut']))
        ax.plot(best[label]['cut'], best[label]['fom'], 'o', color=c, ms=4)
    ax.set_ylabel(r'FOM = $\varepsilon_S/(a/%g+\sqrt{B})$, a=%g' % (args.divisor, args.a))
    ax.set_xlabel('Cut value t on ' + args.label)
    ax.set_title('Signal: %s\ncut %s >= t, step %g' % (args.signal_label, args.label, args.step), fontsize=10)
    ax.set_xlim(args.tmin, args.tmax); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(args.output/('fom_scan.'+ext), dpi=150)
    print('wrote', args.output)


def trends(args):
    """Several curves, each one signal sample vs the sum of one or more background samples."""
    spec = lambda item: (item.split(':')[0], int(item.split(':')[1]), float(item.split(':')[2]))
    parsed = []
    for item in args.trend:
        label, sig, bkg = item.split('|')
        parsed.append((label, spec(sig), [spec(b) for b in bkg.split('+')]))
    keys = sorted({k for _, s_, bs in parsed for k in [s_] + bs})
    tag = lambda k: 'x_%s_%d_%g' % k
    cache = args.output/'events.npz'
    d = np.load(cache) if cache.exists() else None
    if d is not None and all(tag(k) in d for k in keys):
        values = {k: d[tag(k)] for k in keys}
    else:
        values = load_samples(args.run, args.feature, keys)
        np.savez(cache, **{tag(k): v for k, v in values.items()})
    cuts = np.round(np.arange(args.tmin, args.tmax + args.step/2, args.step), 6)
    rows, best = [], {}
    for label, sk, bks in parsed:
        xs = np.sort(values[sk]); xb = np.sort(np.concatenate([values[b] for b in bks]))
        s = len(xs) - np.searchsorted(xs, cuts, side='left'); b = len(xb) - np.searchsorted(xb, cuts, side='left')
        eff = s/len(xs); fom = eff/(args.a/args.divisor + np.sqrt(b)); punzi = eff/(args.a/2 + np.sqrt(b))
        cand = [dict(trend=label, cut=float(t), S=int(si), B=int(bi), S_tot=len(xs), B_tot=len(xb), eff_S=float(e),
                     eff_B=bi/len(xb), fom=float(f), fom_punzi=float(p_), S_no_cluster=int((xs <= -900).sum()),
                     B_no_cluster=int((xb <= -900).sum()))
                for t, si, bi, e, f, p_ in zip(cuts, s, b, eff, fom, punzi)]
        rows += cand
        r = best[label] = dict(max(cand, key=lambda r: r['fom']))
        r['best_punzi_cut'] = max(cand, key=lambda r: r['fom_punzi'])['cut']
        near = [c['cut'] for c in cand if c['fom'] >= 0.98*r['fom']]
        r['range_within_2pct'] = [min(near), max(near)]
        r['fom_no_cut'] = cand[0]['fom'] if cand[0]['cut'] <= -0 + 1e-12 else None
        r['signal'] = list(sk); r['backgrounds'] = [list(b_) for b_ in bks]
    with open(args.output/'fom_scan.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (args.output/'summary.json').write_text(json.dumps(dict(run=str(args.run), feature=args.feature,
        cut=args.feature + ' >= t', step=args.step, a=args.a, divisor=args.divisor, best=best), indent=1))
    for label, r in best.items():
        print('%-28s t=%.3f eff_S=%.3f eff_B=%.3f S=%d/%d B=%d/%d (no-cluster %d) FOM=%.5f Punzi t=%.3f 98%%: [%.3f, %.3f]'
              % (label, r['cut'], r['eff_S'], r['eff_B'], r['S'], r['S_tot'], r['B'], r['B_tot'], r['B_no_cluster'],
                 r['fom'], r['best_punzi_cut'], *r['range_within_2pct']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(parsed)))
    for (label, _, _), c in zip(parsed, colors):
        rr = [r for r in rows if r['trend'] == label]
        ax.plot([r['cut'] for r in rr], [r['fom'] for r in rr], color=c, lw=1,
                label='%s (best t = %.3f)' % (label, best[label]['cut']))
        ax.plot(best[label]['cut'], best[label]['fom'], 'o', color=c, ms=4)
    ax.set_ylabel(r'FOM = $\varepsilon_S/(a/%g+\sqrt{B})$, a=%g' % (args.divisor, args.a))
    ax.set_xlabel('Cut value t on ' + args.label)
    ax.set_title('Testbeam data: e$^-$ signal vs $\\pi$ background\ncut %s >= t, step %g' % (args.label, args.step), fontsize=10)
    ax.set_xlim(args.tmin, args.tmax); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(args.output/('fom_scan.'+ext), dpi=150)
    print('wrote', args.output)


if __name__ == '__main__':
    main()
