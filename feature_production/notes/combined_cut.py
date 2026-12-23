#!/usr/bin/env python3
"""Section 4 of testing_feature_value.md: does adding a cluster cut to the SND density cut help?

Same sample as sections 2-3 (CC nue vs NC nue + NC numu, 0 <= count_ds <= 6, events with every feature
valid, physics weights at 20 fb^-1). For each clustering feature X, three selections at the same signal
efficiency (default 70%):
  A  D >= d1             (SND density alone, reference)
  B  X >= x1             (feature alone)
  C  D >= d2 and X >= x2 (combined)
Tuning on the development half (split < 0.5): d1 and x1 are the tightest cuts keeping >= target of the
signal weight; for C, x2 is scanned over 101 values (0..1 in steps of 0.01 for fractions, the 0-99th
percentiles of X otherwise), d2 is retuned at each step and the pair with the lowest NC acceptance is kept.
The thresholds are then frozen. On the held-out half the NC acceptance at the target is read from the
curves obtained by varying D (A, and C at fixed x2) or X (B); events failing x2 stay in the denominator.
Relative NC reduction of C vs A = 1 - NC(C)/NC(A); 95% interval from paired bootstrap replicas of the
held-out events (resampled within each class, same replica for A and C).

Outputs in --output: <feature>_boundaries.png (A/B/C boundaries on the D-X maps, accepted region of C
shaded), <feature>_performance.png (NC acceptance vs signal efficiency for A, B, C), <feature>.pdf (both),
results.csv, summary.json.

Run from the repository root in the LCG environment, after single_feature.py has written events.npz:
  python3 feature_production/notes/combined_cut.py \
      --events /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/study-section2/events.npz \
      --output /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/study-section4
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from single_feature import FEATURES, SIGNAL, NC  # noqa: E402

D = 'density_sndsw_scifi'


def curve(y, d, x, w, floor):
    """Signal and NC efficiencies varying a D cut for events with x >= floor (floor None: vary x alone)."""
    score = x if floor is None else np.where(x >= floor, d, -1.0)
    b, s, cut = roc_curve(y, score, sample_weight=w, drop_intermediate=False)
    ok = cut >= 0
    return s[ok], b[ok], cut[ok]


def first_at(s, b, cut, target):
    i = np.searchsorted(s, target)
    return (None, None) if i == len(s) else (float(b[i]), float(cut[i]))


def at_target(y, d, x, w, floor, target):
    s, b, _ = curve(y, d, x, w, floor)
    i = np.searchsorted(s, target)
    if i == len(s) or i == 0:
        return None
    return float(np.interp(target, s[i - 1:i + 1], b[i - 1:i + 1]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--events', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--target', type=float, default=0.70)
    p.add_argument('--bootstrap', type=int, default=1000)
    a = p.parse_args()
    ev = dict(np.load(a.events))
    g, ds, w, split = ev['group'], ev['count_ds'], ev['weight'], ev['split']
    pre = np.isin(g, SIGNAL + NC) & (ds >= 0) & (ds <= 6)
    y = np.isin(g, SIGNAL)
    valid = np.logical_and.reduce([np.isfinite(ev[f]) & ok(ev[f]) for f, _, ok in FEATURES])
    dev, test = pre & valid & (split < 0.5), pre & valid & (split >= 0.5)
    a.output.mkdir(parents=True, exist_ok=True)
    d = ev[D]
    t = a.target

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import LogNorm

    rng = np.random.default_rng(42)
    strata = [np.flatnonzero(test & y), np.flatnonzero(test & ~y)]
    replicas = [np.concatenate([rng.choice(k, len(k)) for k in strata]) for _ in range(a.bootstrap)]
    results = []
    for f, label, _ in FEATURES:
        if f == D:
            continue
        x = ev[f]
        # Tuning on the development half.
        Dd, Xd, yd, wd = d[dev], x[dev], y[dev], w[dev]
        floor_a = 0.0 if 'fraction' in f else -np.inf  # every valid event: D alone
        nc_a, d1 = first_at(*curve(yd, Dd, Xd, wd, floor_a), t)
        sB, bB, cB = curve(yd, Dd, Xd, wd, None)
        nc_b, x1 = first_at(sB, bB, cB, t)
        floors = np.linspace(0, 1, 101) if 'fraction' in f else np.percentile(Xd, np.linspace(0, 99, 101))
        cands = []
        for fl in floors:
            nc, dc = first_at(*curve(yd, Dd, Xd, wd, fl), t)
            if nc is not None:
                cands.append((nc, float(fl), dc))
        nc_c, x2, d2 = min(cands)

        # Held-out half.
        Dt, Xt, yt, wt = d[test], x[test], y[test], w[test]
        A = at_target(yt, Dt, Xt, wt, floor_a, t)
        B = at_target(yt, Dt, Xt, wt, None, t)
        C = at_target(yt, Dt, Xt, wt, x2, t)
        gain = None if (A is None or C is None or A <= 0) else 1 - C / A
        draws = []
        for m in replicas:
            ra = at_target(y[m], d[m], x[m], w[m], floor_a, t)
            rc = at_target(y[m], d[m], x[m], w[m], x2, t)
            if ra and rc is not None:
                draws.append(1 - rc / ra)
        lo, hi = (np.percentile(draws, [2.5, 97.5]) if draws else (np.nan, np.nan))

        def frozen(cut_d, cut_x):
            passed = (d >= cut_d) & (x >= cut_x)
            return (float(np.average(passed[test & y], weights=w[test & y])),
                    float(np.average(passed[test & ~y], weights=w[test & ~y])))
        fa, fb, fc = frozen(d1, -np.inf), frozen(-np.inf, x1), frozen(d2, x2)
        r = dict(feature=f, label=label, d1=d1, x1=x1, d2=d2, x2=x2,
                 nc_A=A, nc_B=B, nc_C=C, reduction_C_vs_A=gain, ci95_low=float(lo), ci95_high=float(hi),
                 usable_replicas=len(draws), x2_is_loosest=bool(x2 == floors[0]),
                 frozen_sig_A=fa[0], frozen_nc_A=fa[1], frozen_sig_B=fb[0], frozen_nc_B=fb[1],
                 frozen_sig_C=fc[0], frozen_nc_C=fc[1])
        results.append(r)

        short = f.replace('silvia__scifi_', '').replace('scifi_', '')
        with PdfPages(a.output / ('%s.pdf' % short)) as pdf:
            # Boundaries on the maps (held-out half).
            dmax = np.percentile(Dt, 99.5)
            ylo, yhi = (0.0, 1.0) if 'fraction' in f else tuple(np.percentile(Xd, [0.5, 99.5]))
            xb, yb = np.linspace(0, dmax, 41), np.linspace(ylo, yhi, 41)
            hs = [np.histogram2d(np.clip(Dt[m], 0, dmax), np.clip(Xt[m], ylo, yhi), [xb, yb], weights=wt[m])[0] for m in (yt, ~yt)]
            hs = [h / h.sum() for h in hs]
            vmax = max(h.max() for h in hs)
            fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
            for ax, h, name in zip(axes, hs, (r'$\nu_e$ CC', 'NC')):
                im = ax.pcolormesh(xb, yb, np.where(h > 0, h, np.nan).T, norm=LogNorm(vmax * 1e-4, vmax), cmap='Greys')
                ax.fill_between([d2, dmax], x2, yhi, color='tab:green', alpha=0.18, label='C accepted')
                ax.axvline(d1, color='tab:blue', lw=2, label='A: D $\\geq$ %.0f' % d1)
                ax.axhline(x1, color='tab:orange', lw=2, label='B: X $\\geq$ %.3g' % x1)
                ax.plot([d2, d2, dmax], [yhi, x2, x2], color='tab:green', lw=2, label='C: D $\\geq$ %.0f, X $\\geq$ %.3g' % (d2, x2))
                ax.set_xlim(0, dmax); ax.set_ylim(ylo, yhi); ax.set_title(name); ax.set_xlabel('SND density D')
            axes[0].set_ylabel(label + ' (X)'); axes[1].legend(fontsize=7.5, loc='upper right')
            fig.colorbar(im, ax=axes, label='Fraction of events (unit area)')
            pdf.savefig(fig, bbox_inches='tight'); fig.savefig(a.output / ('%s_boundaries.png' % short), dpi=130, bbox_inches='tight')
            plt.close(fig)
            # Performance curves (held-out half).
            fig, ax = plt.subplots(figsize=(6.4, 5.2))
            for (fl, name, c) in ((floor_a, 'A: D alone', 'tab:blue'), (None, 'B: X alone', 'tab:orange'),
                                  (x2, 'C: D and X $\\geq$ %.3g' % x2, 'tab:green')):
                s, b, _ = curve(yt, Dt, Xt, wt, fl)
                ax.plot(s, b, color=c, lw=1.8, label=name)
            ax.axvline(t, color='grey', ls='--', lw=1)
            for v, c in ((A, 'tab:blue'), (B, 'tab:orange'), (C, 'tab:green')):
                if v is not None:
                    ax.plot([t], [v], 'o', color=c, ms=5)
            txt = 'NC at %d%% signal: A %.1f%%, B %.1f%%, C %.1f%%' % (round(100 * t), 100 * A, 100 * B, 100 * C)
            if gain is not None:
                txt += '\nC vs A: %.1f%% fewer NC [%.1f, %.1f]' % (100 * gain, 100 * lo, 100 * hi)
            ax.text(0.02, 0.97, txt, transform=ax.transAxes, va='top', fontsize=8)
            ax.set_xlabel(r'$\nu_e$ CC efficiency'); ax.set_ylabel('NC acceptance'); ax.set_yscale('log')
            ax.set_xlim(0.3, 1.0); ax.set_ylim(1e-3, 1.0); ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8, loc='lower right')
            ax.set_title('X = %s (held-out half)' % label, fontsize=10)
            pdf.savefig(fig, bbox_inches='tight'); fig.savefig(a.output / ('%s_performance.png' % short), dpi=130, bbox_inches='tight')
            plt.close(fig)

    with open(a.output / 'results.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(results[0])); wr.writeheader(); wr.writerows(results)
    (a.output / 'summary.json').write_text(json.dumps(dict(events=str(a.events), target=a.target, bootstrap=a.bootstrap,
                                                            test_signal=int((test & y).sum()), test_nc=int((test & ~y).sum()),
                                                            results=results), indent=1) + '\n')
    print('%-32s %7s %7s %7s %22s %8s   frozen cuts (D, X)' % ('X', 'NC A', 'NC B', 'NC C', 'C vs A [95%]', 'replicas'))
    for r in results:
        print('%-32s %6.1f%% %6.1f%% %6.1f%% %7.1f%% [%5.1f,%5.1f] %8d   A D>=%.0f | B X>=%.3g | C D>=%.0f X>=%.3g' % (
            r['label'], 100 * r['nc_A'], 100 * r['nc_B'], 100 * r['nc_C'], 100 * (r['reduction_C_vs_A'] or np.nan),
            100 * r['ci95_low'], 100 * r['ci95_high'], r['usable_replicas'], r['d1'], r['x1'], r['d2'], r['x2']))


if __name__ == '__main__':
    main()
