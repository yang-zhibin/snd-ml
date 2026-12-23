#!/usr/bin/env python3
"""Section 3 of testing_feature_value.md: what does clustering add at similar SND density?

Same sample as section 2 (single_feature.py): CC nue (signal) vs NC nue + NC numu, 0 <= count_ds <= 6,
physics weights at 20 fb^-1, events with every feature valid. The six D intervals are checked on the
development half (both classes must have enough entries); all plots and numbers use the held-out half.
Score direction: higher value = more signal-like for every feature (as found in section 2), the same
in every interval.

For each clustering feature X (H/V cluster 1 density fraction, H/V cluster 1 width, cluster QDC per hit):
  page 1  2D unit-area maps of D (x) vs X (y), CC nue and NC side by side, common colour scale;
  page 2  five D intervals (the sixth, D >= 25000, merged for statistics): X for CC nue and NC (each normalised separately), counts and AUC per interval;
  page 3  AUC of X inside D bins of 1000 (and 500, 2000) vs D, bootstrap errors, line at 0.50.
Summary (conditional_auc.compare): AUC within D bins averaged with weights min(S, B) per bin, pooled AUC
after matching the class weights per bin, and the same for D itself (control).

Run from the repository root in the LCG environment, after single_feature.py has written events.npz:
  python3 feature_production/notes/density_matched.py \
      --events /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/study-section2/events.npz \
      --output /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/study-section3
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from conditional_auc import compare  # noqa: E402
from single_feature import FEATURES, SIGNAL, NC, auc  # noqa: E402

D = 'density_sndsw_scifi'
EDGES = [0, 5000, 10000, 15000, 20000, np.inf]  # D >= 25000 had only 127 NC on dev: merged with 20000-25000
STEPS = (500, 1000, 2000)
MIN_ENTRIES = 200  # per class and interval on the development half


def binned_auc(y, d, x, w, lo, hi, rng, n_boot):
    m = (d >= lo) & (d < hi) & (w > 0)
    s, b = m & y, m & ~y
    if s.sum() < 2 or b.sum() < 2:
        return None
    value = auc(y[m], x[m], w[m])
    idx = [np.flatnonzero(s), np.flatnonzero(b)]
    boot = []
    for _ in range(n_boot):
        k = np.concatenate([rng.choice(i, len(i)) for i in idx])
        boot.append(auc(y[k], x[k], w[k]))
    return dict(lo=lo, hi=hi, n_sig=int(s.sum()), n_nc=int(b.sum()), w_sig=float(w[s].sum()), w_nc=float(w[b].sum()),
                auc=value, err=float(np.std(boot)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--events', type=Path, required=True, help='events.npz written by single_feature.py')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=100)
    a = p.parse_args()
    ev = dict(np.load(a.events))
    g, ds, w, split = ev['group'], ev['count_ds'], ev['weight'], ev['split']
    pre = np.isin(g, SIGNAL + NC) & (ds >= 0) & (ds <= 6)
    y = np.isin(g, SIGNAL)
    valid = np.logical_and.reduce([np.isfinite(ev[f]) & ok(ev[f]) for f, _, ok in FEATURES])
    common = pre & valid
    dev, test = common & (split < 0.5), common & (split >= 0.5)
    a.output.mkdir(parents=True, exist_ok=True)

    # Interval check on the development half.
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = dev & (ev[D] >= lo) & (ev[D] < hi)
        ns, nb = int((m & y).sum()), int((m & ~y).sum())
        print('dev interval [%g, %g): CC nue %d, NC %d%s' % (lo, hi, ns, nb, '' if min(ns, nb) >= MIN_ENTRIES else '  <-- few'))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import LogNorm

    rng = np.random.default_rng(42)
    d, yt, wt = ev[D][test], y[test], w[test]
    dmax = np.percentile(d, 99.5)
    summary, rows = {}, []
    labels = {f: l for f, l, _ in FEATURES}
    for f, label, _ in FEATURES:
        if f == D:
            continue
        x = ev[f][test]
        lo_x, hi_x = (0.0, 1.0) if 'fraction' in f else tuple(np.percentile(ev[f][dev], [0.5, 99.5]))
        short = f.replace('silvia__scifi_', '').replace('scifi_', '')
        with PdfPages(a.output / ('%s.pdf' % short)) as pdf:
            # Page 1: 2D maps.
            xb, yb = np.linspace(0, dmax, 41), np.linspace(lo_x, hi_x, 41)
            hs = [np.histogram2d(np.clip(d[m], 0, dmax), np.clip(x[m], lo_x, hi_x), [xb, yb], weights=wt[m])[0]
                  for m in (yt, ~yt)]
            hs = [h / h.sum() for h in hs]
            vmax = max(h.max() for h in hs); vmin = vmax * 1e-4
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
            for ax, h, name in zip(axes, hs, (r'$\nu_e$ CC', 'NC')):
                im = ax.pcolormesh(xb, yb, np.where(h > 0, h, np.nan).T, norm=LogNorm(vmin, vmax), cmap='viridis')
                ax.set_title(name); ax.set_xlabel('SND density D')
            axes[0].set_ylabel(label)
            fig.colorbar(im, ax=axes, label='Fraction of events (unit area)')
            pdf.savefig(fig, bbox_inches='tight'); fig.savefig(a.output / ('%s_maps.png' % short), dpi=130, bbox_inches='tight')
            plt.close(fig)

            # Page 2: six D intervals.
            fig, axes = plt.subplots(2, 3, figsize=(13, 7))
            edges = np.linspace(lo_x, hi_x, 31)
            six = []
            for ax in list(axes.flat)[len(EDGES) - 1:]:
                ax.axis('off')
            for ax, lo, hi in zip(axes.flat, EDGES[:-1], EDGES[1:]):
                r = binned_auc(yt, d, x, wt, lo, hi, rng, a.bootstrap)
                six.append(r)
                for m, c, name in ((yt, 'tab:blue', r'$\nu_e$ CC'), (~yt, 'tab:red', 'NC')):
                    k = m & (d >= lo) & (d < hi)
                    if k.sum():
                        ax.hist(np.clip(x[k], lo_x, hi_x), bins=edges, weights=wt[k], density=True, histtype='step',
                                lw=1.5, color=c, label='%s N=%d' % (name, k.sum()))
                title = 'D $\\geq$ %g' % lo if not np.isfinite(hi) else '%g $\\leq$ D < %g' % (lo, hi)
                if r:
                    title += '   AUC %.3f $\\pm$ %.3f' % (r['auc'], r['err'])
                ax.set_title(title, fontsize=9); ax.set_xlabel(label, fontsize=8); ax.legend(fontsize=7); ax.grid(alpha=0.3)
            fig.tight_layout()
            pdf.savefig(fig); fig.savefig(a.output / ('%s_six.png' % short), dpi=130); plt.close(fig)

            # Page 3: AUC vs D in fine bins.
            fig, ax = plt.subplots(figsize=(7, 4.6))
            fine = {}
            for step, mk in zip(STEPS, ('s', 'o', '^')):
                pts = [binned_auc(yt, d, x, wt, lo, lo + step, rng, a.bootstrap // 2)
                       for lo in np.arange(0, dmax, step)]
                pts = [q for q in pts if q and min(q['n_sig'], q['n_nc']) >= 20]
                fine[step] = pts
                ax.errorbar([(q['lo'] + q['hi']) / 2 for q in pts], [q['auc'] for q in pts], [q['err'] for q in pts],
                            fmt=mk, ms=3.5, capsize=0, label='bins of %d' % step, alpha=0.85 if step == 1000 else 0.5)
            ax.axhline(0.5, color='grey', ls='--')
            ax.set_xlabel('SND density D'); ax.set_ylabel('AUC of %s inside the D bin' % label, fontsize=9)
            ax.set_ylim(0.3, 1.0); ax.grid(alpha=0.3); ax.legend(fontsize=8)
            pdf.savefig(fig, bbox_inches='tight'); fig.savefig(a.output / ('%s_auc_vs_d.png' % short), dpi=130, bbox_inches='tight')
            plt.close(fig)

        res = {}
        for step in STEPS:
            _, _, within, pooled, control = compare(yt, d, x, wt, step=step)
            res[step] = dict(conditional_auc=float(within), pooled_matched_auc=float(pooled), density_control_auc=float(control))
        summary[f] = dict(label=label, overall_auc=auc(yt, x, wt), six_intervals=six, by_step=res)
        for r in six:
            if r:
                rows.append(dict(feature=f, d_low=r['lo'], d_high=r['hi'], n_sig=r['n_sig'], n_nc=r['n_nc'],
                                 auc=r['auc'], auc_err=r['err']))

    with open(a.output / 'six_intervals.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    (a.output / 'summary.json').write_text(json.dumps(dict(events=str(a.events), edges=[str(e) for e in EDGES],
                                                            test_signal=int(yt.sum()), test_nc=int((~yt).sum()),
                                                            features=summary), indent=1) + '\n')
    print('\n%-32s %8s %28s %10s' % ('feature', 'overall', 'conditional AUC (500/1000/2000)', 'D control'))
    for f, s in summary.items():
        c = [s['by_step'][k]['conditional_auc'] for k in STEPS]
        print('%-32s %8.3f %12.3f %7.3f %7.3f %10.3f' % (s['label'], s['overall_auc'], *c, s['by_step'][1000]['density_control_auc']))
    print('\nAUC in the D intervals (held-out half):')
    for f, s in summary.items():
        print('%-32s ' % s['label'] + '  '.join('%.3f' % r['auc'] if r else '  -  ' for r in s['six_intervals']))


if __name__ == '__main__':
    main()
