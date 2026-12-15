#!/usr/bin/env python3
"""2D plots of the testbeam BDT score against the cluster 1 density, MC and data drawn separately.

Question: does the score still follow the cluster 1 density inside one sample (same particle and
energy)? A clear correlation in a panel means the BDT ranks events by that variable there.

Inputs, from a bdt_testbeam.py output (--bdt): events.npz (event cache) and <variant>/model.json.
Nothing is retrained. MC uses only its test half (split >= 0.5), as in score_data_vs_mc; data is
testbeam_data_2024 (W, same detector as the MC). Panels: e 100/150/200 GeV and pi 180 GeV.
Events with the sentinel (<= -900) in the plotted variable are left out and counted in the title.

Outputs in --bdt/<variant>/score_vs_density/: score_vs_<var>_{mc,data}.{pdf,png} with the same axes
for MC and data, and correlation.csv (Pearson and Spearman per sample).

Run in LCG:
  source snakemake/envs/env_lcg.sh
  python3 feature_production/tools/bdt_score_vs_density.py --bdt <bdt_testbeam output dir>
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bdt_testbeam import EXTRA, FEATURES, MC  # noqa: E402

DATA = 'testbeam_data_2024'
SAMPLES = [(11, 100.), (11, 150.), (11, 200.), (211, 180.)]
VARIABLES = {
    'silvia__scifi_vertical_cluster1_density': ('V cluster 1 density', 'log', (1., 1e5)),
    'silvia__scifi_vertical_cluster1_density_fraction': ('V cluster 1 density fraction', 'lin', (0., 1.)),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bdt', type=Path, required=True, help='bdt_testbeam.py output directory')
    p.add_argument('--variants', nargs='+', default=['shower', 'shower_plus_ds'])
    a = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    import xgboost as xgb
    from scipy.stats import pearsonr, spearmanr

    d = dict(np.load(a.bdt/'events.npz', allow_pickle=False))
    for variant in a.variants:
        names = list(FEATURES) + (list(EXTRA) if variant == 'shower_plus_ds' else [])
        model = xgb.XGBClassifier(); model.load_model(a.bdt/variant/'model.json')
        X = np.column_stack([d[n] for n in names]); X[X <= -900] = np.nan
        s = model.predict_proba(X)[:, 1]
        out = a.bdt/variant/'score_vs_density'; out.mkdir(parents=True, exist_ok=True)
        rows = []
        for var, (label, scale, (lo, hi)) in VARIABLES.items():
            xb = np.logspace(np.log10(lo), np.log10(hi), 61) if scale == 'log' else np.linspace(lo, hi, 61)
            yb = np.linspace(0, 1, 41)
            for dom, tag in ((MC, 'mc'), (DATA, 'data')):
                fig, axes = plt.subplots(1, len(SAMPLES), figsize=(4.8 * len(SAMPLES), 4.2), squeeze=False)
                for ax, (pdg, e) in zip(axes[0], SAMPLES):
                    m = (d['domain'] == dom) & (d['pdg'] == pdg) & (d['energy'] == e)
                    if dom == MC:
                        m &= d['split'] >= 0.5
                    x, y = d[var][m], s[m]
                    ok = x > -900
                    if scale == 'log':
                        ok &= x > 0
                    n_bad = int((~ok).sum()); x, y = x[ok], y[ok]
                    part = 'e' if pdg == 11 else 'pi'
                    if len(x) > 2:
                        r_p, r_s = pearsonr(x, y)[0], spearmanr(x, y)[0]
                        h, _, _, im = ax.hist2d(x, y, bins=[xb, yb], norm=LogNorm(), cmap='viridis')
                        fig.colorbar(im, ax=ax, pad=0.02, label='events')
                    else:
                        r_p = r_s = float('nan')
                    ax.set_xscale(scale if scale == 'log' else 'linear')
                    ax.set_xlim(lo, hi); ax.set_ylim(0, 1)
                    ax.set_xlabel(label); ax.set_ylabel('BDT score')
                    ax.set_title('%s %g GeV, N=%d%s\nPearson %.2f, Spearman %.2f' % (
                        part, e, len(x), ', no value %d' % n_bad if n_bad else '', r_p, r_s), fontsize=10)
                    rows.append(dict(variable=var, domain=dom, particle=part, energy_gev=e, events=len(x),
                                     no_value=n_bad, pearson=r_p, spearman=r_s))
                fig.suptitle('Testbeam BDT (%s): score vs %s, %s' % (
                    variant, label, 'MC 2024 W, test half' if dom == MC else 'data 2024 W'))
                fig.tight_layout()
                stem = out/('score_vs_%s_%s' % (var.replace('silvia__scifi_', ''), tag))
                for ext in ('pdf', 'png'):
                    fig.savefig(stem.with_suffix('.' + ext), dpi=150, bbox_inches='tight')
                plt.close(fig)
        with open(out/'correlation.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(variant)
        for r in rows:
            print('  %-50s %-26s %-2s %5g  N=%7d  pearson %+.3f  spearman %+.3f' % (
                r['variable'], r['domain'], r['particle'], r['energy_gev'], r['events'], r['pearson'], r['spearman']))


if __name__ == '__main__':
    main()
