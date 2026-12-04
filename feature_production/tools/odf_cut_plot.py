#!/usr/bin/env python3
"""other_density_fraction yield plot of a finished run, redrawn with an extra count_ds cut.

Histograms are filled from the events.npz cache of other_density_fraction_study.py (full MC, per-event
yield weights from the same normalization), with the binning resolved by the run
(config/resolved.json, key 1d/other_density_fraction/selected), and drawn with the run's own
plot_comparison.draw_overlay settings. The no-cut histograms are first compared bin by bin with the
run's hist_yield; the script stops if they differ.

Run in LCG:
  source snakemake/envs/env_lcg.sh
  python3 feature_production/tools/odf_cut_plot.py --run <yield-20fb-other-density-v1> \
      --events <other-density-fraction-study>/events.npz --ds-max 6
Output: <run>/extra-plots/other_density_fraction/count_ds_le<N>/{plot.pdf,plot.png,summary.csv,validation.json}
"""
import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'evaluation_region_partitions'))
GROUPS = ['CC_nue', 'CC_numu', 'NC_nue', 'NC_numu']   # index = events.npz 'group'
KEY = '1d/other_density_fraction/selected'


def fill(ROOT, name, cfg, x, w):
    from make_group_hist import fold_overflow, fold_underflow
    h = ROOT.TH1D(name, '', int(cfg['bins']), float(cfg['range'][0]), float(cfg['range'][1]))
    h.Sumw2(); h.SetDirectory(0)
    if len(x):
        h.FillN(len(x), np.ascontiguousarray(x, dtype=float), np.ascontiguousarray(w, dtype=float))
    title = str(cfg.get('axis_title', 'other_density_fraction'))
    h.SetTitle(title); h.GetXaxis().SetTitle(title)
    h.GetYaxis().SetTitle(f"Events / {float(cfg['bin_width']):.6g}")
    if cfg.get('fold_underflow'): fold_underflow(h)
    if cfg.get('fold_overflow'): fold_overflow(h)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--events', type=Path, required=True)
    ap.add_argument('--ds-max', type=int, default=6)
    a = ap.parse_args()
    import ROOT
    ROOT.gROOT.SetBatch(True)
    import plot_comparison

    plan = json.loads((a.run/'plan.json').read_text())
    cfg = json.loads((a.run/'config/resolved.json').read_text())[KEY]
    d = np.load(a.events)
    valid = d['odf'] > -900

    # Validation: no-cut weighted histograms must reproduce the run's hist_yield.
    checks = {}
    for k, g in enumerate(GROUPS):
        m = (d['group'] == k) & valid
        mine = fill(ROOT, 'check_'+g, cfg, d['odf'][m], d['weight'][m])
        f = ROOT.TFile.Open(str(a.run/'histograms'/KEY/(g+'.root')))
        ref = f.Get('hist_yield')
        diff = max(abs(mine.GetBinContent(i) - ref.GetBinContent(i)) for i in range(ref.GetNbinsX()+2))
        checks[g] = dict(integral_npz=mine.Integral(), integral_run=ref.Integral(), max_bin_abs_diff=diff)
        f.Close()
        if diff > 1e-6*max(1., ref.GetMaximum()):
            sys.exit(f'validation failed for {g}: {checks[g]}')

    out = a.run/'extra-plots/other_density_fraction'/f'count_ds_le{a.ds_max}'
    out.mkdir(parents=True, exist_ok=True)
    cut = d['count_ds'] <= a.ds_max
    labels = plan['plot_settings']['plotting'].get('plot', {}).get('particle_labels', {})
    curves, rows = [], []
    for k, g in enumerate(GROUPS):
        sel = (d['group'] == k) & cut
        m = sel & valid
        h = fill(ROOT, 'yield_'+g, cfg, d['odf'][m], d['weight'][m])
        plotted, _ = plot_comparison.normalized_hist_for_plot(h, 'scaled_'+g, dict(cfg, plot_normalization='lumi'), 1., 1.)
        curves.append(dict(hist_scaled=plotted, scaled_integral=float(plotted.Integral()), group_name=g,
                           group_label=None if m.any() else labels.get(g, g)+' (no valid events)',
                           base_cut_key='none', extra_cut_key='none'))
        all_g = (d['group'] == k) & valid
        rows.append(dict(group=g, selection=f'count_ds <= {a.ds_max}', selected_entries=int(sel.sum()),
                         valid_entries=int(m.sum()), missing_entries=int(sel.sum()-m.sum()),
                         scaled_integral=float(plotted.Integral()),
                         yield_no_cut=float(d['weight'][all_g].sum()),
                         efficiency=float(d['weight'][m].sum()/d['weight'][all_g].sum()),
                         weighted_mean=float(np.average(d['odf'][m], weights=d['weight'][m])) if m.any() else ''))
    eval_cfg = copy.deepcopy(plan['plot_settings']['plotting'])
    eval_cfg.setdefault('plot', {})['normalization_label'] = 'Audited luminosity yields, 20 fb^{-1}'
    sel_name = f'count_ds_le{a.ds_max}'
    eval_cfg['plot'].update(region_preselection_label=f'Selection: count_ds <= {a.ds_max}',
                            region_labels={sel_name: sel_name})
    canvas = ROOT.TCanvas('production_plot', '', 1000, 800)
    plot_comparison.draw_overlay(canvas, out/'plot.pdf', 'other_density_fraction', cfg, eval_cfg,
                                 'particles_in_region', sel_name, 'other_density_fraction / '+sel_name, 1., curves)
    canvas.Close()
    import shutil, subprocess
    if shutil.which('pdftoppm'):   # canvas is cleared by draw_overlay; render the PNG from the PDF
        subprocess.run(['pdftoppm', '-png', '-r', '100', '-singlefile', str(out/'plot.pdf'), str(out/'plot')], check=True)
    with (out/'summary.csv').open('w', newline='') as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out/'validation.json').write_text(json.dumps(dict(events=str(a.events), no_cut_vs_run_hist_yield=checks,
                                                       resolved_config=cfg), indent=1))
    for r in rows:
        print(r)
    print('validation', json.dumps(checks))
    print('wrote', out)


if __name__ == '__main__':
    main()
