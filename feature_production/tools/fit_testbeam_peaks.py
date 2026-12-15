#!/usr/bin/env python3
"""Gaussian peak position of testbeam feature distributions versus beam energy.

For every curve (particle x dataset x energy) of a finished testbeam production
run, fit a Gaussian around the distribution peak and record the fitted mean.
Then plot peak position versus beam energy, separately for MC and for data,
with electrons and pions overlaid. Default features: the cluster-1 density
fractions (expected energy independent) and the cluster-1 densities.

Detector setups are never mixed: tungsten (2024, W walls) and iron (2023 H8,
Fe walls) are fitted and plotted separately (--setups, default W Fe).

Fit: start at the highest bin above xmin + f*(xmax-xmin) (f = --min-x-fraction,
default per feature: 0.04 for fractions, i.e. x > 0.04, skipping the near-zero
spike of diffuse hadronic showers; 0.02 = the first bin for densities), then iterate a Gaussian fit in
[mean - K*sigma, mean + K*sigma] (K = --window, default 1.5) until it is stable.
Curves whose maximum sits in the first/last bin are fitted the same way but
flagged in peaks.csv (edge_peak = 1). Curves without a peak above --min-x (fitted
mean pinned to the window edge, has_peak = 0) are kept in peaks.csv but left out
of the fit pages' curves and of the peak-vs-energy plots.

Output (default <run>/peak-vs-energy/<selection>/<feature>/), tungsten:
  fits.pdf                one page per energy: histograms + fitted Gaussians
  peak_vs_energy_mc.pdf   e and pi MC: fitted peak vs E
  peak_vs_energy_data.pdf e and pi data: fitted peak vs E
  peak_vs_energy_data_W_Fe.pdf  with --combined-data: data of both setups on one plot
                          (W e and pi plus Fe pi; each setup is its own series, never merged)
  peak_vs_energy_data_vs_mc_electron.pdf  e data and e MC peaks vs E, (MC - data)/data
                          below (--compare-pdg, default 11; only when both exist)
iron: the same names with suffix _Fe (only files with curves are written);
  peaks.csv in the output root: fit results (mean, sigma, errors, chi2/ndf, flags)

Run inside the LCG environment (node with working CVMFS):
  source snakemake/envs/env_lcg.sh
  python3 feature_production/tools/fit_testbeam_peaks.py <run-dir>
      [--features silvia__scifi_horizontal_cluster1_density_fraction ...]
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_testbeam_by_energy as tb  # noqa: E402  (shared loading, labels, styles)

ROOT = tb.ROOT

DEFAULT_FEATURES = [
    'silvia__scifi_horizontal_cluster1_density_fraction',
    'silvia__scifi_vertical_cluster1_density_fraction',
    'silvia__scifi_horizontal_cluster1_density',
    'silvia__scifi_vertical_cluster1_density',
    'density_sndsw_scifi',  # SND density
    'silvia__scifi_horizontal_cluster1_width',
    'silvia__scifi_vertical_cluster1_width',
]
SETUP_SUFFIX = {'W': '', 'Fe': '_Fe'}
COMPARE_NAMES = {11: 'electron', -11: 'positron', 211: 'piplus', -211: 'piminus'}
# Lowest fraction of the x axis ignored in peak search/fit: fractions skip x < 0.04;
# densities (50 bins of ~750) skip only the first bin, which holds no-shower events.
MIN_X_FRACTION = {'_density_fraction': 0.04, '_density': 0.02}


def default_min_x_fraction(feature):
    for ending, value in MIN_X_FRACTION.items():
        if feature.endswith(ending):
            return value
    return 0.04
# Known problematic data runs, annotated on the data plots only when the run's plan.json
# actually contains that partition for the (domain, pdg, energy) curve (see task notes 2026-11-26;
# the default catalogue replaced run 100890 by run 100916 on 2026-11-28).
FLAGGED_RUNS = {('testbeam_data_2024', 11, 100, 'run_100890'):
                'e^{-} 100 GeV data: run 100890 (75% empty, not a clean e^{-} sample)'}
FLAGGED = {}  # (domain, pdg, energy) -> note, filled by set_flagged() from the run's plan.json


def set_flagged(run):
    """Activate the FLAGGED_RUNS notes whose partition is present in <run>/plan.json."""
    import json
    FLAGGED.clear()
    plan_path = run / 'plan.json'
    if not plan_path.exists():
        return
    present = set()
    for job in json.loads(plan_path.read_text())['jobs']:
        record = job['record']
        try:
            present.add((record['family'], int(record['source_pdg_code']),
                         round(float(record['source_energy_gev'])), record['partition']))
        except (KeyError, ValueError):
            continue
    for (domain, pdg, energy, partition), text in FLAGGED_RUNS.items():
        if (domain, pdg, energy, partition) in present:
            FLAGGED[(domain, pdg, energy)] = text
SERIES_MARKERS = {('mc', 11): 20, ('mc', 211): 21, ('mc', -211): 25,
                  ('data', 11): 20, ('data', 211): 21, ('data', -211): 25}


def fit_peak(hist, window, name, min_x_fraction):
    """Iterative Gaussian fit around the peak above xmin + f*(xmax - xmin). None if empty."""
    axis = hist.GetXaxis()
    nbins = axis.GetNbins()
    min_x = axis.GetXmin() + min_x_fraction * (axis.GetXmax() - axis.GetXmin())
    first = max(1, axis.FindBin(min_x + 1e-9)) if min_x is not None else 1
    if axis.GetBinLowEdge(first) < min_x if min_x is not None else False:
        first += 1
    if hist.Integral(first, nbins) <= 0:
        return None
    peak_bin = max(range(first, nbins + 1), key=hist.GetBinContent)
    mean = axis.GetBinCenter(peak_bin)
    sigma = max(hist.GetStdDev(), 2 * axis.GetBinWidth(1)) / 2
    func = None
    for _ in range(6):
        xmin = axis.GetBinLowEdge(first)
        low = max(xmin, mean - window * sigma)
        high = min(axis.GetXmax(), mean + window * sigma)
        # keep at least 5 bins in the fit window
        while axis.FindBin(high) - axis.FindBin(low) < 4 and (low > xmin or high < axis.GetXmax()):
            low = max(xmin, low - axis.GetBinWidth(1))
            high = min(axis.GetXmax(), high + axis.GetBinWidth(1))
        func = ROOT.TF1(name, 'gaus', low, high)
        func.SetParameters(hist.GetBinContent(peak_bin), mean, sigma)
        func.SetParLimits(1, low, high)
        func.SetParLimits(2, 0.25 * axis.GetBinWidth(1), axis.GetXmax() - axis.GetXmin())
        result = hist.Fit(func, 'QNRS')
        new_mean, new_sigma = func.GetParameter(1), abs(func.GetParameter(2))
        stable = abs(new_mean - mean) < 0.05 * axis.GetBinWidth(1) and abs(new_sigma - sigma) < 0.05 * sigma
        mean, sigma = new_mean, new_sigma
        if stable:
            break
    ndf = func.GetNDF()
    fitted = func.GetParameter(1)
    tolerance = 0.25 * axis.GetBinWidth(1)
    # A mean pinned to the fit-window edge means the curve has no peak above min_x.
    has_peak = int(result is not None and int(result.Status()) == 0 and
                   low + tolerance < fitted < high - tolerance and peak_bin != first)
    return dict(has_peak=has_peak, func=func, mean=func.GetParameter(1), mean_err=func.GetParError(1),
                sigma=abs(func.GetParameter(2)), sigma_err=func.GetParError(2),
                chi2_ndf=func.GetChisquare() / ndf if ndf > 0 else float('nan'),
                fit_low=low, fit_high=high, status=int(result.Status()) if result else -1,
                edge_peak=int(peak_bin in (first, nbins)))


def draw_fit_page(canvas, curves, energy, feature, axis_title, keep):
    """Histograms (unit area) with their fitted Gaussians for one energy."""
    tb.draw_energy(canvas, curves, energy, feature, axis_title, False, keep)
    for curve in curves:
        fit = curve.get('fit')
        if not fit or not fit['has_peak']:
            continue
        func = fit['func']
        func.SetLineColor(curve['plotted'].GetLineColor())
        func.SetLineWidth(2)
        func.SetLineStyle(2 if curve['kind'] == 'mc' else 1)
        func.SetNpx(400)
        func.Draw('SAME')
        keep.append(func)


def series_key(curve):
    return (curve['kind'], curve['pdg'], curve['domain'])


def draw_trend(path, curves, kind, feature, axis_title, keep):
    """Fitted peak vs beam energy for one kind ('mc' or 'data'), e and pi overlaid."""
    series = {}
    for curve in curves:
        if curve['kind'] != kind or not curve.get('fit') or not curve['fit']['has_peak']:
            continue
        series.setdefault(series_key(curve), []).append(curve)
    canvas = ROOT.TCanvas('trend_%s_%s' % (feature, kind), '', 900, 700)
    canvas.SetLeftMargin(0.13)
    canvas.SetRightMargin(0.04)
    canvas.SetTopMargin(0.08)
    keep.append(canvas)
    if not series:
        return None
    values = [c['fit']['mean'] for group in series.values() for c in group]
    span = max(values) - min(values)
    ylo = max(0.0, min(values) - 0.4 * max(span, 0.05))
    yhi = max(values) + (0.9 + 0.12 * len(series)) * max(span, 0.05)
    frame = canvas.DrawFrame(0, ylo, 330, yhi)
    frame.GetXaxis().SetTitle('Beam energy (GeV)')
    frame.GetYaxis().SetTitle('Fitted Gaussian peak')
    frame.GetYaxis().SetTitleOffset(1.3)
    legend = ROOT.TLegend(0.15, 0.91 - 0.055 * len(series), 0.96, 0.91)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)
    legend.SetTextSize(0.028)
    for key in sorted(series, key=lambda k: (abs(k[1]) != 11, k[1], k[2])):
        group = sorted(series[key], key=lambda c: c['energy'])
        graph = ROOT.TGraphErrors(len(group))
        for i, curve in enumerate(group):
            graph.SetPoint(i, curve['energy'], curve['fit']['mean'])
            graph.SetPointError(i, 0.0, curve['fit']['mean_err'])
        color = tb.COLORS.get((key[1], key[0]), ROOT.kGray + 2)
        graph.SetLineColor(color)
        graph.SetMarkerColor(color)
        marker = tb.DATA_MARKERS.get(key[2], SERIES_MARKERS.get((key[0], key[1]), 20)) if kind == 'data' \
            else SERIES_MARKERS.get((key[0], key[1]), 20)
        if kind == 'data' and key[1] == -211:
            marker = 25 if key[2] == 'testbeam_data_2024' else 26
        graph.SetMarkerStyle(marker)
        graph.SetMarkerSize(1.3)
        graph.SetLineWidth(2)
        graph.Draw('LP SAME')
        first = group[0]
        text = '%s %s, %s' % (tb.PARTICLES.get(key[1], str(key[1])), tb.DOMAIN_LABELS.get(key[2], key[2]),
                              tb.geometry_label(first['geometries']))
        legend.AddEntry(graph, text, 'lp')
        keep.append(graph)
    legend.Draw()
    keep.append(legend)
    notes = [text for (domain, pdg, energy), text in FLAGGED.items()
             if kind == 'data' and any(c['domain'] == domain and c['pdg'] == pdg and round(c['energy']) == energy
                                       for c in curves if c.get('fit') and c['fit']['has_peak'])]
    latex = ROOT.TLatex()
    latex.SetNDC()
    latex.SetTextSize(0.024)
    for i, note in enumerate(notes):
        latex.DrawLatex(0.15, 0.14 + 0.035 * i, 'Note: ' + note)
    title = ROOT.TLatex()
    title.SetNDC()
    title.SetTextSize(0.04)
    title.SetTextSize(0.034)
    title.DrawLatex(0.14, 0.94, ('MC' if kind == 'mc' else 'Data') + ': ' + feature.replace('silvia__', '').replace('_', ' '))
    keep.extend([latex, title])
    canvas.SaveAs(str(path))
    return canvas


def draw_data_vs_mc(path, curves, pdg, feature, keep):
    """Fitted peak vs beam energy for one particle: data and MC overlaid, (MC - data)/data below.

    Curves are those of one detector setup, so data and MC share the geometry. Returns
    None (no file) unless both data and MC have at least one fitted peak.
    """
    series = {}
    for curve in curves:
        if curve['pdg'] != pdg or not curve.get('fit') or not curve['fit']['has_peak']:
            continue
        series.setdefault((curve['kind'], curve['domain']), []).append(curve)
    kinds = {kind for kind, _ in series}
    if kinds != {'mc', 'data'}:
        return None
    particle = tb.PARTICLES.get(pdg, str(pdg))
    canvas = ROOT.TCanvas('cmp_%s_%d' % (feature, pdg), '', 900, 800)
    keep.append(canvas)
    top = ROOT.TPad('top_%s_%d' % (feature, pdg), '', 0, 0.32, 1, 1)
    bottom = ROOT.TPad('bot_%s_%d' % (feature, pdg), '', 0, 0, 1, 0.32)
    for pad in (top, bottom):
        pad.SetLeftMargin(0.13)
        pad.SetRightMargin(0.04)
        pad.Draw()
        keep.append(pad)
    top.SetTopMargin(0.09)
    top.SetBottomMargin(0.02)
    bottom.SetTopMargin(0.03)
    bottom.SetBottomMargin(0.32)

    top.cd()
    values = [c['fit']['mean'] for group in series.values() for c in group]
    span = max(values) - min(values)
    ylo = max(0.0, min(values) - 0.4 * max(span, 0.05))
    yhi = max(values) + (0.9 + 0.12 * len(series)) * max(span, 0.05)
    frame = top.DrawFrame(0, ylo, 330, yhi)
    frame.GetXaxis().SetLabelSize(0)
    frame.GetYaxis().SetTitle('Fitted Gaussian peak')
    frame.GetYaxis().SetTitleSize(0.05)
    frame.GetYaxis().SetLabelSize(0.045)
    frame.GetYaxis().SetTitleOffset(1.15)
    legend = ROOT.TLegend(0.15, 0.89 - 0.065 * len(series), 0.96, 0.89)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)
    legend.SetTextSize(0.04)
    peaks = {}
    for key in sorted(series, key=lambda k: (k[0] != 'data', k[1])):
        kind, domain = key
        group = sorted(series[key], key=lambda c: c['energy'])
        graph = ROOT.TGraphErrors(len(group))
        for i, curve in enumerate(group):
            graph.SetPoint(i, curve['energy'], curve['fit']['mean'])
            graph.SetPointError(i, 0.0, curve['fit']['mean_err'])
            peaks.setdefault(kind, {})[round(curve['energy'])] = (curve['fit']['mean'], curve['fit']['mean_err'])
        color = ROOT.kBlack if kind == 'data' else ROOT.kRed + 1
        graph.SetLineColor(color)
        graph.SetMarkerColor(color)
        graph.SetMarkerStyle(20 if kind == 'data' else 24)
        graph.SetMarkerSize(1.3)
        graph.SetLineWidth(2)
        graph.SetLineStyle(1 if kind == 'data' else 2)
        graph.Draw('LP SAME')
        legend.AddEntry(graph, '%s %s, %s' % (particle, tb.DOMAIN_LABELS.get(domain, domain),
                                              tb.geometry_label(group[0]['geometries'])), 'lp')
        keep.append(graph)
    legend.Draw()
    keep.append(legend)
    notes = [text for (domain, flagged_pdg, energy), text in FLAGGED.items()
             if flagged_pdg == pdg and round(energy) in peaks.get('data', {})]
    latex = ROOT.TLatex()
    latex.SetNDC()
    latex.SetTextSize(0.032)
    for i, note in enumerate(notes):
        latex.DrawLatex(0.15, 0.06 + 0.045 * i, 'Note: ' + note)
    title = ROOT.TLatex()
    title.SetNDC()
    title.SetTextSize(0.045)
    title.DrawLatex(0.13, 0.93, '%s data vs MC: %s' % (particle, feature.replace('silvia__', '').replace('_', ' ')))
    keep.extend([latex, title])

    bottom.cd()
    common = sorted(set(peaks['data']) & set(peaks['mc']))
    ratio = ROOT.TGraphErrors(len(common))
    ratios = []
    for i, energy in enumerate(common):
        (d, de), (m, me) = peaks['data'][energy], peaks['mc'][energy]
        r = (m - d) / d if d else float('nan')
        err = abs(m / d) * ((de / d) ** 2 + (me / m) ** 2) ** 0.5 if d and m else 0.0
        ratio.SetPoint(i, energy, r)
        ratio.SetPointError(i, 0.0, err)
        ratios.append(r)
    finite = [r for r in ratios if r == r]
    rlo = min([-0.2] + [r - 0.1 for r in finite])
    rhi = max([0.2] + [r + 0.1 for r in finite])
    rframe = bottom.DrawFrame(0, rlo, 330, rhi)
    rframe.GetXaxis().SetTitle('Beam energy (GeV)')
    rframe.GetYaxis().SetTitle('(MC - Data) / Data')
    for axis in (rframe.GetXaxis(), rframe.GetYaxis()):
        axis.SetTitleSize(0.11)
        axis.SetLabelSize(0.095)
    rframe.GetYaxis().SetTitleOffset(0.5)
    rframe.GetYaxis().SetNdivisions(505)
    line = ROOT.TLine(0, 0, 330, 0)
    line.SetLineStyle(2)
    line.SetLineColor(ROOT.kGray + 2)
    line.Draw()
    ratio.SetMarkerStyle(20)
    ratio.SetMarkerSize(1.2)
    ratio.SetLineWidth(2)
    ratio.Draw('P SAME')
    keep.extend([ratio, line])
    canvas.SaveAs(str(path))
    return canvas


def setup_of(curve):
    """'W', 'Fe', ... from the curve geometry ids (first match)."""
    for geometry in curve['geometries']:
        match = tb.GEOMETRY_RE.match(str(geometry))
        if match:
            return match['material']
    return 'unknown'


def load_all_setups(selection_dir):
    """Load curves of every setup (iron included), grouped by setup then energy."""
    saved = set(tb.EXCLUDED_MATERIALS)
    tb.EXCLUDED_MATERIALS.clear()
    try:
        by_energy = tb.load_curves(selection_dir)
    finally:
        tb.EXCLUDED_MATERIALS.update(saved)
    grouped = {}
    for energy, curves in by_energy.items():
        for curve in curves:
            grouped.setdefault(setup_of(curve), {}).setdefault(energy, []).append(curve)
    return grouped


def process_setup(by_energy, out_dir, suffix, feature, selection, window, min_x_fraction, writer, keep, compare=(11,)):
    cfg = next(iter(by_energy.values()))[0]['config']
    axis_title = cfg.get('axis_title') or feature
    if len(axis_title) > 60:
        axis_title = feature
    all_curves, nfit, pages = [], 0, []
    energies = sorted(by_energy)
    for energy in energies:
        curves = sorted(by_energy[energy], key=tb.sort_key)
        for curve in curves:
            plotted = tb.normalised(curve, energy, feature)
            name = 'g_%s_%s_%d_%d' % (feature, curve['domain'], curve['pdg'], energy)
            curve['fit'] = fit_peak(plotted, window, name.replace('-', 'm'), min_x_fraction)
            nfit += curve['fit'] is not None
            all_curves.append(curve)
            fit = curve['fit'] or {}
            writer.writerow(dict(feature=feature, selection=selection, energy_gev=energy, group=curve['group'],
                                 particle_pdg=curve['pdg'], kind=curve['kind'], domain=curve['domain'],
                                 geometry=tb.geometry_label(curve['geometries']), valid_entries=curve['valid'],
                                 **{k: fit.get(k, '') for k in ('mean', 'mean_err', 'sigma', 'sigma_err', 'chi2_ndf',
                                                               'fit_low', 'fit_high', 'status', 'edge_peak', 'has_peak')}))
        canvas = ROOT.TCanvas('fit_%s%s_%d' % (feature, suffix, energy), '', 900, 700)
        draw_fit_page(canvas, curves, energy, feature, axis_title, keep)
        pages.append(canvas)
    fits_pdf = str(out_dir / ('fits%s.pdf' % suffix))
    for i, canvas in enumerate(pages):
        suffix_print = '' if len(pages) == 1 else ('(' if i == 0 else (')' if i == len(pages) - 1 else ''))
        canvas.Print(fits_pdf + suffix_print, 'Title:%d GeV' % energies[i])
    for kind in ('mc', 'data'):
        draw_trend(out_dir / ('peak_vs_energy_%s%s.pdf' % (kind, suffix)), all_curves, kind, feature + suffix,
                   axis_title, keep)
    for pdg in compare:
        draw_data_vs_mc(out_dir / ('peak_vs_energy_data_vs_mc_%s%s.pdf' % (COMPARE_NAMES.get(pdg, pdg), suffix)),
                        all_curves, pdg, feature + suffix, keep)
    return nfit, all_curves


def process(selection_dir, out_dir, feature, selection, window, min_x_fraction, setups, writer, compare=(11,),
            combined_data=False):
    grouped = load_all_setups(selection_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep, counts, fitted = [], {}, {}
    for setup in setups:
        if setup not in grouped:
            continue
        counts[setup], fitted[setup] = process_setup(grouped[setup], out_dir, SETUP_SUFFIX.get(setup, '_' + setup),
                                                     feature, selection, window, min_x_fraction, writer, keep,
                                                     compare)
    if combined_data and len(fitted) > 1:
        # Opt-in overview: data of all setups on one plot. Each (particle, domain) stays its own
        # series with its geometry in the legend; setups are never merged into one curve.
        names = '_'.join(setup for setup in setups if setup in fitted)
        curves = [curve for setup in setups if setup in fitted for curve in fitted[setup]]
        draw_trend(out_dir / ('peak_vs_energy_data_%s.pdf' % names), curves, 'data',
                   feature + ' (' + ' + '.join(setup for setup in setups if setup in fitted) + ')', feature, keep)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path, help='Testbeam production run directory (contains histograms/)')
    parser.add_argument('--out', type=Path, help='Output directory (default <run>/peak-vs-energy)')
    parser.add_argument('--features', nargs='*', default=DEFAULT_FEATURES)
    parser.add_argument('--selection', default='selected')
    parser.add_argument('--window', type=float, default=1.5, help='Fit window half-width in sigmas (default 1.5)')
    parser.add_argument('--setups', nargs='+', default=['W', 'Fe'],
                        help='Detector setups to analyse, each separately (default: W Fe)')
    parser.add_argument('--min-x-fraction', type=float, default=None,
                        help='Ignore the lowest fraction of the x axis in peak search and fit '
                             '(default per feature: 0.04 for fractions, 0.02 = first bin for densities)')
    parser.add_argument('--compare-pdg', type=int, nargs='*', default=[11],
                        help='Particles (PDG) for the data-vs-MC peak comparison plot (default: 11 = electrons)')
    parser.add_argument('--combined-data', action='store_true',
                        help='Also write peak_vs_energy_data_<setups>.pdf with the data of all setups on one plot '
                             '(different geometries: each setup keeps its own series and legend entry)')
    args = parser.parse_args()
    set_flagged(args.run)
    out_root = args.out or args.run / 'peak-vs-energy'
    out_root.mkdir(parents=True, exist_ok=True)
    fields = ['feature', 'selection', 'energy_gev', 'group', 'particle_pdg', 'kind', 'domain', 'geometry',
              'valid_entries', 'mean', 'mean_err', 'sigma', 'sigma_err', 'chi2_ndf', 'fit_low', 'fit_high',
              'status', 'edge_peak', 'has_peak']
    with open(out_root / 'peaks.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for feature in args.features:
            selection_dir = args.run / 'histograms' / '1d' / feature / args.selection
            if not selection_dir.is_dir():
                print('missing', selection_dir)
                continue
            counts = process(selection_dir, out_root / args.selection / feature, feature, args.selection,
                             args.window, args.min_x_fraction if args.min_x_fraction is not None
                             else default_min_x_fraction(feature), args.setups, writer, args.compare_pdg,
                             args.combined_data)
            print('%-55s fits per setup: %s' % (feature, counts))
    print('Output:', out_root)


if __name__ == '__main__':
    main()
