#!/usr/bin/env python3
"""Build a feature-production catalogue CSV for a muonDIS MC production on EOS.

Only the given production directory and its direct muonDIS_* subdirectories are
listed; nothing is searched recursively. Each source is one digitised file with
its own geometry file. The event count is read from the cbmsim tree, or reused
from --from-catalogue (an earlier output of this tool) to avoid re-reading files.

Per-event luminosity weights (convertData/muondis_weight.py) need, per row, the
target nucleon and the FLUKA muon range of the job; both follow from the directory
number and are cross-checked with the job's _condor_stdout when present. With
--every K only every K-th directory of each number prefix (first two digits) is
kept; muondis_file_fraction is then the share of the FLUKA muons covered by the
kept files of each nucleon type.

ROOT is needed only without --from-catalogue (SNDSW environment), e.g.
  bash feature_dev/run_export.sh feature_production/tools/build_muondis_catalogue.py \
      --production /eos/experiment/sndlhc/users/cvilela/muonDIS_prod_20240826 \
      --output ~/shower-configs/catalogues/mc_muondis_cvilela.csv
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import re
from pathlib import Path

# Same columns, in the same order, as the unified_shower_features_v1 manifests, then the weight columns.
COLUMNS = ['manifest_version', 'family', 'source_uid', 'source_metadata_file', 'source_metadata_row',
           'data_type', 'subfolder', 'partition', 'digi_path', 'geo_path', 'cutflow_path', 'input_tree',
           'sample_type', 'selection_mode', 'canonical_label', 'canonical_labels', 'source_pdg_code',
           'source_energy_gev', 'source_domain_id', 'source_domain', 'source_geometry_id',
           'source_geometry_checksum', 'lumi_per_file', 'exposure_kind', 'feature_scifi_cluster_v1_path',
           'validation_record', 'validation_marker', 'input_event_count', 'selected_event_count', 'is_canary']
WEIGHT_COLUMNS = ['muondis_nucleon', 'muondis_xsec_file', 'muondis_npp_sim', 'muondis_nmult',
                  'muondis_nucleon_fraction', 'muondis_file_fraction', 'muondis_first_muon', 'muondis_n_muons']
NUCLEON = {'p+': 'p', 'n0': 'n'}


def entries(path, tree):
    import ROOT
    f = ROOT.TFile.Open(str(path))
    if not f or f.IsZombie():
        raise RuntimeError('cannot open')
    t = f.Get(tree)
    if not t:
        raise RuntimeError('no tree ' + tree)
    n = int(t.GetEntries())
    f.Close()
    return n


def job_info(directory, fluka_muons, per_job=5000):
    """Nucleon and FLUKA muon range of one production job.

    From the directory number (2NNN: proton, 5NNN: neutron; job k uses muons
    [per_job*(k-1), per_job*k)); the job's _condor_stdout, when present and
    readable, must agree ("nucleon is p+|n0", "start production <first> <last>").
    """
    run = int(directory.name.split('_')[-1])
    base = {2: 2001, 5: 5001}.get(run // 1000)
    if base is None:
        raise RuntimeError(f'unknown nucleon for run {run}')
    nucleon = 'p' if base == 2001 else 'n'
    first = per_job * (run - base)
    n_muons = min(per_job, fluka_muons - first)
    if n_muons <= 0:
        raise RuntimeError(f'run {run} starts after the end of the FLUKA file')
    log = directory / '_condor_stdout'
    if log.is_file():
        text = log.read_text(errors='replace')[:20000]
        found_nucleon = re.search(r'nucleon is (\S+?),', text)
        production = re.search(r'start production\s+(\d+)\s+(\d+)', text)
        if found_nucleon and NUCLEON.get(found_nucleon.group(1)) != nucleon:
            raise RuntimeError('nucleon in _condor_stdout disagrees with the directory number')
        if production and (int(production.group(1)), int(production.group(2)) - int(production.group(1))) != (first, n_muons):
            raise RuntimeError('muon range in _condor_stdout disagrees with the directory number')
    return nucleon, first, n_muons


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--production', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--from-catalogue', type=Path, help='reuse input_event_count from this CSV')
    p.add_argument('--every', type=int, default=1, help='keep every K-th directory per number prefix')
    p.add_argument('--subfolder', default='cvilela', help='label stored in the subfolder column')
    p.add_argument('--pattern', default=r'^muonDIS_\d+$', help='regex for job directories')
    p.add_argument('--digi-name', default='sndLHC.muonDIS-TGeant4_digCPP.root')
    p.add_argument('--geo-name', default='geofile_full.muonDIS-TGeant4.root')
    p.add_argument('--domain-id', default='7', help='source_domain_id (7 = mc_muondis)')
    p.add_argument('--xsec-file', default='/eos/experiment/sndlhc/MonteCarlo/Pythia6/MuonDIS/muDIScrossSec_new.root')
    p.add_argument('--fluka-muons', type=int, required=True, help='entries of the FLUKA muon ntuple')
    p.add_argument('--npp-sim', default='2e8', help='pp collisions of the FLUKA muon sample')
    p.add_argument('--nmult', type=int, default=100, help='DIS events generated per FLUKA muon')
    p.add_argument('--nucleon-fraction', default='0.5', help='share of each nucleon type in the material')
    p.add_argument('--limit', type=int, default=0, help='only the first N directories (testing)')
    a = p.parse_args()

    production = a.production.resolve()
    names = sorted((n for n in os.listdir(production) if re.match(a.pattern, n)),
                   key=lambda n: int(re.sub(r'\D', '', n) or 0))
    if a.limit:
        names = names[:a.limit]
    known = {}
    if a.from_catalogue:
        with a.from_catalogue.open(newline='') as s:
            known = {r['digi_path']: int(r['input_event_count']) for r in csv.DictReader(s)}
    rows, problems = [], []
    for i, name in enumerate(names):
        d = production / name
        digi, geo = d / a.digi_name, d / a.geo_name
        try:
            if a.from_catalogue:
                if str(digi) not in known:
                    raise RuntimeError('not in --from-catalogue')
                n = known[str(digi)]
            else:
                if not digi.is_file() or not geo.is_file():
                    raise RuntimeError('missing digi or geometry file')
                n = entries(digi, 'cbmsim')
            nucleon, first, n_muons = job_info(d, a.fluka_muons)
            if n % a.nmult:
                raise RuntimeError(f'{n} events is not a multiple of nmult={a.nmult}')
        except Exception as e:  # unreadable or inconsistent job: record, do not catalogue
            problems.append(dict(directory=str(d), reason=str(e)))
            continue
        uid = 'muondis_src_' + hashlib.sha256(str(digi).encode()).hexdigest()[:20]
        rows.append(dict(manifest_version='svicenti_muondis_v1', family='mc_muondis', source_uid=uid,
                         source_metadata_file='', source_metadata_row=str(i), data_type='MC_muonDIS',
                         subfolder=a.subfolder, partition=name, digi_path=str(digi), geo_path=str(geo),
                         cutflow_path='', input_tree='cbmsim', sample_type='MC_muonDIS',
                         selection_mode='direct_input', canonical_label='MC_muonDIS',
                         canonical_labels='MC_muonDIS', source_pdg_code='', source_energy_gev='',
                         source_domain_id=a.domain_id, source_domain='mc_muondis', source_geometry_id='',
                         source_geometry_checksum='', lumi_per_file='', exposure_kind='event_count_only',
                         feature_scifi_cluster_v1_path='', validation_record='', validation_marker='',
                         input_event_count=str(n), selected_event_count='', is_canary='false',
                         muondis_nucleon=nucleon, muondis_xsec_file=a.xsec_file, muondis_npp_sim=a.npp_sim,
                         muondis_nmult=str(a.nmult), muondis_nucleon_fraction=a.nucleon_fraction,
                         muondis_file_fraction='', muondis_first_muon=str(first), muondis_n_muons=str(n_muons)))
        print(f'{i + 1}/{len(names)} {name} {nucleon} {n}', flush=True)

    if a.every > 1:
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r['partition'].split('_')[-1][:2]].append(r)
        rows = [r for key in sorted(groups) for k, r in enumerate(groups[key]) if k % a.every == 0]
    covered = collections.Counter()
    for r in rows:
        covered[r['muondis_nucleon']] += int(r['muondis_n_muons'])
    fractions = {nucleon: muons / a.fluka_muons for nucleon, muons in covered.items()}
    if any(not 0 < f <= 1 for f in fractions.values()):
        raise SystemExit(f'Invalid FLUKA coverage {fractions}; check --fluka-muons')
    for r in rows:
        r['muondis_file_fraction'] = repr(fractions[r['muondis_nucleon']])

    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix('.tmp')
    with tmp.open('w', newline='') as s:
        w = csv.DictWriter(s, COLUMNS + WEIGHT_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(a.output)
    report = dict(production=str(production), directories=len(names), every=a.every, sources=len(rows),
                  total_events=sum(int(r['input_event_count']) for r in rows),
                  sources_per_nucleon=dict(collections.Counter(r['muondis_nucleon'] for r in rows)),
                  file_fraction=fractions, fluka_muons=a.fluka_muons, npp_sim=a.npp_sim, nmult=a.nmult,
                  nucleon_fraction=a.nucleon_fraction, xsec_file=a.xsec_file, problems=problems)
    a.output.with_suffix('.report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'problems'}), 'problems:', len(problems))


if __name__ == '__main__':
    main()
