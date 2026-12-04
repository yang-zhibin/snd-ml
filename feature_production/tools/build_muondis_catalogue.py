#!/usr/bin/env python3
"""Build a feature-production catalogue CSV for a muonDIS MC production on EOS.

Only the given production directory and its direct muonDIS_* subdirectories are
listed; nothing is searched recursively. Each source is one digitised file with
its own geometry file. The event count is read from the cbmsim tree.

Run in the SNDSW converter environment (needs PyROOT), e.g.
  bash feature_dev/run_export.sh feature_production/tools/build_muondis_catalogue.py \
      --production /eos/experiment/sndlhc/users/cvilela/muonDIS_prod_20240826 \
      --output ~/shower-configs/catalogues/mc_muondis_cvilela.csv
"""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

# Same columns, in the same order, as the unified_shower_features_v1 manifests.
COLUMNS = ['manifest_version', 'family', 'source_uid', 'source_metadata_file', 'source_metadata_row',
           'data_type', 'subfolder', 'partition', 'digi_path', 'geo_path', 'cutflow_path', 'input_tree',
           'sample_type', 'selection_mode', 'canonical_label', 'canonical_labels', 'source_pdg_code',
           'source_energy_gev', 'source_domain_id', 'source_domain', 'source_geometry_id',
           'source_geometry_checksum', 'lumi_per_file', 'exposure_kind', 'feature_scifi_cluster_v1_path',
           'validation_record', 'validation_marker', 'input_event_count', 'selected_event_count', 'is_canary']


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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--production', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--subfolder', default='cvilela', help='label stored in the subfolder column')
    p.add_argument('--pattern', default=r'^muonDIS_\d+$', help='regex for job directories')
    p.add_argument('--digi-name', default='sndLHC.muonDIS-TGeant4_digCPP.root')
    p.add_argument('--geo-name', default='geofile_full.muonDIS-TGeant4.root')
    p.add_argument('--domain-id', default='7', help='source_domain_id (7 = mc_muondis, needs converter support)')
    p.add_argument('--limit', type=int, default=0, help='only the first N directories (testing)')
    a = p.parse_args()

    production = a.production.resolve()
    names = sorted((n for n in os.listdir(production) if re.match(a.pattern, n)),
                   key=lambda n: int(re.sub(r'\D', '', n) or 0))
    if a.limit:
        names = names[:a.limit]
    rows, problems = [], []
    for i, name in enumerate(names):
        d = production / name
        digi, geo = d / a.digi_name, d / a.geo_name
        if not digi.is_file() or not geo.is_file():
            problems.append(dict(directory=str(d), reason='missing digi or geometry file'))
            continue
        try:
            n = entries(digi, 'cbmsim')
        except Exception as e:  # unreadable file: record, do not catalogue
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
                         input_event_count=str(n), selected_event_count='', is_canary='false'))
        print(f'{i + 1}/{len(names)} {name} {n}', flush=True)

    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix('.tmp')
    with tmp.open('w', newline='') as s:
        w = csv.DictWriter(s, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(a.output)
    report = dict(production=str(production), directories=len(names), sources=len(rows),
                  total_events=sum(int(r['input_event_count']) for r in rows), problems=problems)
    a.output.with_suffix('.report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'problems'}), 'problems:', len(problems))


if __name__ == '__main__':
    main()
