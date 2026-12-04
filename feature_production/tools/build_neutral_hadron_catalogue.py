#!/usr/bin/env python3
"""Build a feature-production catalogue CSV for the neutral-hadron particle-gun MC on EOS.

Layout: <root>/<physics list>/{neutrons,kaons}/<prefix>_<Emin>_<Emax>/Ntuples/<N>/ with
sndLHC.PG_<pdg>-TGeant4_digCPP.root and geofile_full.PG_<pdg>-TGeant4.root (1000 events per job).
Only the named energy-bin directories are listed (no recursive search). Per bin, job
directories are taken in numeric order until --events-per-bin events are reached or
--max-files-per-bin files are used (events per job differ between bins: 2000, 1000, 100 or 10).
Equal events per bin give a spectrum that is flat per energy bin, not a physical spectrum. Source groups are the particle
(family nh_neutron or nh_k0l); the energy bin is kept in the subfolder column.

Particle-gun samples have no physical flux: production must use shape normalization.
Truth PDG and energy come from MCTrack[0] in the converter (source domain 8).

  python3 feature_production/tools/build_neutral_hadron_catalogue.py \
      --physics-list /eos/experiment/sndlhc/MonteCarlo/NeutralHadrons/FTFP_BERT \
      --events-per-bin 10000 --output ~/shower-configs/catalogues/mc_neutral_hadron_ftfp_e10k.csv
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import re
from pathlib import Path

COLUMNS = ['manifest_version', 'family', 'source_uid', 'source_metadata_file', 'source_metadata_row',
           'data_type', 'subfolder', 'partition', 'digi_path', 'geo_path', 'cutflow_path', 'input_tree',
           'sample_type', 'selection_mode', 'canonical_label', 'canonical_labels', 'source_pdg_code',
           'source_energy_gev', 'source_domain_id', 'source_domain', 'source_geometry_id',
           'source_geometry_checksum', 'lumi_per_file', 'exposure_kind', 'feature_scifi_cluster_v1_path',
           'validation_record', 'validation_marker', 'input_event_count', 'selected_event_count', 'is_canary',
           'nh_pdg', 'nh_energy_bin']
# particle directory -> (bin prefix, PDG, family)
PARTICLES = {'neutrons': ('neu', 2112, 'nh_neutron'), 'kaons': ('K', 130, 'nh_k0l')}
DEFAULT_BINS = ['5_10', '10_20', '20_30', '30_40', '40_50', '50_60', '60_70', '70_80', '80_90',
                '90_100', '100_150', '150_200']


def entries(path, tree='cbmsim'):
    try:
        import uproot
        with uproot.open(path) as f:
            return int(f[tree].num_entries)
    except ImportError:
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
    p.add_argument('--physics-list', type=Path, required=True, help='e.g. .../NeutralHadrons/FTFP_BERT')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--particles', nargs='+', default=list(PARTICLES), choices=list(PARTICLES))
    p.add_argument('--bins', nargs='+', default=DEFAULT_BINS, help='energy bins, e.g. 20_30')
    p.add_argument('--events-per-bin', type=int, default=10000)
    p.add_argument('--max-files-per-bin', type=int, default=100)
    p.add_argument('--domain-id', default='8', help='source_domain_id (8 = mc_neutral_hadron)')
    a = p.parse_args()

    root = a.physics_list.resolve()
    rows, problems = [], []
    for particle in a.particles:
        prefix, pdg, family = PARTICLES[particle]
        for ebin in a.bins:
            ntuples = root / particle / f'{prefix}_{ebin}' / 'Ntuples'
            try:
                names = sorted((n for n in os.listdir(ntuples) if re.fullmatch(r'\d+', n)), key=int)
            except OSError as e:
                problems.append(dict(directory=str(ntuples), reason=str(e)))
                continue
            taken = events = 0
            for name in names:
                if events >= a.events_per_bin or taken >= a.max_files_per_bin:
                    break
                d = ntuples / name
                digi = d / f'sndLHC.PG_{pdg}-TGeant4_digCPP.root'
                geo = d / f'geofile_full.PG_{pdg}-TGeant4.root'
                try:
                    if not digi.is_file() or not geo.is_file():
                        raise RuntimeError('missing digi or geometry file')
                    n = entries(digi)
                    if n <= 0:
                        raise RuntimeError('empty cbmsim')
                except Exception as e:  # unreadable job: record, take the next one
                    problems.append(dict(directory=str(d), reason=str(e)))
                    continue
                taken += 1
                events += n
                uid = 'nh_src_' + hashlib.sha256(str(digi).encode()).hexdigest()[:20]
                rows.append(dict(manifest_version='svicenti_neutral_hadron_v1', family=family, source_uid=uid,
                                 source_metadata_file='', source_metadata_row=str(len(rows)),
                                 data_type='MC_neutral_hadron', subfolder=f'{prefix}_{ebin}', partition=name,
                                 digi_path=str(digi), geo_path=str(geo), cutflow_path='', input_tree='cbmsim',
                                 sample_type='MC_neutral_hadron', selection_mode='direct_input',
                                 canonical_label='MC_neutral_hadron', canonical_labels='MC_neutral_hadron',
                                 source_pdg_code='', source_energy_gev='', source_domain_id=a.domain_id,
                                 source_domain='mc_neutral_hadron', source_geometry_id='',
                                 source_geometry_checksum='', lumi_per_file='', exposure_kind='event_count_only',
                                 feature_scifi_cluster_v1_path='', validation_record='', validation_marker='',
                                 input_event_count=str(n), selected_event_count='', is_canary='false',
                                 nh_pdg=str(pdg), nh_energy_bin=ebin))
                print(f'{len(rows)} {family} {ebin} {name} {n}', flush=True)
            if events < a.events_per_bin:
                problems.append(dict(directory=str(ntuples), reason=f'only {events} events in {taken} files'))

    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix('.tmp')
    with tmp.open('w', newline='') as s:
        w = csv.DictWriter(s, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(a.output)
    per = collections.Counter((r['family'], r['nh_energy_bin']) for r in rows)
    events = collections.Counter()
    for r in rows:
        events[r['family']] += int(r['input_event_count'])
    report = dict(physics_list=str(root), events_per_bin=a.events_per_bin, max_files_per_bin=a.max_files_per_bin, sources=len(rows),
                  total_events=sum(events.values()), events_per_family=dict(events),
                  sources_per_family_bin={f'{f}:{b}': c for (f, b), c in sorted(per.items())}, problems=problems)
    a.output.with_suffix('.report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'sources_per_family_bin'}))


if __name__ == '__main__':
    main()
