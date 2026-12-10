"""Fixed SciFi timing policy, shared by launchers and both converters.

Offsets are signed clock cycles relative to each plane's peak. The historical
SNDSW and calibrated-muon clock periods are deliberately preserved.
"""
import hashlib
import json
import math
from pathlib import Path

from sample_selection import sample_kind
from hit_time_selection import is_muon_time_calibrated_sample

DEFAULT_WINDOW = [-0.5, 1.2]
METADATA_KEY = 'scifi_timing_json'


def add_arguments(parser):
    for kind in ('data', 'mc'):
        parser.add_argument('--scifi-' + kind + '-window-cycles', type=float, nargs=2,
                            metavar=('LOWER', 'UPPER'), default=list(DEFAULT_WINDOW),
                            help='Signed offsets from each plane time peak (default: -0.5 1.2)')
    parser.add_argument('--scifi-min-signal-pe', type=float, default=None, metavar='PE',
                        help='Drop selected SciFi hits with GetSignal(0) below this value (p.e.); '
                             'applied to data and MC. Default: no signal cut')


def window(values):
    if len(values) != 2:
        raise ValueError('SciFi timing window requires two offsets')
    result = list(map(float, values))
    if not all(map(math.isfinite, result)) or result[0] >= result[1]:
        raise ValueError('SciFi timing offsets must be finite and lower < upper')
    return result


def min_signal(value):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('SciFi minimum signal must be finite and non-negative')
    return value


def settings(args):
    result = {kind: window(getattr(args, 'scifi_' + kind + '_window_cycles', DEFAULT_WINDOW))
              for kind in ('data', 'mc')}
    threshold = min_signal(getattr(args, 'scifi_min_signal_pe', None))
    if threshold is not None:
        result['min_signal_pe'] = threshold
    return result


def load_data_window_table(path):
    """Read per-source data windows: entries match family, energy and optional pdg."""
    import yaml
    path = Path(path).expanduser().resolve()
    table = yaml.safe_load(path.read_text())
    if not isinstance(table, dict) or table.get('version') != 1:
        raise ValueError('SciFi data window table version must be 1')
    entries, seen = [], set()
    for entry in table.get('data_windows') or []:
        key = (str(entry['family']), float(entry['energy_gev']),
               None if entry.get('pdg') is None else int(entry['pdg']))
        if key in seen:
            raise ValueError('Duplicate SciFi data window entry: ' + repr(key))
        seen.add(key)
        entries.append(dict(entry, window_cycles=window(entry['window_cycles'])))
    if not entries:
        raise ValueError('Empty SciFi data window table')
    return dict(table, data_windows=entries, path=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def table_window(table, row):
    """Return the table window for a data catalogue row, or None."""
    if not table or sample_kind(row['sample_type']) == 'mc':
        return None
    family = str(row.get('family', ''))
    energy = float(row['source_energy_gev'])
    pdg = int(float(row['source_pdg_code']))
    matches = [e for e in table['data_windows'] if str(e['family']) == family and
               math.isclose(float(e['energy_gev']), energy) and e.get('pdg') in (None, pdg)]
    if len(matches) > 1:
        raise ValueError('Ambiguous SciFi data window for ' + family + ' ' + str(energy))
    return list(matches[0]['window_cycles']) if matches else None


def source_settings(requested, row, table=None):
    """Per-source requested policy: the table overrides the data window only."""
    result = dict(requested)
    override = table_window(table, row)
    if override is not None:
        result['data'] = override
    return result


def effective_policy(sample_type, requested):
    kind = 'mc' if sample_kind(sample_type) == 'mc' else 'data'
    lower, upper = window(requested[kind])
    calibrated = is_muon_time_calibrated_sample(sample_type)
    policy = dict(version=1, mode='fixed', sample_policy=kind,
                  lower_cycles=lower, upper_cycles=upper,
                  clock_period_ns=6.25 if calibrated else 1e9 / 160.316e6,
                  selector='calibrated_plane_peak' if calibrated else 'sndsw_selectHits',
                  first_arrival_time0=calibrated)
    threshold = min_signal(requested.get('min_signal_pe'))
    if threshold is not None:
        policy['min_signal_pe'] = threshold
    return policy


def cli_arguments(requested):
    result = []
    for kind in ('data', 'mc'):
        result += ['--scifi-' + kind + '-window-cycles', *map(str, window(requested[kind]))]
    threshold = min_signal(requested.get('min_signal_pe'))
    if threshold is not None:
        result += ['--scifi-min-signal-pe', str(threshold)]
    return result


def filter_signal(args, hits):
    """Apply the optional SciFi p.e. threshold to selected raw sndScifiHit objects."""
    threshold = settings(args).get('min_signal_pe')
    if threshold is None:
        return hits
    return [hit for hit in hits if hit.GetSignal(0) >= threshold]


def configure(args, late_mc_filter):
    """Configure only this converter process; never modify installed files."""
    from analysis.analyses.snd_analysis_2024_0mu import sciFiTools
    requested = settings(args)
    policy = effective_policy(args.type, requested)
    sciFiTools.min_clock_cycle = policy['lower_cycles']
    sciFiTools.max_clock_cycle = policy['upper_cycles']
    path = Path(sciFiTools.__file__).resolve()
    policy.update(additional_max_time_ns=25.0 if late_mc_filter(args) else None,
                  selector_source=str(path), selector_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if policy['first_arrival_time0']:
        import hit_time_selection
        path = Path(hit_time_selection.__file__).resolve()
        policy.update(selector_source=str(path), selector_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    args._scifi_timing = dict(requested=requested, effective=policy)
    return policy


def calibrated_kwargs(args):
    policy = effective_policy(args.type, settings(args))
    return dict(lower_clock_cycles=-policy['lower_cycles'], upper_clock_cycles=policy['upper_cycles'])


def write_record(root, args):
    root.TObjString(json.dumps(args._scifi_timing, sort_keys=True, allow_nan=False)).Write(METADATA_KEY)


def validate_record(root_file, sample_type, requested=None, required=False):
    obj = root_file.Get(METADATA_KEY)
    if not obj:
        if required:
            raise ValueError('Missing SciFi timing metadata')
        return None
    record = json.loads(str(obj.GetString().Data()))
    actual = record['effective']
    expected = effective_policy(sample_type, requested or record['requested'])
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError('SciFi timing metadata mismatch: ' + key)
    if actual.get('additional_max_time_ns') not in (None, 25.0):
        raise ValueError('Invalid extra MC time cut')
    if not actual.get('selector_source') or len(actual.get('selector_sha256', '')) != 64:
        raise ValueError('Missing SciFi selector provenance')
    return record
