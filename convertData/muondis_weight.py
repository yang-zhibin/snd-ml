"""Per-event luminosity weights for muonDIS MC.

Production chain (sndsw shipLHC/muonDis.py makeMuDISEvents + shipgen/MuDISGenerator.cxx):
FLUKA muons (statistical weight w, N_pp_sim simulated pp collisions) are each re-used
n_mult times in Pythia6 DIS on one nucleon type; MuDISGenerator places the vertex along
the muon with probability proportional to the local density. In the digitised file:

  MCTrack[0], MCTrack[1]  incoming muon (forward / backward copy), weight = FLUKA w
  MCTrack[2], ...         DIS products, weight = mean density x length along the muon [g/cm^2]

Expected number of such events per fb^-1 represented by one simulated event:

  W = w * (COLLISIONS_PER_FB / n_pp_sim) / n_mult
        * sigma_DIS(E_mu, charge, nucleon) * rhoL / NUCLEON_MASS_G
        * nucleon_fraction / file_fraction

nucleon_fraction: share of this nucleon type in the target material (both nucleon samples
simulate every muon). file_fraction: share of the FLUKA muons covered by the files of this
nucleon type that are processed (1 for the full production).
"""
import math

COLLISIONS_PER_FB = 8.0e13  # sigma_inel 80 mb x 1 fb^-1 (8e8 /s at 1e34 cm^-2 s^-1, 1e5 s per fb^-1)
NUCLEON_MASS_G = 1.67e-24
MB_TO_CM2 = 1.0e-27
NUCLEONS = {'p': 'p+', 'n': 'n'}
INVALID = -999.0

BRANCHES = [
    ("muondis_mu_weight", 'd'),
    ("muondis_mu_energy", 'd'),
    ("muondis_mu_pdg", 'i'),
    ("muondis_rho_l", 'd'),
    ("muondis_sigma_mb", 'd'),
    ("muondis_weight_fb", 'd'),
]


def add_arguments(parser):
    group = parser.add_argument_group('muonDIS luminosity weights (enabled by --muondis-nucleon)')
    group.add_argument('--muondis-nucleon', choices=sorted(NUCLEONS), help='target nucleon of this file')
    group.add_argument('--muondis-xsec-file', help='ROOT file with graphs g_<+-13>_<p+|n> [mb] vs E [GeV]')
    group.add_argument('--muondis-npp-sim', type=float, help='pp collisions of the FLUKA muon sample')
    group.add_argument('--muondis-nmult', type=int, help='DIS events generated per FLUKA muon')
    group.add_argument('--muondis-nucleon-fraction', type=float, help='share of this nucleon in the material')
    group.add_argument('--muondis-file-fraction', type=float, help='share of FLUKA muons covered by the processed files')


class MuonDISWeight:
    def __init__(self, xsec_file, nucleon, npp_sim, nmult, nucleon_fraction, file_fraction):
        import ROOT
        values = dict(npp_sim=npp_sim, nmult=nmult, nucleon_fraction=nucleon_fraction, file_fraction=file_fraction)
        for name, value in values.items():
            if value is None or not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f'muonDIS weight parameter {name} must be positive, got {value}')
        if float(nucleon_fraction) > 1 or float(file_fraction) > 1:
            raise ValueError('muonDIS nucleon/file fractions must be <= 1')
        self.graphs = {}
        # Restore ROOT's current directory afterwards: the converter writes its
        # metadata objects into gDirectory (the output file).
        with ROOT.TDirectory.TContext():
            f = ROOT.TFile.Open(str(xsec_file))
            if not f or f.IsZombie():
                raise RuntimeError(f'Cannot open muonDIS cross-section file {xsec_file}')
            for pdg in (13, -13):
                name = f'g_{pdg}_{NUCLEONS[nucleon]}'
                graph = f.Get(name)
                if not graph:
                    raise RuntimeError(f'Missing cross-section graph {name} in {xsec_file}')
                self.graphs[pdg] = graph.Clone(name + '_copy')
            f.Close()
        self.scale = (COLLISIONS_PER_FB / float(npp_sim) / int(nmult)
                      * float(nucleon_fraction) / float(file_fraction) * MB_TO_CM2 / NUCLEON_MASS_G)

    def sigma_mb(self, pdg, energy):
        graph = self.graphs.get(int(pdg))
        if graph is None or not math.isfinite(energy) or energy <= 0:
            return INVALID
        return max(float(graph.Eval(energy)), 0.0)

    def values(self, mc_tracks):
        """Return the BRANCHES values for one event (INVALID and weight 0 if truth is incomplete)."""
        out = dict(muondis_mu_weight=INVALID, muondis_mu_energy=INVALID, muondis_mu_pdg=0,
                   muondis_rho_l=INVALID, muondis_sigma_mb=INVALID, muondis_weight_fb=0.0)
        if mc_tracks is None or mc_tracks.GetEntriesFast() < 3:
            return out
        muon, product = mc_tracks.At(0), mc_tracks.At(2)
        if muon is None or product is None or abs(int(muon.GetPdgCode())) != 13:
            return out
        w, energy, pdg = float(muon.GetWeight()), float(muon.GetEnergy()), int(muon.GetPdgCode())
        rho_l = float(product.GetWeight())
        sigma = self.sigma_mb(pdg, energy)
        out.update(muondis_mu_weight=w, muondis_mu_energy=energy, muondis_mu_pdg=pdg,
                   muondis_rho_l=rho_l, muondis_sigma_mb=sigma)
        if sigma >= 0 and w > 0 and rho_l > 0:
            out['muondis_weight_fb'] = w * sigma * rho_l * self.scale
        return out


def from_args(args):
    if not getattr(args, 'muondis_nucleon', None):
        return None
    if not args.muondis_xsec_file:
        raise ValueError('--muondis-nucleon requires --muondis-xsec-file')
    return MuonDISWeight(args.muondis_xsec_file, args.muondis_nucleon, args.muondis_npp_sim,
                         args.muondis_nmult, args.muondis_nucleon_fraction, args.muondis_file_fraction)
