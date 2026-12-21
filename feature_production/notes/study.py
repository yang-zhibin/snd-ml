"""Run from Silvia's checkout with RUN pointing to a neutrino yield directory."""
import os
import sys
from pathlib import Path

import numpy as np
from conditional_auc import compare

sys.path.insert(0, "feature_production/tools")
import bdt_cc_nue as reader

run = Path(os.environ["RUN"]).resolve()
D = "density_sndsw_scifi"
F = "silvia__scifi_horizontal_cluster1_density_fraction"
reader.FEATURES[D] = reader.KNOWN[D]  # optional in the original loader
cache = Path("study-cache") / run.relative_to("/") / "events.npz"
a = reader.load(run, cache)
g, d, x, w = (a[k] for k in ("group", D, F, "weight"))
ds = a["count_ds"]
sample = np.isin(g, [0, 2, 3]) & (ds >= 0) & (ds <= 6)
sample &= a["split"] < 0.5  # development half
valid = np.isfinite(d) & (d >= 0) & (x >= 0) & (x <= 1)
for label in (0, 2, 3):
    r = sample & (g == label)
    print(label, "selected", r.sum(), "invalid", (r & ~valid).sum())
m = sample & valid
table, wm, within, pooled, control = compare(g[m] == 0, d[m], x[m], w[m])
print("lower edge, S, B, T, AUC", table)
print("within, pooled, density", within, pooled, control)
