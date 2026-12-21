"""Small example for the SND density note. Run directly for the six-event check."""
import numpy as np
from sklearn.metrics import roc_auc_score as auc


def compare(y, density, score, weight, step=1000):
    """Use aligned 1D arrays after cuts. Higher scores favour signal."""
    y, d, x, w = (np.asarray(a, float) for a in (y, density, score, weight))
    if any(a.ndim != 1 or a.shape != y.shape or not np.isfinite(a).all()
           for a in (y, d, x, w)):
        raise ValueError("Check array lengths and missing values")
    if not np.isin(y, [0, 1]).all() or (d < 0).any() or (w < 0).any():
        raise ValueError("Need binary labels, valid density and nonnegative weights")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Need positive bin width")

    low = np.floor(d / step) * step
    matched = np.zeros_like(w)
    rows = []
    for edge in np.unique(low):
        sel = (low == edge) & (w > 0)
        s, b = sel & (y == 1), sel & (y == 0)
        S, B = w[s].sum(), w[b].sum()
        T = min(S, B)
        if T == 0:
            continue
        matched[s], matched[b] = w[s] * (T / S), w[b] * (T / B)
        a = auc(y[sel], x[sel], sample_weight=w[sel])
        rows.append((edge, S, B, T, a))

    if not rows:
        raise ValueError("No shared density bins")
    table = np.asarray(rows)  # lower edge, S, B, target, within-bin AUC
    conditional = np.average(table[:, 4], weights=table[:, 3])
    pooled = auc(y, x, sample_weight=matched)
    control = auc(y, d, sample_weight=matched)
    return table, matched, conditional, pooled, control


if __name__ == "__main__":
    out = compare([1, 0, 0, 1, 1, 0], [10000]*3 + [20000]*3,
                  [.20, .10, .10, .40, .40, .30], np.ones(6))
    print(out[0])
    print("Within, pooled, density", out[2:])  # 1.00, 0.75, 0.50
