# Do SciFi clustering features improve νₑ CC identification?

**SND@LHC · Study plan for 11 January 2027**

If we keep 70% of the electron-neutrino charged-current (νₑ CC) events, **how many more neutral-current (NC) events can we reject by adding clustering information to SND density?** The 70% target is a proposal. Agree on it before inspecting test results.

Work in parallel on **testbeam data and simulation (MC)** for section 1 and **v13 neutrino MC** for sections 2–5. Add the boosted decision tree (BDT) study if time permits.

| Physics question | What to show | What to report |
|---|---|---|
| 1. Does MC describe the data? | Testbeam distributions and energy dependence | Data/MC differences and uncertainties |
| 2. Which feature works best on its own? | Individual distributions and ROC curves | AUC and NC acceptance at 70% signal efficiency |
| 3. What does clustering add at similar density? | 2D maps and six density intervals | AUC within each interval |
| 4. Does combining cuts help? | Selection boundaries and performance curves | **Relative change in NC acceptance with uncertainty** |
| 5. How many events remain? | Cutflow, stacked yields and purity | Expected signal and background at 20 fb⁻¹ |
| 6. Does a BDT also benefit? | Three models on identical events | Gain over the baseline model |

Use **SND density (D)** as the reference. Start with the **horizontal cluster 1 density fraction (F)**, then compare the vertical fraction, cluster width and cluster QDC per hit. The examples in sections 2–4 use invented numbers. Section 5 identifies the existing production yields.

<details>
<summary>Which feature branches should we read?</summary>

| Quantity | Branch in the feature tree |
|---|---|
| SND density, D | `density_sndsw_scifi` |
| Leading horizontal cluster density fraction, F | `silvia__scifi_horizontal_cluster1_density_fraction` |
| Leading vertical cluster density fraction | `silvia__scifi_vertical_cluster1_density_fraction` |
| Leading cluster width in v13 | `silvia__scifi_horizontal_cluster1_width` and `silvia__scifi_vertical_cluster1_width` |
| Cluster charge per hit | `scifi_cluster_qdc_per_hit` |

In SND@LHC, five tungsten–emulsion walls, each about 17 radiation lengths thick, are interleaved with SciFi stations. Each station measures two projections of the shower. Which wall the interaction occurs in affects how much of the shower we sample. [SND@LHC detector paper, §3](https://cds.cern.ch/record/2838901/files/document.pdf)

The [SND density calculation](../../feature_dev/SCIFI_DENSITY.md) chooses the station with the largest sum of the two view densities and returns the smaller density there. F divides the density of the leading horizontal cluster by the sum of cluster densities across **both views and all stations**.

The [clustering algorithm](https://github.com/yang-zhibin/snd-ml/blob/508da77/feature_dev/algorithms/gap_clusters.py) ranks clusters by summed charge (QDC) within each view. The [cluster density calculation](https://github.com/yang-zhibin/snd-ml/blob/508da77/feature_plugins/silvia/features.py) counts hit pairs within 1 cm. The leading cluster can be in a different station from D.

</details>

## 1. Does MC describe our shower features in data?

First reproduce Riddhi’s SND density comparison. Record the runs, timing windows, event selection and any fitted shifts. Show the nominal comparison before applying corrections. Check each clustering feature independently, even if D agrees.

**Plots**

1. Overlay unit-area data and MC distributions by energy, with electrons and pions on separate pages. Match particle setting, energy and target. Include a data/MC ratio below each distribution where MC is populated.
2. Plot the fitted peak versus beam energy and the data/MC peak ratio with uncertainties. Use a Gaussian only for a well-defined peak and state the fit range. For skewed shapes, show the median and central 68% interval.
3. Once section 4 gives a clustering cut, compare its pass rate in data and MC without retuning it. Show the fraction of events with a valid feature first. A unit-area plot can hide missing events.

Start with the **2024 H4 tungsten** sample (`W_2walls_28plates`).

| First check | Compare | Why |
|---|---|---|
| 100 GeV electrons | Run 100916 vs 100 GeV electron MC | Both use [−0.5, 2.0] clock cycles. The beam moved up 20 mm. Check vertical impact position. |
| 200 GeV electrons | Run 100902 vs 200 GeV electron MC | Check a higher energy with the same timing window. |
| 180 GeV positive-pion setting | Runs 100946 and 100947 separately vs π⁺ MC | Rates and beam positions changed. Keep the negative setting separate. |

**Report** which features agree within uncertainties, where the discrepancy changes with energy, and how many percentage points separate data and MC pass rates. This tungsten sample has no same-energy electron–pion data pair. Testbeam electrons also lack the hadronic recoil of νₑ CC events. Use these comparisons to check detector modelling.

<details>
<summary>Run caveats, other energies and input paths</summary>

- 150 GeV electron run 100928 uses the same window as 100 GeV. For 250 and 300 GeV (100904 and 100905), data upper edges widen to 2.1 and 2.2 cycles while MC stays at 2.0. Recompute D and F for hit-selection variations and keep the nominal cuts fixed.
- Run 100933 supplies 49,974 of 50,000 selected 50 GeV electron entries. The log mentions clock desynchronisation. Check timing by file before using it.

**Keep 2023 H8 iron separate.** The [H8 paper, §2.3 and Table 1](https://arxiv.org/pdf/2504.01716#page=7) describes three 10 cm iron walls in this configuration. Comparing 240 GeV H8 pions with 250 GeV H4 electrons changes both target and energy. The positive beams at 100, 140 and 180 GeV included protons and pions. A catalogue label of 211 is a beam setting. Only 3,597 of 50,000 selected H8 entries at 180 GeV have a valid horizontal fraction. A unit-area plot hides that loss.

- Read `plan.json` in `/afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features-testbeam/testbeam/testbeam-full-windows-width-run100916/`. Its 489 jobs comprise 29 W data, 75 W MC and 385 H8 data sources. Use each job's partition and effective timing. The timing table's reference run can differ from the actual input run. The plan records no extra 7 p.e. cut.
- Use `plots/1d/silvia__scifi_horizontal_cluster1_density_fraction/selected/summary.csv` for selected and valid counts. The 240 GeV H8 supplement is a separate production. A timing table entry does not mean the sample was processed.
- The H4 notes are from the `Oct2024 H4` sheet of `/eos/experiment/sndlhc/convertedData/commissioning/testbeam_24/README/sndlhc_October2024TestBeam_runList.xlsx`. Check whether the issues mentioned in the run comments affected the selected events.
- The neutrino and testbeam campaigns share the clustering and feature calculations but use different converter versions. Verify MC timing before transferring any correction. The v13 neutrino plan does not record the same explicit per-job timing fields.

</details>

## 2. How well does each feature separate νₑ CC from NC on its own?

Use **νₑ CC as signal** and **νₑ NC + νμ NC as background**. Apply `0 ≤ count_ds ≤ 6` to the downstream muon system (DS) hit count. Retain the original physics weights for both NC flavours. Track residual νμ CC separately in section 5.

Use the same valid events for every curve in a comparison. Count and exclude missing values such as `-999` by class. Keep valid zeros. Fix the feature list, cut direction and binning on development events. Report performance on held-out events. If previous choices used those events, label the result exploratory.

**Plots**

1. Draw one panel per feature. Overlay weighted, unit-area νₑ CC and NC distributions with common bin edges.
2. Scan a threshold on each feature. Plot the receiver operating characteristic (ROC) curves together, with NC efficiency on the x-axis and signal efficiency on the y-axis. Put the area under each curve (AUC) in the legend.

Efficiency is the weight of events passing the cut divided by the weight of all eligible events of the same class. At 70% signal efficiency, read across the ROC plot. The curve furthest to the left accepts the fewest NC events.

**Illustrative ranking**

| Feature | AUC | NC accepted at 70% signal |
|---|---:|---:|
| SND density | 0.85 | 20% |
| Horizontal cluster density fraction | 0.80 | 28% |
| Cluster width | 0.76 | 35% |
| Cluster QDC per hit | 0.72 | 42% |

**Report** both the overall ranking and performance at the chosen efficiency. In this example, F is weaker than D alone. It could still reject NC events that pass the density cut.

<details>
<summary>How to locate and check the v13 sample</summary>

Use Silvia's output directory `/afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/`.

- `yield-20fb-v13-width-all` has 1,866 sources and **172,682** converted events. Its `plan.json` points to the reused EOS features. The [v13 conversion policy](https://github.com/yang-zhibin/snd-ml/blob/508da77/convertData/sample_selection.py) reads the external `SciFiMinHits == 1` cutflow flag. Do not add a new SciFi multiplicity cut when reproducing this table.
- `yield-20fb-v13-width-ds-le6` uses the same sources. Check `plots/1d/count_scifi/ds_le6/summary.csv` against `plots/1d/count_scifi/selected/summary.csv` in the first run. Use `selected_entries` and `scaled_integral`. The two campaigns are overlapping views of the same events. Never concatenate them.
- The 976 electron-flavour sources represent 14,640 fb⁻¹ and the 890 muon-flavour sources represent 13,350 fb⁻¹. The reader already scales yields to 20 fb⁻¹ using `plots/normalization.json` by group and geometry.
- After the DS cut, the horizontal fraction is valid for all 25,224 signal events and 27,792 of 27,793 NC events. One νμ NC entry is missing. Check the valid count again when adding width or charge.

</details>

## 3. What does clustering add at similar SND density?

Imagine two showers with D = 12,000. The leading horizontal cluster contains 40% of the total cluster density in one shower and 10% in the other. A density cut treats both events identically. **Which pattern is more common in νₑ CC events?**

**Plots**

1. Put two 2D distributions side by side, one for νₑ CC and one for NC. Use D on the x-axis and F on the y-axis. Use identical bins, unit-area normalisation and a common colour scale.
2. Slice the maps into six D intervals. In each panel, overlay the two F distributions normalised separately. Include event counts and the AUC for that interval.
3. Plot AUC against D with statistical uncertainties and a horizontal line at 0.50. Keep the same score direction in every interval.

**Example six-panel layout** · Adjust the boundaries on development events so both classes have enough entries.

| Left | Centre | Right |
|---|---|---|
| 0 ≤ D < 5,000 | 5,000 ≤ D < 10,000 | 10,000 ≤ D < 15,000 |
| 15,000 ≤ D < 20,000 | 20,000 ≤ D < 25,000 | D ≥ 25,000 |

**Report** where separation survives after accounting for differences in D. If signal tends to occupy the upper end of a panel and NC the lower end, repeat in narrower intervals. Look for differences between SciFi views or shower start stations. AUC near 0.50 can also occur when the two shapes cross.

<details>
<summary>Worked example · Calculate conditional AUC by hand</summary>

Suppose eight equally weighted events have exactly the same D.

| Class | Four values of F | Passing F ≥ 0.25 |
|---|---|---:|
| νₑ CC | 0.18, **0.26, 0.32, 0.40** | 3 of 4 |
| NC | 0.08, 0.12, 0.20, **0.28** | 1 of 4 |

The cut keeps 75% of signal and 25% of NC. Compare each signal value with all four NC values. Count one point for a larger value and half a point for a tie. The four signal events score 2, 3, 4 and 4. This gives **AUC = 13/16 = 0.8125** for F. All D values are tied, so D scores 0.50.

For a finer check, calculate AUC inside 1,000-unit D intervals. Vary the width to 500 and 2,000. If a single summary is needed, weight each interval's AUC by the smaller of its signal and NC weight totals. Report intervals missing a class. A pooled AUC includes pairs from different intervals.

[conditional_auc.py](conditional_auc.py) implements the calculation and [study.py](study.py) shows how to use the event reader. Density matching is a diagnostic. Restore the original weights for sections 4–6.

</details>

## 4. Does adding a cluster cut improve the selection?

**Main comparison · illustrative values**

| Selection | Cut | Signal kept | NC accepted | Relative NC reduction vs A |
|---|---|---:|---:|---:|
| A · Density alone | D ≥ d₁ | 70% | 20% | Reference |
| B · Fraction alone | F ≥ f₁ | 70% | 28% | −40% |
| C · Combined | D ≥ d₂ and F ≥ f₂ | 70% | 14% | **+30%** |

For every 100 NC events, A keeps 20 and C keeps 14. At the same signal efficiency, this is a drop of 6 percentage points, or **1 − 14/20 = 30% fewer NC events**. Simply adding a cut to A could also remove signal. Allow the density threshold to change.

**Plots**

1. Draw the three selection boundaries on the νₑ CC and NC maps from section 3. Shade the accepted region for C.
2. Put signal efficiency on the x-axis and NC acceptance on the y-axis for A, B and C. Mark 70% signal efficiency. The lower curve is better.

<details>
<summary>How to tune the cuts and calculate the paired uncertainty</summary>

1. On development events, find the tightest D-only and F-only cuts that retain at least 70% of signal. For C, scan minimum F from 0 to 1 in steps of 0.01. Retune D at each step and pick the pair with the lowest NC acceptance that meets the target.
2. Freeze all thresholds for the yield calculation. On held-out events, also trace the curves by varying D for A and C and F for B. Keep C’s chosen F threshold fixed. Events failing that threshold stay in the denominator.
3. Interpolate only between points bracketing 70%. If C cannot reach it or A accepts zero NC, the relative reduction is undefined. If C selects the same cut as A, the gain is zero.
4. Estimate the uncertainty with 1,000 paired bootstrap samples. Within each class, resample the same held-out events for all selections, keeping their weights and the chosen F threshold. Recalculate the relative reduction each time.

</details>

**Report** the relative reduction in NC acceptance with a paired 95% bootstrap interval and the number of usable replicas. A gain is established for this MC comparison only if the interval lies above zero and the target is reliably reachable. This interval covers test-sample statistics. Check detector and background uncertainties separately.

## 5. How many signal and background events remain?

Use the **frozen cuts** on the same held-out events. Record the achieved signal efficiency for each selection. It may differ from the interpolated 70% comparison in section 4.

**Cutflow at 20 fb⁻¹** · The first row comes from the existing v13 production. Dashes mark results still to be measured.

| Selection | νₑ CC | νₑ NC | νμ NC | νμ CC | NC + νμ CC |
|---|---:|---:|---:|---:|---:|
| 0–6 DS hits | 34.46 | 10.65 | 29.96 | 10.92 | 51.53 |
| Common valid D and F | — | — | — | — | — |
| A · Density alone | — | — | — | — | — |
| B · Fraction alone | — | — | — | — | — |
| C · Combined | — | — | — | — | — |

Apply A, B and C in parallel to the common valid sample. For each class, multiply the **full valid yield at 20 fb⁻¹** by its **held-out weighted efficiency**. The weight in the test half alone covers only part of the exposure.

**Plots**

- Stack the four expected yields for each selection.
- Plot νₑ CC purity against signal efficiency. For this sample, purity is the νₑ CC yield divided by the sum of the four yields.

**Report** how many NC events are removed, how many signal events remain and whether extra νμ CC leakage offsets the gain. The table covers four neutrino classes. Neutral hadrons and muon DIS are outside this estimate.

<details>
<summary>Check the preselection and the scope of the result</summary>

| Interaction | Converted entries | With 0–6 DS hits | Expected after DS cut |
|---|---:|---:|---:|
| νₑ CC · signal | 43,261 | 25,224 | 34.46 |
| νₑ NC | 13,219 | 7,798 | 10.65 |
| νμ NC | 27,357 | 19,995 | 29.96 |
| νμ CC | 88,845 | 7,290 | 10.92 |

**Why treat NC as background?** The [published SND@LHC zero-muon analysis, pp. 4–6](https://arxiv.org/pdf/2411.18787#page=4) included NC in its inclusive signal and constrained it for the separate νₑ CC result. Here we target νₑ CC specifically. Our `count_ds <= 6` criterion also differs from the paper's veto on hits in the last two DS planes.

A gain over D alone is specific to this comparison. To claim an improvement in physics sensitivity, compare the expected uncertainty on the νₑ CC rate in the full analysis with and without clustering, including detector and background uncertainties.

</details>

## 6. Does a boosted decision tree also benefit?

**Second priority for January 11.** Train three boosted decision trees (BDTs) on the same v13 events. Write down the exact input lists, separating the existing variables from the clustering group.

| Model | Inputs | Question |
|---|---|---|
| BDT 1 | Existing baseline features | How well does the baseline perform? |
| BDT 2 | Clustering features only | How much can clustering do alone? |
| BDT 3 | Baseline + clustering features | What does clustering add to the baseline? |

Keep the event split, weights, preprocessing, hyperparameters and training seeds identical. Use a validation sample for tuning and reserve the test sample for evaluation. The [earlier v7 and wH2 comparison](https://github.com/yang-zhibin/snd-ml/blob/0c9e522f79bf82bdd608a227f53894f3d1373a39/presentations/2026-12-snd27-em-shower/sections/99_backup.tex) changed both the production sample and several inputs.

**Plots** — Show held-out score distributions, overlaid ROC curves and the relative change in NC acceptance versus signal efficiency. Keep feature importance as a supplementary plot.

**Report** the paired difference between BDT 3 and BDT 1 at the same signal efficiency. This measures the contribution of the clustering group. To isolate F, repeat with F as the only added input.

---

<details>
<summary>Optional Python example · Compare A, B and C for the horizontal fraction</summary>

From the root of [Silvia’s checkout with the reader](https://github.com/yang-zhibin/snd-ml/blob/0c9e522f79bf82bdd608a227f53894f3d1373a39/feature_production/tools/bdt_cc_nue.py), point `RUN` to the directory containing `plan.json` and `plots/normalization.json`. The first read needs access to the EOS sources listed by the plan. Use your own cache and rebuild it if the production changes. For a full cache build use a batch worker.

```bash
set +u
source snakemake/envs/env_lcg.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export RUN=/afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/yield-20fb-v13-width-all
```

Save the example as `check_gain.py` and run `python3 check_gain.py` in the same shell. The example assumes larger D and F favour signal. It prints their individual AUCs, frozen cuts, per-class efficiencies, projected yields and the comparison at 70%. For the curves, plot the returned `s` on the x-axis and `b` on the y-axis. Lower is better at fixed `s`. It uses the reader without training a model.

```python
import os
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score

sys.path.insert(0, "feature_production/tools")
import bdt_cc_nue as reader

run = Path(os.environ["RUN"]).resolve()
D = "density_sndsw_scifi"
F = "silvia__scifi_horizontal_cluster1_density_fraction"
reader.FEATURES[D] = reader.KNOWN[D]
cache = Path("study-cache") / run.relative_to("/") / "events.npz"
a = reader.load(run, cache)
g, ds, d, f, w = (a[k] for k in ("group", "count_ds", D, F, "weight"))
for k, label in enumerate(reader.NAMES):
    rows = g == k
    ds_rows = rows & (ds >= 0) & (ds <= 6)
    print(label, "converted / DS / weighted DS",
          rows.sum(), ds_rows.sum(), w[ds_rows].sum())
signal = g == 0  # 0 = CC nue, 2 and 3 = NC
pre = np.isin(g, [0, 2, 3]) & (ds >= 0) & (ds <= 6)
valid = np.isfinite(d) & (d >= 0) & (f >= 0) & (f <= 1)
if not np.isfinite(w).all() or (w < 0).any():
    raise ValueError("Check the physics weights")
for name, cls in [("CC nue", signal), ("NC", ~signal)]:
    m = pre & cls
    if w[m].sum() <= 0:
        raise ValueError("No weight for " + name)
    print(name, "excluded weight fraction", w[m & ~valid].sum() / w[m].sum())

dev = pre & valid & (a["split"] < 0.5)
test = pre & valid & (a["split"] >= 0.5)
target = 0.70

def curve(m, floor):
    # m is a boolean mask or a vector of resampled row indices.
    if any(w[m][cls[m]].sum() <= 0 for cls in (signal, ~signal)):
        raise ValueError("Both classes need positive weight")
    # Keep events failing F in the denominator, below every valid D cut.
    # None scans F alone. A numeric floor scans D at fixed minimum F.
    score = f[m] if floor is None else np.where(f[m] >= floor, d[m], -1.0)
    b, s, cut = roc_curve(signal[m], score, sample_weight=w[m],
                          drop_intermediate=False)
    ok = cut >= 0
    return s[ok], b[ok], cut[ok]

candidates = []
for floor in np.linspace(0, 1, 101):
    s, b, cut = curve(dev, floor)
    i = np.searchsorted(s, target)
    if i < len(s):
        candidates.append((b[i], floor, cut[i]))

# F >= 0 includes every valid event, so the first pair is density alone.
baseline, extended = candidates[0], min(candidates)
sf, bf, fcut = curve(dev, None)
fraction_cut = fcut[np.searchsorted(sf, target)]
for name, x in [("D", d), ("F", f)]:
    print(name, "AUC", roc_auc_score(signal[test], x[test], sample_weight=w[test]))

held = a["split"] >= 0.5
common = (ds >= 0) & (ds <= 6) & valid
selections = [("A", baseline[1], baseline[2]), ("B", fraction_cut, 0.0),
              ("C", extended[1], extended[2])]
for name, floor, threshold in selections:
    passed = (f >= floor) & (d >= threshold)
    print(name, "frozen D and F thresholds", threshold, floor)
    for k, label in enumerate(reader.NAMES):
        rows = common & (g == k)
        m = rows & held
        if w[m].sum() <= 0:
            print(label, "no test weight")
            continue
        eff = np.average(passed[m], weights=w[m])
        full = w[rows].sum()
        print(label, "valid yield / efficiency / projected yield", full, eff, full*eff)
    s, b, cut = curve(test, None if name == "B" else floor)
    # Plot (s, b) here for each selection.

def at_target(m, floor):
    s, b, _ = curve(m, floor)
    i = np.searchsorted(s, target)
    if i == len(s):
        return None
    return np.interp(target, s[i-1:i+1], b[i-1:i+1])

def reduction(m):
    ref = at_target(m, baseline[1])
    new = at_target(m, extended[1])
    if ref is None or new is None or ref <= 0:
        return None
    return 1 - new / ref

print("NC acceptances at target (A, B, C)",
      at_target(test, 0), at_target(test, None), at_target(test, extended[1]))
gain = reduction(test)
if gain is None:
    print("Target unreachable or zero baseline NC acceptance")
else:
    print("Relative NC reduction, C vs A (%)", 100 * gain)
```

For the paired statistical interval, append this block. It assumes independent MC events. If several entries share a simulated parent, resample independent parents together instead. The interval is conditional on usable replicas. If many replicas cannot reach the target, report the comparison as inconclusive.

```python
if gain is not None:
    rng = np.random.default_rng(42)
    strata = [np.flatnonzero(test & (g == k) & (w > 0)) for k in (0, 2, 3)]
    draws = []
    for _ in range(1000):
        m = np.concatenate([rng.choice(r, len(r)) for r in strata if len(r)])
        value = reduction(m)
        if value is not None:
            draws.append(value)
    print("Usable replicas", len(draws), "of 1000")
    if draws:
        print("95% interval over usable replicas (%)",
              100 * np.percentile(draws, [2.5, 97.5]))
```

</details>

<details>
<summary>Related experimental methods</summary>

- [ATLAS, Tables 3–4](https://arxiv.org/pdf/physics/0505127#page=30) compares shower variables at fixed signal efficiency.
- [T2K, Fig. 2](https://arxiv.org/pdf/1311.4750#page=5) gives an example of a two-variable cut for π⁰ rejection.
- [Larkoski, Thaler and Waalewijn, §2.3](https://arxiv.org/pdf/1408.3122#page=8) explain why weak correlation alone cannot establish a gain in classification.
- [NOvA, Fig. 5](https://arxiv.org/pdf/1511.00351#page=7) checked identification efficiencies with real electromagnetic showers and used differences from simulation to assess uncertainty.
- [Cowan et al., §§3.2 and 4](https://arxiv.org/pdf/1007.1727#page=10) describe expected sensitivity. Check sparse bins with pseudoexperiments.

</details>
