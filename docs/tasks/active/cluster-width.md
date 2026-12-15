# Task: leading-cluster width (silvia plugin), MC neutrino study

Status: active
Last updated: 2026-12-10 12:30 Europe/Zurich

## Goal

New variable: width of the leading SciFi cluster per view = number of
consecutive channels it spans (expected small for hadronic, large for EM).
Study it in mc-neutrino exactly like the other silvia variables: shape run,
then 20 fb^-1 yield plots for all events, count_ds == 0 and count_ds > 0.
User decisions (2026-12-10): gap-1 definition (same clusters as density);
no gap-1 total cluster count (the baseline gap-0 scifi_cluster_total_count is
already plotted in the yield/DS runs).

## Work location

- Worktree: `/afs/cern.ch/user/s/svicenti/snd-ml-cluster-width`
- Branch: `task/silvia-cluster-width`
- Starting commit: `a305402`
- Main checkout has another chat's presentation work: not touched.

## Definition

`silvia__scifi_{vertical,horizontal}_cluster1_width = last_channel - first_channel + 1`
of the highest-QDC gap-1 cluster in that view (bridged single gaps counted);
-999 when the view has no cluster. Schema histogram [0, 300] (60 bins); yield
configs override to [0, 500] (50 bins) because MC CC values reach > 300.

## Completed checkpoints

- `508da77` - features.py, schema.yaml, test_plugin.py (12/12 OK, test_campaign OK, LCG_107 lxplus926).
- Plan shape-full-v13-width (write_plan.py, --sample full --normalization shape, default
  histogram settings = v12): 1866 sources, campaign 02d9dfecb78b... = shape-full-v12 =
  ~/shower-configs/audit-20fb.json, so the audit is reusable for yield.
- Smoke test source 1413 locally: converted + validated; widths CC ~160-310, NC 5-72.
- DAG (make_dag.py, source 4 GB/6 h, stages 30 GB, plots 16 GB) submitted lxplus926 12:24,
  LCG env, `condor_submit_dag -import_env -maxjobs 40` -> DAGMan 13310661.
- Hist configs: ~/shower-configs/histograms-{v12,no-ds,with-ds}-width.yaml (copies + width).

## Status command

`condor_q -dag svicenti`; `tail /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/shape-full-v13-width/logs/dag/production.dag.dagman.out`.
Done when `<run>/plots/complete.json` exists.

## Next action

When shape-full-v13-width is complete, from this worktree (LCG env,
FEATURE_DEV_SNAKEMAKE=<venv>/bin/snakemake) write three yield plans with
`--normalization yield --exposure-manifest ~/shower-configs/audit-20fb.json
--reuse-sources .../shape-full-v13-width --plot-config ~/shower-configs/plotting-clean.yaml`
and `--hist-config` histograms-v12-width / no-ds-width / with-ds-width, runs
yield-20fb-v13-width-{all,no-ds,with-ds}; one selection per run (two crashed ranges).
Do not modify this worktree while its DAGs run (worker check_code).

## 2026-12-10 15:20 — AFS quota full; sources moved to EOS

work.svicenti reached 98% (~12:48): DAG 13310661 had 40 jobs held (Disk quota exceeded writing logs),
385/1866 sources done. Testbeam DAGs 13305747/13305788 lost sources (Errno 39 temp cleanup) for the same cause.
User decisions: pause + move MC sources to EOS; free AFS. Actions: condor_hold then condor_rm 13310661;
deleted sources/ of testbeam-full-v3-gap1, testbeam-small-v1, testbeam-small-v2 (no plan reuses them;
plans/logs/plots kept) -> 88%; deleted the superseded AFS run dir shape-full-v13-width.
New plan shape-full-v13-width-eos (same campaign 02d9dfecb78b, commit 508da77) with
--feature-root /eos/user/s/svicenti/snd-ml-outputs/shower-features: source ROOTs on
/eos/home-s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/shape-full-v13-width-eos/sources, logs/plots on AFS
(/afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/shape-full-v13-width-eos).
Local smoke test source 1413 to EOS OK. DAG (stages 30 GB, plots 16 GB) -> DAGMan 13311764 (15:21).
Yield runs: use --reuse-sources .../shape-full-v13-width-eos (otherwise as in Next action).

## 2026-12-11 — shape done; yield + plots-only runs

shape-full-v13-width-eos DONE 2026-12-11 01:14 (1869/1869 nodes). Shape plots:
<run>/plots/1d/silvia__scifi_{vertical,horizontal}_cluster1_width/selected/plot.pdf.
User asked x-axis titles "Cluster 1 vertical/horizontal width" and 20 fb^-1 plots.
Configs: ~/shower-configs/plotting-clean-width.yaml (plotting-clean + feature_overrides titles),
~/shower-configs/plotting-shape-width.yaml (default plotting.yaml + titles); hist configs *-width.yaml titles aligned.
Plans (worktree 508da77, LCG, write_plan.py): shape-full-v13-width-plots (--reuse-sources v13-eos, shape,
plotting-shape-width; reuse_histograms set) -> DAGMan 13326615; yield-20fb-v13-width-all (yield, audit-20fb,
histograms-v12-width, plotting-clean-width; stages 40 GB) -> DAGMan 13326629. no-ds / with-ds plans being written.
AFS: testbeam-full-v4-run100916/sources moved to EOS (/eos/user/s/svicenti/snd-ml-outputs/shower-features-testbeam/
testbeam/<run>/sources, symlink on AFS, 1924 files verified names+sizes) -> 81%; windows and 7pe runs next.

## 2026-12-11 16:20 — yield 20 fb^-1 width runs
- yield-20fb-v13-width-all: DONE (DAGMan 13326629, status 0, plots/complete.json).
- yield-20fb-v13-width-with-ds: DONE (DAGMan 13326702, status 0).
- yield-20fb-v13-width-no-ds: histograms still running (job 13334338).
- Yields at 20 fb^-1 (all / DS>0): CC nue 59.1/37.8, CC numu 133.1/128.2, NC nue 18.1/11.4, NC numu 41.0/19.4.
- Next: when no-ds finishes, check plots/1d/silvia__scifi_{vertical,horizontal}_cluster1_width/.

## 2026-12-13 — DS > 6 width run
User: count_ds > 0 not of interest; wants count_ds > 6 as for the other variables (yield-20fb-ds-gt6-density-v1).
Config ~/shower-configs/histograms-ds-gt6-width.yaml (= histograms-with-ds-width.yaml, selection ds_gt6 'count_ds > 6').
Plan yield-20fb-v13-width-ds-gt6 (same write_plan command as the other width yield runs, 1866 sources reused from
shape-full-v13-width-eos, commit 508da77, plotting-clean-width) -> DAGMan 13336338 (stages 40 GB, plots 16 GB).
Done when <run>/plots/complete.json; plots in <run>/plots/1d/silvia__scifi_{vertical,horizontal}_cluster1_width/ds_gt6/.
Do not modify the worktree while it runs. Deletion of yield-20fb-v13-width-with-ds pending user confirmation.

## 2026-12-13 — BDT with cluster 1 width
- yield-20fb-v13-width-no-ds DONE 2026-12-11 18:34. yield-20fb-v13-width-ds-gt6 (DAGMan 13336338, submitted by user 12-13 13:42) running.
- bdt_cc_nue.py (main checkout, uncommitted): KNOWN += silvia__scifi_{vertical,horizontal}_cluster1_width.
- Local run lxplus926, LCG env, --run mc-neutrino/yield-20fb-v13-width-all (v13 EOS sources), FEATURES = file default (v3, 7 vars):
  bdt-cc-nue-v13-width-w2 (+V,+H width), -base (no width, same events.npz), -wH (+H width). Logs: <dir>.log.
- BDT DONE 2026-12-13. AUC test weighted shower / +count_ds: base 0.8788/0.9080; wH 0.8799/0.9094; w2 0.8808/0.9096.
  Width becomes top variable by gain (w2: V 0.42, H 0.36) and permutation (V 0.14, H 0.09) but replaces count_scifi
  (perm 0.42 -> 0.06): little new information. Next: user decides whether to keep width in the BDT.
- yield-20fb-v13-width-ds-gt6 DONE 2026-12-13 17:47 (DAGMan 13336338, status 0, plots/complete.json).

## 2026-12-14 — DS<=6 width run + SND density replot
- yield-20fb-v13-width-ds-le6: hist ~/shower-configs/histograms-ds-le6-width.yaml (ds_le6: count_ds <= 6; also
  density_sndsw_scifi bins 25, logy false), plotting-clean-width, stages 40 GB.
- User: SND density plots with same normalization (already yield 20 fb^-1 in every run), binning as density fraction
  (25 bins), linear y. Light runs yield-20fb-v13-snd-density-{all,no-ds,with-ds,ds-gt6}: hist
  ~/shower-configs/histograms-snd-density-<sel>.yaml (only density_sndsw_scifi; include_baseline/plugin false), stages 16 GB.
- Planned/submitted from worktree 508da77 (background script); DAGMan ids in <run>/logs/dag/production.dag.dagman.out.
- yield-20fb-v13-width-ds-le6 submitted: DAGMan 13340482.
- 2D (user): E vs V/H density fraction, E vs cluster QDC per hit, E vs V/H width; 50x50 bins, observed ranges, linear z
  (as existing energy_vs_*_density). Light runs yield-20fb-v13-2d-energy-{all,no-ds,with-ds,ds-gt6,ds-le6}, hist
  ~/shower-configs/histograms-2d-energy-<sel>.yaml, stages 16 GB. Output <run>/plots/2d/<name>/<selection>/.
- Submitted: width-ds-le6 13340482; snd-density all 13340524, no-ds 13340786, with-ds 13341335, ds-gt6 13342035.
- 2D submitted: all 13341105, no-ds 13341879, with-ds 13342172, ds-gt6 13342298, ds-le6 13342483.
- 2026-12-15 BDT wH2 = wH minus scifi_cluster_total_count and V cluster1 station (user: correlations): output mc-neutrino/bdt-cc-nue-v13-width-wH2 (+.log), events.npz copied from wH.
  wH2 DONE: AUC test weighted 0.8759 / +DS 0.9072 (wH 0.8799/0.9094). Width perm importance 0.39 (0.29 with DS).
- 2026-12-15 user: 2D E vs SND density, no-DS only. Run yield-20fb-v13-2d-energy-snd-density-no-ds, hist ~/shower-configs/histograms-2d-energy-snd-density-no-ds.yaml (same plan command as 2d-energy runs, plotting-clean-width), stages 16 GB, plots 8 GB, submitted lxplus926. Output plots/2d/energy_vs_snd_density/no_ds/plot.pdf.
- 2026-12-15 user: 2D E vs other density fraction, all events: run yield-20fb-v13-2d-energy-other-density-all, hist ~/shower-configs/histograms-2d-energy-other-density-all.yaml, DAGMan 13363003 (lxplus926). For talk slide 11 (mean profile, page 2).
