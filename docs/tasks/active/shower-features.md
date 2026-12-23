# Task: shower-features

## Current state

- Lifecycle: active
- Worktree: `/afs/cern.ch/work/z/zhibin/worktrees/snd-ml-shower-features`
- Branch: `task/shower-features`
- Last verified: 2026-11-20T13:57:27+01:00
- Implementation checkpoint: db1061162f94aa850a17de9cd1056b40f5f81b4a
- Implemented: setup --batch deploys pinned official Snakemake-Profiles/htcondor with private packages, CERN options and a portable adapter; saved ignored profile auto-selects for full runs, --batch enables small canary, --profile overrides and --jobs controls concurrency. Configured cluster-generic and native htcondor profiles accepted. Generated adapter uses private htcondor2, shared filesystem, account-owned logs, recorded-ID cancellation and runtime minutes-to-seconds mapping (60min default). Repeats preserve profile customizations; --check is read-only. Worker plotting/features unchanged. Guides updated. Implementation and validation commits published to GitHub origin/task/shower-features through 7915088; publication checkpoint follows.
- Validation: Publication verification: pwd/branch match, initial Git clean, origin is git@github.com:yang-zhibin/snd-ml.git; fetch showed 0 remote-only/5 local-only commits; normal push ed65b3c..7915088 succeeded. Main launcher handoff and git diff --check passed. Prior scientific validation (not rerun for publication): Verified pwd/task branch and clean initial Git. Isolated setup initially found legacy htcondor import missing; corrected to htcondor2. Fresh/repeat/check setup passed, dependency checks passed. LCG107 Python3.11.9 on lxplus9105:40 production tests and5 setup tests passed; added cancellation receipt test, final10 batch tests passed. Saved-profile full dry-run planned1866 sources with no execution. Canary preflight passed inputs, SNDSW, Kerberos and schedd WRITE. Actual canary exit0/six DAG tasks complete via5 CERN jobs; verified4 events,13 Silvia branches,96 histogram counts/variances,24 PDF pages/shapes and all receipts. Identical repeat exit0/nothing to do/no new submissions. Targeted condor_q shows no remaining canary jobs. README links and git diff --check pass.
- Remaining limitations: CERN batch tested on Zhibin account with two sources/four events only; no full1866-source execution, coworker-account qualification or physical yield audit. Full-scale memory/runtime may require tuning. Official upstream profile is pinned with documented maintained CERN adaptations; external custom profiles require their own validation. Cancellation tested with mocked scheduler, not interruption of a live job. Test environment/profile live in ignored checkout output and must be retained while selected. New run names required after HEAD/code changes.
- Running jobs: No submissions or scheduler recheck during publication; last verified batch state follows. Canary clusters16608353,16608354,16608356,16608357,16608359 completed; targeted condor_q returned no rows. No new full campaign, no pending task jobs. Unrelated other-checkout jobs left untouched. Single Next action unstarted.
- Outputs: Batch canary /afs/cern.ch/work/z/zhibin/snd-ml-outputs/shower-features/mc-neutrino/batch-canary-20261120/ contains sources/{0,1}/features.root, validation/parity receipts, batch-execution.json,96 histograms and24 PDFs. Evidence feature_dev/output/batch-20261120/{setup.log,setup-retry.log,check.log,repeat.log,unit.log,setup-unit.log,unit-batch-final.log,full-dry-run.log,access.log,canary.log,canary-repeat.log,verify.py,verification.json}. Private venv and profile at same evidence base; per-job logs under venv/htcondor_logs/<token> (IDs in verification.json). Changed .gitignore, feature_dev/setup_env.py, feature_production/{batch.py,batch_adapter.py,cli.py,Snakefile,tests/test_batch.py,README.md}, README_SHOWER_FEATURES.md, feature_dev/TEST_RESULTS.md and this task. Original environment/profile unchanged; ignored .feature-dev-snakemake and .feature-production-profile select isolated tested setup.

## Goal

Unify shower feature computation and diagnostics.

## Next action

Have the coworker run setup --batch and the documented bounded two-source canary on her own account, verifying credentials, input access and output/log paths before agreeing full-campaign resource limits; do not start full production from this checkpoint.

## Checkpoint history

Original record preserved verbatim: [earlier checkpoints](../history/unified-shower-features-before-workflow-v2.md). Historical next actions are context, not current authorization.

### 2026-11-12T16:44:35+01:00 — AFS output consolidation

/afs/cern.ch/work/z/zhibin/snd-ml-outputs/unified_shower_features_v1 (existing campaign retained); EOS production roots unchanged.

Compatibility links preserve migrated old paths. No production job was submitted.
The central audit and test plan are in the develop checkout at
`docs/tasks/output-migration-validation-20261112.json` and `docs/tasks/OUTPUT_STORAGE.md`.
Scientific next actions above remain unchanged.

### 2026-11-13T10:10:35+01:00 — Task renamed

Renamed task and branch from `unified-shower-features` to `shower-features`. Worktree: `/afs/cern.ch/work/z/zhibin/worktrees/snd-ml-shower-features`.
Old worktree paths remain compatibility symlinks. Scientific output campaign
names and historical checkpoint records are unchanged.

### 2026-11-13T10:16:10+01:00 — Visible shortcuts renamed

Removed the old-name worktree compatibility symlinks at the user request.
The AFS home shortcut is now `~/worktrees/snd-ml-shower-features` and points
to the AFS work checkout. Reopen `shower-features.code-workspace` if an old
VS Code window still displays the previous name.

### 2026-11-13 — Feature-development interface implemented

Implemented `run_feature_dev.sh`, two-function algorithm plugins, schemas, a
versioned synthetic sample, selected-hit export/merge, and the Snakemake DAG
(calculation, validation, histograms, report). Default output is AFS work under
the existing campaign's `feature_dev/`. Content hashes select reusable stage
outputs; conflicting run names and modified cached products are rejected.

Colleague tutorial and real-sample instructions: `feature_dev/README.md`.
Validation: 41 unit/regression tests, 10 end-to-end acceptance checks, and 100
randomized pre-change baseline comparisons passed. Both `tutorial-gap1` and
`tutorial-gap0` reports were generated. Evidence: `feature_dev/TEST_RESULTS.md`.

No production algorithm was switched and no detector conversion was launched.
Real selected-hit exports and event-by-event production parity are the remaining
physics acceptance step. Example gap clustering is an unqualified hypothesis.

### 2026-11-13 — Collaborator README

Added `README_SHOWER_FEATURES.md` covering branch logic, dataset locations and
counts, current feature-file sizes, hit/cluster definitions, normalization, and
a complete plugin tutorial. Linked it from both existing READMEs. Counts are
explicitly separated into catalog, selected-event and saved-plot snapshots.
Filesystem inspection found one missing H8 feature file, source
`unified_tb23_src_e596bffdd9b7f0e203ef`, despite the older coverage JSON; this is
recorded in the guide. No report regeneration or production job was launched.

### 2026-11-13 — Independent dataset reruns

Implemented `--dataset mc-neutrino|testbeam|real-data|synthetic|mc-muon|all`,
per-dataset cache/output isolation, fixed-sample preparation with deterministic
per-group/geometry caps, and a registry for small/full exports. `all` preflights
all three physics samples and produces a report index. Provenance checks reject
synthetic/wrong-family inputs for physics registration. Full input is guarded at
256 MiB until a sharded runner exists. Normalization remains unit-area shapes.

Validation: 30 unit tests, 10 new dataset integration checks and 10 existing
integration checks passed. The synthetic wrapper demonstration completed under
`feature_dev/synthetic/dataset-demo-v1/`. Updated both collaborator guides and
`feature_dev/TEST_RESULTS.md`. Next action remains preparing and qualifying
correctly grouped real selected-hit exports; no production jobs were launched.

### 2026-11-15 — Collaborator environment audit

Confirmed LCG 107 has NumPy 1.26.4, uproot 5.3.11, PyYAML 6.0.1 and
matplotlib 3.8.3, but no Snakemake executable/distribution. A personal executable
on PATH was using LCG Python, explaining the apparent shared installation.

Tested a separate LCG-Python virtual environment at
`/tmp/zhibin/shower-snakemake-setup-20261115`. Installing with inherited LCG
PYTHONPATH reused external packages and reproduced missing `humanfriendly` when
running isolated. Installing with PYTHONPATH/PYTHONHOME unset resolved this;
`pip check` passed. Snakemake 9.17.2 completed the synthetic DAG from an `env -i`
shell with only HOME/USER/LOGNAME/PATH/LANG and FEATURE_DEV_SNAKEMAKE supplied.
Evidence: `/tmp/zhibin/shower-clean-login.log`; report:
`/tmp/zhibin/shower-env-audit-20261115/synthetic/clean-login/plot/report.html`.
These are temporary audit artifacts, not production products.

Updated collaborator setup instructions to clear Python path variables during
installation. No AFS permissions changed. Coworker's account, storage quota,
CVMFS access and physics-data permissions have not been tested. Recommend own
Snakemake venv + centrally provided LCG analysis stack, with fixed selected-hit
samples shared separately. No SNDSW or GPU needed for exported-hit development.

### 2026-11-15 — One-command collaborator setup

Implemented `./run_feature_dev.sh setup [--prefix PATH]` and `setup --check`.
The installer uses LCG Python, clears inherited Python/pip target settings,
installs pinned Snakemake 9.17.2 in a managed private venv, verifies dependencies,
and atomically saves a plain executable path in ignored `.feature-dev-snakemake`.
Future wrapper runs read the configuration automatically; explicit environment
variable overrides still take precedence. Existing unrelated environments are
refused, interrupted managed installs can be retried, and healthy repeats do
not reinstall. Nothing changes shell startup files or AFS permissions.

35 development unit tests passed. Fresh install, repeat/check, and a complete
synthetic DAG in a minimal shell without FEATURE_DEV overrides passed. The
collaborator README now gives update/setup/run commands and separate guidance
for collaborators working on their own branches. Setup evidence is recorded in
`feature_dev/TEST_RESULTS.md`. Real source export qualification is unchanged.

### 2026-11-16T17:13:29+01:00 — Verified handoff checkpoint

Verified `pwd` and `git branch --show-current` match the worktree/branch above.
Initial `git status --short` was empty. `git log -8 --format='%h %H %s'`
and `git show --stat d4f663d` verified the implementation commits and later
README update. The implementation checkpoint deliberately names an existing
implementation commit, not this documentation commit.

Implementation files since the previous recorded checkpoint were inspected via
`git diff --name-only 246eb59..HEAD`: `run_feature_dev.sh`, `.gitignore`,
`README.md`, `README_SHOWER_FEATURES.md`, the three converter/clustering files
`convertData/digi_2_features.py`, `convertData/digi_2_features_mc_muon.py`,
`convertData/scifi_plane_clustering.py`, and `feature_dev/` CLI, engine,
Snakefile, algorithms, schemas, selected-hit writer, datasets/registry, setup,
synthetic fixtures, tests and guides. Task record rename/history is preserved.
This checkpoint changes only `docs/tasks/active/shower-features.md`.

Read `docs/project/ENVIRONMENT_AND_SNAKEMAKE.md` and the LCG wrapper before
Python use. Activated `snakemake/envs/env_lcg.sh` with nounset disabled;
set `PYTHONNOUSERSITE=1` and `PYTHONDONTWRITEBYTECODE=1`. Host, directory,
interpreter/version and standard-library import preflight were recorded in the
command output. No scientific tests, detector exports or production were run.

`ls -l` verified these existing reports under the campaign output root:

- `feature_dev/tutorial-gap0/plot/report.html` (612262 bytes)
- `feature_dev/tutorial-gap1/plot/report.html` (614651 bytes)
- `feature_dev/synthetic/dataset-demo-v1/plot/report.html` (614851 bytes)

`ls -ld` found no default `feature_dev/samples` directory under that output
root. The historical `/tmp/zhibin/shower-clean-login.log` and
`/tmp/zhibin/shower-env-audit-20261115/synthetic/clean-login/plot/report.html`
were absent on this host; historical links and recorded results are retained,
not represented as revalidated. Report existence does not revalidate content.

Scheduler command: `condor_q -submitter zhibin -af ClusterId ProcId JobStatus Iwd Cmd`
returned exit 0 with no rows. No new job IDs, job logs or expected job outputs.
Use that command to refresh scheduler status before any future execution.

Handoff validation command (main checkout script, read-only, invoked from this
worktree in the activated environment):
`python3 /afs/cern.ch/work/z/zhibin/snd-ml/docs/tasks/manage_task.py --check-handoff shower-features`.

The first handoff check rejected annotations in the machine-readable timestamp
and SHA fields. Those fields were reduced to the required plain values.
Reviewed HEAD was `edc4068c1f36bd655521c4896e8517aea1f2533b` (collaborator
instructions); the implementation SHA remains the earlier setup commit.

Final handoff check: PASS (exit 0). `git diff --check`: PASS (exit 0).
Only this task record was staged for a documentation checkpoint commit; the
single Next action remains unstarted.

### 2026-11-16 — Automatic catalogue preparation implementation in progress

User authorized implementation for MC neutrinos, testbeam, real data and muon
MC, plus collaborator instructions. Verified worktree/branch and clean Git
before edits. Source inspection found existing unified CSVs with EOS digi,
geometry and cutflow paths, including real-data comparison indexed selections
and H8 testbeam indices. Mixed neutrino truth must be classified per event.
Added preparation planner/workers/Snakemake rules and a separate SNDSW wrapper;
CLI integration, tests and instructions are in progress. No conversion or jobs
started. Existing historical next actions are superseded by this implementation
request; the single current Next action will be refreshed after validation.

### 2026-11-16T19:21:04+01:00 — Preparation validation milestone

35 existing unit tests and 16 preparation tests passed; the 10-check existing
dataset integration passed. Shared-catalogue `--dataset all --dry-run` passed
(8 neutrino, 45 testbeam, 4 real-data source files); no output directory was
created. Log: `/tmp/zhibin/feature-source-preview-20261116.log`.
A two-event single-neutrino-source canary passed export, parity and assembly
through the actual SNDSW/LCG preparation DAG after fixing Snakemake's precreated
output-parent handling. Log: `/tmp/zhibin/feature-auto-canary-20261116/run-retry.log`.

Now validating two selected events per representative source across the three
testbeam families, two real-data groups and upward muon MC. These are bounded
local canaries, not production or HTCondor jobs. Commands use
`./run_feature_dev.sh --dataset all` (then `--dataset mc-muon`),
`--dataset-config /tmp/zhibin/feature-auto-canary-20261116/all-datasets.json`,
`--sample small --run canary-report --algorithm gap_clusters`, and
`--output-root /tmp/zhibin/feature-auto-canary-20261116/all-output`.
Expected reports: `<output-root>/<dataset>/canary-report/plot/report.html`;
converter logs/receipts: `<output-root>/.samples/<dataset>/<signature>/`.
Controller logs: `/tmp/zhibin/feature-auto-canary-20261116/all-run.log` and
`muon-run.log`; inspect with `tail -n 40` while local processes run.
No full default export or production campaign was started.

### 2026-11-16T19:27:43+01:00 — Automatic preparation implementation and handoff

Verified on `lxplus939.cern.ch`: `pwd` and `git branch --show-current` match
this record. Implementation commit `daf2aff43f19ba5c7595cc7c3d11e95d4956ce50`
exists before this documentation checkpoint. No other checkout was edited.

Changed implementation files: `feature_dev/sources.py`, `prepare.py`,
`PrepareSnakefile`, `run_export.sh`, `cli.py`, `datasets.yaml`, `selected_hits.py`,
`tests/test_sources.py`, `run_feature_dev.sh`, and
`convertData/digi_2_features.py`. Updated `README_SHOWER_FEATURES.md`,
`feature_dev/README.md` and `feature_dev/TEST_RESULTS.md`. This separate
checkpoint updates only `docs/tasks/active/shower-features.md`; historical
records and links above are preserved.

Commands/results (LCG activation and preflight in the same shell, user-site and
bytecode disabled):

- `python3 -m unittest discover -s feature_dev/tests -p 'test_*.py'`: 51 passed.
- `python3 -m unittest discover -s convertData -p 'test_scifi_plane_clustering.py'`: 11 passed.
- `python3 -m unittest discover -s convertData -p 'test_unified_shower_features.py'`: 13 passed.
- `python3 feature_dev/tests/dataset_integration.py`: all 10 checks passed.
- `python3 feature_dev/tests/integration.py`: all 10 checks passed.
- `bash -n run_feature_dev.sh feature_dev/run_export.sh`: passed.
- `git diff --check`: passed.
- `./run_feature_dev.sh --dataset all --sample small --algorithm gap_clusters --run source-preview --dry-run --output-root /tmp/zhibin/feature-source-preview-20261116`: all three preparation DAGs passed; `test ! -e /tmp/zhibin/feature-source-preview-20261116` passed.
- Actual detector command and exact temporary registry are recorded in the preceding milestone and `feature_dev/TEST_RESULTS.md`. All three reports and index completed; identical rerun returned three `Reusing validated` messages and three `Nothing to be done` analysis DAGs. Six source parity receipts each recorded 2 events and 182 scalars. Report sizes: neutrino 575912 bytes, testbeam 733676 bytes, real-data 601766 bytes.
- Optional muon default preview and focused canary rejected missing inputs before exporting. Read-only inspection found 0/15 rows with both digi/geometry files present. No alternative physics input was substituted and no shared catalogue was modified.

Evidence logs: `/tmp/zhibin/feature-unit-20261116.log`,
`feature-clustering-20261116.log`, `feature-unified-20261116.log`,
`feature-dataset-integration-20261116.log`, `feature-integration-20261116.log`,
`feature-source-preview-20261116.log`, `feature-muon-preview-20261116.log`
(all in `/tmp/zhibin/`); canary controller logs are
`/tmp/zhibin/feature-auto-canary-20261116/all-run.log` and `reuse.log`.
Reports are under `/tmp/zhibin/feature-auto-canary-20261116/all-output/` at
`<dataset>/canary-report/plot/report.html`; combined index is
`all/canary-report/index.html`. Per-source logs/ROOT/JSONL/validation receipts
remain in `.samples/<dataset>/<signature>/`. These temporary artifacts may
not survive host changes; the tracked test report records the verified results.

No scheduler submissions, job IDs or scheduler logs. Status command remains
`condor_q -submitter zhibin -af ClusterId ProcId JobStatus Iwd Cmd`; it returned
exit 0/no rows at final verification. The single Next action is not started.

Handoff command, invoked read-only from this worktree in LCG:
`python3 /afs/cern.ch/work/z/zhibin/snd-ml/docs/tasks/manage_task.py --check-handoff shower-features`.

Final handoff validation: PASS (exit 0). Final whitespace check: PASS (exit 0).

### 2026-11-16 — Standard small-sample validation authorized

User requested testing the implementation here. Verified worktree/branch and
clean Git; setup/check and LCG analysis imports passed. The installed personal
Snakemake 9.17.2 has no cluster-generic executor plugin. The existing HTCondor
profile writes logs into the integration checkout, so it is not used here.
Instead, submit three bounded HTCondor controllers that each run the unchanged
Snakemake-backed CLI for mc-neutrino, testbeam or real-data, then repeat it and
assert export ROOT mtimes are unchanged. No environment installation/change.

Implementation: `daf2aff43f19ba5c7595cc7c3d11e95d4956ce50` (HEAD checkpoint
`20858c3`). Validation helpers/artifacts are ignored under this worktree's
`feature_dev/output/standard-20261116/`. Launch command:
`env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 feature_dev/output/standard-20261116/submit.py`.
Each worker runs `./run_feature_dev.sh --dataset DATASET --sample small
--algorithm gap_clusters --run standard-test-20261116 --output-root
/afs/cern.ch/work/z/zhibin/worktrees/snd-ml-shower-features/feature_dev/output/standard-20261116/results` twice.
Limits: 1 CPU/3 GB RAM/2 hours per controller; 8/45/4 bounded source exports.
Expected output: `results/DATASET/standard-test-20261116/plot/report.html` and
`results/DATASET-test-result.json`, with all standard required groups enabled.
Scheduler IDs will be recorded immediately after submission. Logs:
`feature_dev/output/standard-20261116/DATASET.{out,err,condor.log}`; status:
`condor_q -submitter zhibin -af ClusterId ProcId JobStatus HoldReason`.

Submitted at 2026-11-16T19:41:42+01:00: mc-neutrino `16585787.0`,
testbeam `16585788.0`, real-data `16585789.0`. Submission metadata saved in
`feature_dev/output/standard-20261116/jobs.json`. Exact status command:
`condor_q 16585787 16585788 16585789 -af ClusterId ProcId JobStatus HoldReason`.

First batch attempt exited before source preparation: LCG activation overwrote
the test harness's generic Bash `dataset` variable with `G4CHANNELING`.
The product CLI correctly rejected that invalid argument. Fixed the ignored
validation harness to use `validation_dataset`; product code unchanged. Saved
first-attempt logs and IDs as `*.attempt1.{out,err}` and `jobs-attempt1.json`.
Retrying the same three standard workflows with the corrected harness.

Retry job IDs: mc-neutrino `16585791.0`, testbeam `16585792.0`, real-data
`16585793.0`. Current status command:
`condor_q 16585791 16585792 16585793 -af ClusterId ProcId JobStatus HoldReason`.

### 2026-11-16T19:54:00+01:00 — Two standard dataset tests passed

Neutrino job `16585791.0` completed: 8 source exports passed parity; assembled
633 events (CC_nue 180, CC_numu 298, NC_nue 53, NC_numu 102), generated a
4,818,590-byte report, and repeated the command without changing export ROOT
mtimes. Collision-data job `16585793.0` completed: 4 source exports passed;
100 no-veto + 100 veto-10% events, 673,407-byte report, unchanged export mtimes
on rerun. Machine-readable evidence is in
`feature_dev/output/standard-20261116/results/{mc-neutrino,real-data}-test-result.json`.
Testbeam `16585792.0` continues; 15/45 source receipts validated at this check.

### 2026-11-16T20:11:00+01:00 — Default testbeam size failure found

Testbeam controller `16585792.0` exited 1 after all 45 source exports passed
parity. Assembly rejected the combined ~542 MiB of JSONL at the 256 MiB guard.
No sample/report was published. Fix direction: automatic capped preparation
processes one guarded source at a time, retaining only deterministic per-group
candidates; preserve the guard on the final sample and on manual/full inputs.
Reduce the default testbeam retained cap to 25 per group/geometry. Preserve the
45 validated exports for testing this assembly-only fix after verifying source
plans and converter code hashes are unchanged. No detector physics changes.

Bounded fix implemented in `feature_dev/datasets.py` and automatic assembly:
trim deterministic candidates after each source, enforce per-source/retained/
final JSONL byte guards, preserve aggregate guard for manual/full preparation.
Testbeam default retained cap is now 25 per group/geometry. All 55 development
unit tests passed, including four new aggregate-size, deterministic-equivalence,
full-mode rejection and incomplete-output regression checks.

For validation only, reused previously validated source-export directories under
new cache signatures after checking exact job and catalogue fingerprints and
verifying all export receipts. The only changed preparation code hashes are
`datasets.py` and `prepare.py`; converter code and invocation are unchanged.
Audit: `feature_dev/output/standard-20261116/assembly-reuse-audits.json`.
This is a recorded test-artifact reuse operation, not a general cache migration
feature. Each new cache has its own `reuse-audit.json`. Detector ROOT/JSONL
products were not edited. Retry uses run name `standard-test-fixed-20261116`;
old reports/logs preserved as described above. Standard batch controllers will
re-run assembly, full analysis and cache reuse on all three datasets.

Corrected standard test jobs: neutrino `16585806.0`, testbeam `16585807.0`,
collision data `16585808.0`. Status:
`condor_q 16585806 16585807 16585808 -af ClusterId ProcId JobStatus HoldReason`.

### 2026-11-16T20:23:47+01:00 — Standard EOS tests complete; bounded assembly fixed

Verified `pwd` and `git branch --show-current`: the named worktree and
`task/shower-features`. Implementation commit: `b2bbd1b018383808f74c5b4b92adb8f040757582` (separate from this
checkpoint). Changed implementation/docs: `feature_dev/datasets.py`,
`feature_dev/prepare.py`, `feature_dev/datasets.yaml`,
`feature_dev/tests/test_datasets.py`, `README_SHOWER_FEATURES.md`,
`feature_dev/README.md`, `feature_dev/TEST_RESULTS.md`. This checkpoint changes
only `docs/tasks/active/shower-features.md`; linked historical records preserved.

All corrected HTCondor controllers (16585806.0, 16585807.0, 16585808.0) exited 0;
`condor_q 16585806 16585807 16585808 -af ClusterId JobStatus` returned no jobs.
The 57 exports were parity-qualified in the original test; the assembly-only
fix reused them after verifying identical source jobs/catalogue fingerprints,
unchanged converter hashes and all receipts. Audit:
`feature_dev/output/standard-20261116/assembly-reuse-audits.json`.

Retained samples: neutrino 633 events / 92,262,386 bytes (CC_nue180,
CC_numu298, NC_nue53, NC_numu102); testbeam 625 / 78,175,626 bytes (25 events
in each of 25 groups); collision data 200 / 2,917,300 bytes (100/group).
Every report exists and each identical rerun preserved export ROOT mtimes.
Commands/results: 55 development unit tests PASS (`fix-unit.log`); dataset
integration 10 checks PASS (`fix-dataset-integration.log`); shell syntax PASS;
`git diff --check` PASS. Both logs are under the validation directory.

Combined command (also passed with `--dry-run`):
`./run_feature_dev.sh --dataset all --sample small --algorithm gap_clusters --run standard-test-fixed-20261116 --output-root "$PWD/feature_dev/output/standard-20261116/results"`.
All three samples reused and all three analysis DAGs reported nothing to do.
Combined index and report paths are in Current state; command logs are
`fixed-all-dry-run.log` and `fixed-all-reuse.log`. Summary:
`fixed-summary.json`; per-dataset assertions `results/<dataset>-test-result.json`.
Runtime: LCG107 Python3.11.9 analysis, configured Snakemake9.17.2,
existing SNDSW converter stack. Controllers run Snakemake locally within
HTCondor; optional profile forwarding itself remains untested. No production
jobs remain and no next action was started. Coworker permissions, optional
muon sources, full campaigns and physics acceptance remain unqualified.

Main launcher check:
`python3 /afs/cern.ch/work/z/zhibin/snd-ml/docs/tasks/manage_task.py --check-handoff shower-features`
returned `Handoff shower-features: PASS`; evidence:
`feature_dev/output/standard-20261116/handoff-check.log`. The main checkout was
read only. Final task-only checkpoint follows implementation `b2bbd1b`.

### 2026-11-16T20:33:14+01:00 — Annotated plugin interface example

Implementation commit `71cab7be2b6597a50b24e348cfa977092625c60e` adds inline hit/cluster field descriptions,
units, optional-field handling, member lookup and feature/schema guidance to
`feature_dev/algorithms/gap_clusters.py`. Updated `feature_dev/README.md` with
a data-reference table and linked it from `README_SHOWER_FEATURES.md`.
Verified definitions against `SelectedHitWriter`, converter geometry export and
`scifi_plane_clustering._make_cluster`/`cluster_scifi_hits`. Coordinates are
geometry endpoint A in cm, not reconstructed space points. Timing conventions
remain converter-dependent. Cluster member identity requires station, view and
channel, not channel alone. No new feature or physics definition was introduced.

Validation under LCG107/Python3.11.9 with isolated user site: runtime preflight
passed; `python3 -m unittest discover -s feature_dev/tests` passed 55 tests
(log `feature_dev/output/standard-20261116/annotated-example-unit.log`). AST
comparison against the previous committed plugin passed exactly after removing
the module docstring. `git diff --check` passed. Existing EOS reports were not
regenerated for this documentation-only change; their numerical logic remains
unchanged. Source hashing means future runs need a new run name. No jobs were
submitted and the single coworker-access next action was not started.

Main launcher read-only command
`python3 /afs/cern.ch/work/z/zhibin/snd-ml/docs/tasks/manage_task.py --check-handoff shower-features`
returned `Handoff shower-features: PASS`. Documentation implementation is
`71cab7b`; this separate task-only checkpoint records it.

### 2026-11-16T20:39:50+01:00 — Concise API reference and runnable examples

Implementation `87b3ff61f7eb44c534aef6f96e4dcbf4998971e1` changes only `feature_dev/algorithms/gap_clusters.py`
and `feature_dev/README.md`: replace long inline commentary with NumPy-style
Parameters/Returns/Examples sections; show concrete clusters and expected 0.5
fragmentation; move detailed fields to compact tables and retain coordinate
member lookup. No algorithm or schema change.

Verified pwd and branch: named shower-features worktree, task/shower-features.
LCG107 Python3.11.9 preflight passed. `doctest.testmod(gap_clusters)` passed
all 7 statements. AST comparison against prior committed plugin, stripping
module/function docstrings, passed; `git diff --check` passed. Validation ran
in-process with stdout results; no new detector outputs or jobs. Existing
output paths and detector validation limits remain in Current state. No full
rerun needed for documentation-only changes. Single next action not started.

Main launcher `--check-handoff shower-features` returned
`Handoff shower-features: PASS` using the read-only main-checkout launcher.

### 2026-11-16T20:43:54+01:00 — Locate SciFi density implementations (read-only audit)

Verified pwd/branch and clean initial Git status in the authorized worktree.
Implementation checkpoint remains `87b3ff6` (no algorithm edits). Searches:
`rg -n -i 'density|scifi.*dens|dens.*scifi' convertData feature_dev snakemake/envs`,
targeted `sed` reads, and `readlink -f` of the configured SNDSW release.
`env_sndsw_nue.sh` selects latest-event_level_info_output-release, resolving to
`/afs/cern.ch/work/z/zhibin/public/SndBuild/sw/rhel9_x86-64/sndsw/master-local14`.

Local: `convertData/digi_2_features.py:1043` hitWeightDensity (inclusive +/-1 cm,
self excluded); `:1007` fill_mycode_density (rank by x+y, return min(x,y)).
Older duplicate: `convertData/digi_2_nueAnalysis.py:247`.
SNDSW Python: resolved release `analysis/analyses/snd_analysis_2024_0mu/sciFiTools.py:72`
getSumDensity, called at local converter line 1355. It uses strict distance <1 cm
and endpoint midpoint coordinates, whereas local hit records use endpoint A.
SNDSW C++ source: `/afs/cern.ch/work/z/zhibin/public/SndBuild/sndsw/analysis/tools/sndSciFiTools.cxx:635`
hitWeightComputation and :706 hitDensityPerStation use the inclusive sliding
window corresponding to the local helper. Source inspection only; no compiled
binary provenance or event-level density parity established. No algorithms,
external checkouts, outputs or jobs changed. Only this task checkpoint updated;
linked historical records and the single next action preserved.

Main launcher read-only `--check-handoff shower-features`: PASS.
`git diff --check`: PASS. No next action started.

### 2026-11-16T21:15:00+01:00 — Coworker SciFi density report

Report commit `5ea1dc67c385eb1bbc5f22b71905b2f5fe7ce100` adds `feature_dev/SCIFI_DENSITY.md` and links it from
`README_SHOWER_FEATURES.md` and `feature_dev/README.md`. Algorithm implementation
checkpoint remains `87b3ff6`; this report does not change calculation code.
The report covers source locations, station/view grouping, +/-1 cm neighbour
counts, directed-pair counting, station ranking, ROOT branch meanings, boundary
and coordinate differences, selected-input caveats and a runnable reference.

Verified pwd and branch in the authorized checkout. Targeted source reads
confirmed the C++ station wrapper uses midpoint coordinates and skips invalid
hits. Under LCG107/Python3.11.9 after runtime preflight, extracted/executed the
report's Python block: all five assertions passed (ordinary example, inclusive
boundary, strict boundary, empty input, singleton). Relative file links exist;
`git diff --check` passed. No detector jobs, new data outputs or event-level
parity tests were run. Document path above is the deliverable; runtime checks
printed to stdout. Historical links and the single next action preserved.

Main launcher's read-only `--check-handoff shower-features`: PASS.
No next action started; task-only checkpoint follows the report commit.

### 2026-11-16T21:23:05+01:00 — Commit/push request; destination approval blocked

Verified pwd, task/shower-features branch, clean Git status and existing commits
through `4a17a51` (report `5ea1dc6`). Upstream is origin/task/shower-features;
origin is `git@github.com:yang-zhibin/snd-ml.git`. Separate cern-gitlab remote
exists; no alternate destination was used.

Requested `git push origin HEAD:refs/heads/task/shower-features` followed by
remote verification. Tool execution was rejected before launch: automatic
approval review says the private worktree's commits would go to external GitHub,
the user did not specify that destination, and remote ownership was not
established. No push or remote verification executed. Explicit destination
approval is now the single next action. No code, data outputs or jobs changed.
Coworker message drafted in the response, not sent through Mattermost.

Main launcher read-only `--check-handoff shower-features`: PASS.
`git diff --check`: PASS. Push approval next action not started.

### 2026-11-16T21:25:41+01:00 — Explicit GitHub approval and successful push

User explicitly requested GitHub origin on task/shower-features. Verified pwd,
branch, clean Git status and origin URL `git@github.com:yang-zhibin/snd-ml.git`.
`git push origin HEAD:refs/heads/task/shower-features` succeeded:
`edc4068..fe87462 HEAD -> task/shower-features`.
`git ls-remote --heads origin refs/heads/task/shower-features` verified the
remote commit. Prior automatic-review blocker is resolved. This task-only
checkpoint records the result and will be pushed to the same approved branch.
Implementation remains `87b3ff6`, report `5ea1dc6`; no code or data changes,
new tests, outputs or jobs. Single next action restored to coworker access
verification and not started. Historical records preserved.

Main launcher read-only `--check-handoff shower-features`: PASS.
`git diff --check`: PASS.

### 2026-11-17T13:52:42+01:00 — svicenti source-path and access audit

Verified pwd/task/shower-features/clean initial Git state. Implementation remains
`87b3ff6`; no code changed. Traced datasets.yaml, sources.build_plan and
converter_arguments, run_export.sh, env_sndsw_nue.sh, cli.py output defaults.
LCG107/Python3.11.9 preflight on lxplus973 passed. Parsed all configured CSVs:
1866 neutrino rows, 475 testbeam, 22301 real-data and 15 optional muon rows.
Only digi_path/geo_path/cutflow_path are used as source-file inputs; existing
feature ROOT outputs in catalogue rows are not required.

AFS: fs listacl inspected all nine catalogue-path directories. All grant
system:anyuser l, so no additional parent lookup grants are needed. Three leaf
directories need svicenti read access, relative to
`/afs/cern.ch/work/z/zhibin/snd-ml-outputs/unified_shower_features_v1/metadata/`:
- `manifests` (neutrino, 2024 testbeam, optional muon catalogues)
- `testbeam_2023_h8_v2` (H8 catalogue)
- `real_data_distributions/unified_real_data_distributions_v1/source_manifests`
All have only administrator/owner full rights plus anyuser lookup; no svicenti
entry. getent passwd confirms svicenti UID182858. pts membership svicenti
returned permission denied; no effective-account access claim is made.

EOS: eos attr ls sampled first/last source parent per catalogue and each input
kind (full raw results saved). Experiment paths inspected grant
`eos-experiment-sndlhc-readers:rx` and writers:rwx, including:
- MonteCarlo/Neutrinos/Genie/2024 digi+geometry
- users/zhibin/MC_neutrino cutflows
- MonteCarlo/testbeam2024, convertedData/commissioning/testbeam_24 and
  testbeam_June2023_H8 digi+geometry
- users/zhibin/snd-ml/unified_shower_features_v1/selection_indices/testbeam_data_2023_h8
- convertedData/physics/2024 and users/zhibin/snd-ml/unified_shower_features_v1/selection_indices/real_data_2024
All those paths are under `/eos/experiment/sndlhc/`. Her EOS e-group membership
was not established. ACL sampling is not an exhaustive file-level audit.

Additional likely blocker: both 2024 testbeam catalogues reference
`/eos/user/z/zhibin/TestBeam/binary_full_v1/cutflows`. EOS-user attr ls shows
sys.acl `u:187895:rx,u:1066349:rx`, empty user.acl and sys.mask700; neither ID
is svicenti. This share needs targeted read access for testbeam. Do not replace
existing ACLs or open the entire personal EOS area. No EOS grants were applied.
Optional muon path samples include nonexistent directories, consistent with
previous missing-source limitation, not merely an access issue.

Runtime: inspected public/SndBuild ancestors, module directory/BASE module,
master-local14 root/lib/python and analysis package ancestors. All sampled AFS
ACLs grant anyuser rl. No new runtime grant identified; transitive imports and
symlink targets were not exhaustively tested as svicenti. LCG/SNDSW CVMFS paths
remain shared runtime requirements. cli.py chooses the invoking user's own
work output root; she needs no write access to zhibin's outputs or worktree.

Evidence: `feature_dev/output/access-audit-20261117/catalogue-paths.json`,
`afs-acls.json`, `eos-acl-samples.json`. Commands: fs listacl, pts membership,
getent passwd, eos attr ls/ls -ld and standard-library CSV inventory using
PyYAML config. No ROOT processing, batch jobs, source-data changes, ACL changes
or coworker login attempted. Only this tracked checkpoint changes.

Main launcher read-only `--check-handoff shower-features`: PASS.
`git diff --check`: PASS. Permission changes remain unstarted.

### 2026-11-17T14:06:05+01:00 — Authorized AFS catalogue grants applied

Verified pwd/branch and clean initial Git status in the authorized worktree.
User explicitly authorized the previously shown fs setacl command. Before ACLs
had only administrators/owner rlidwka and anyuser l. Ran successfully (exit 0):

```bash
metadata=/afs/cern.ch/work/z/zhibin/snd-ml-outputs/unified_shower_features_v1/metadata
fs setacl -dir "$metadata/manifests" "$metadata/testbeam_2023_h8_v2" "$metadata/real_data_distributions/unified_real_data_distributions_v1/source_manifests" -acl svicenti rl
```

Post-change fs listacl and assertions verified svicenti rl on all three targets
and preserved all existing entries. Grants permit reading files directly inside
those directories; no write/delete/admin rights added. No parent, child or EOS
ACLs changed. Evidence: `feature_dev/output/access-audit-20261117/granted-afs-acls.json`.
No code changes (implementation remains `87b3ff6`), processing jobs or data
outputs. Only tracked change is this task record. Verification ran with
LCG107/Python3.11.9 and runtime preflight. User-account end-to-end access remains
untested; no impersonation or next-action execution attempted. Historical
records preserved. Private EOS testbeam cutflows still require separate access.

Main launcher read-only `--check-handoff shower-features`: PASS.
`git diff --check`: PASS. Next action not started.

### 2026-11-17T14:22:24+01:00 — Recheck svicenti versus svicentini

User queried whether the username should be svicentini. Verified pwd/branch
and clean Git status. `getent passwd svicenti` returned Silvia Vicentini,
UID182858; `pts examine svicenti` confirmed AFS identity182858.
`getent passwd svicentini` returned no account and `pts examine svicentini`
reported user/group does not exist. All three target `fs listacl` results
still show svicenti rl and preserved previous entries. No ACL change made:
there is no verified replacement AFS identity. Coworker can confirm her login
with whoami on lxplus; effective access remains untested from her account.
No code changes, jobs or new outputs; implementation remains `87b3ff6`.
Only this checkpoint changed; historical records and single next action retained.

Main launcher read-only `--check-handoff shower-features`: PASS.
`git diff --check`: PASS. No next action started.

### 2026-11-17T15:34:16+01:00 — Reproduce and isolate LHCb Python contamination

Verified authorized pwd, task/shower-features branch, and initial dirty state:
only `feature_dev/run_export.sh` had a pre-existing isolation fix. Preserved and
validated that change without replacing it. Implementation commit
`11ce8a4639da6eb9e668e80c79fe4cab32cae417` includes the wrapper and updated
`feature_dev/README.md`, `feature_dev/TEST_RESULTS.md`. No env_sndsw_nue.sh,
shared installation, ACL or external checkout changes.

Read both Oct7 and June25 setUp.sh files: both capture sys.path from the first
python3 on PATH. Old wrapper removes LCG/miniconda3 paths but leaves LHCb.
Controlled LHCb3.12.11 PATH reproduced init_sys_streams/text_encoding failure
in the old wrapper. Clean-environment wrapper passes ROOT/SndlhcGeo imports
with pinned June25 Python3.9.25, system 3.9 stdlib and ROOT6.36.04. Additional
PYTHONHOME/PYTHONPATH plus stale setup marker probe also passed. Exit codes:
old wrapper 1; new wrapper 0; additional contaminated environment 0. Logs and
probe script paths are recorded in Current state. Shell syntax/diff checks PASS.

Tests ran sequentially on lxplus9111 under timeout and process resource limits;
no data conversion, dataset reads, jobs, installations or node-wide settings.
No attempt to execute under the coworker's identity. Fix committed locally;
not pushed this turn. Full detector parity and account-specific access remain
outside these import-only checks. Single next action not started.

Main launcher's read-only `--check-handoff shower-features`: PASS.
`git diff --check`: PASS. Separate task-only checkpoint records implementation.

### 2026-11-17T15:41:43+01:00 — Publish validated SNDSW runtime fix

Verified authorized pwd, branch task/shower-features, clean Git status and
GitHub origin URL. User requested the push. Command
`git push origin HEAD:refs/heads/task/shower-features` succeeded,
`3d305cc..11f3d34`. `git ls-remote --heads origin refs/heads/task/shower-features`
confirmed `11f3d340df41c6241a89a459928747404163a775`, including implementation
`11ce8a4639da6eb9e668e80c79fe4cab32cae417`. This task-only checkpoint will be
pushed to the same approved branch. No implementation changes, new tests,
outputs or jobs; earlier bounded import evidence remains applicable. Single
coworker-account import-check next action preserved and not started.

Main launcher's read-only `--check-handoff shower-features`: PASS.
`git diff --check`: PASS.

### 2026-11-19T10:21:50+01:00 — Audit previous full-data workflow

Verified pwd, task/shower-features and clean Git status. Implementation remains
11ce8a4; no processing code changed. User reports coworker --sample small works;
--sample full remains deliberately blocked in the development runner.

Read `snakemake/rules/unified_shower_features.smk`: production rule at line608
runs one source per job, max_events=0, and named neutrino aggregate at line826
expands all catalogue sources. Current mc_neutrino.csv has 1866 source rows
(LCG Python csv count). `convertData/digi_2_features.py` reads selected entries
one by one with GetEntry, calculates features, and writes TTree Fill.
`snakemake/metadata/configs/unified_shower_features_v1.yaml` only enables
within-file sharding for mc_muon_up and testbeam_data_2024, above 50000 input
events; shard sizes 50000 and 10000 selected entries respectively. Ranges are
[start,stop), with receipt coverage validation and optional merge/keep-shards.

`snakemake/run_remaining_unified_shower_features_htcondor.sh` selects missing
validated targets and uses HTCondor with default 20 concurrent jobs. Profile
and output paths are owner-specific; no launch/dry-run performed.
`evaluation_region_partitions/unified_feature_distributions.py:398` builds
TChain/RDataFrame over feature ROOT files and Histo1D, instead of collecting
all hits in Python. In contrast `feature_dev/engine.py:54` loads entire JSONL
sample into a list, explaining its development memory guard. Production rules
also retain older environment cleanup, so the new isolated export wrapper must
be reused/adapted when connecting full plugin processing. No full-run candidate
plugin adapter exists in the inspected converter.

Commands: targeted rg/sed source reads, catalogue csv count, runtime preflight;
all inspection completed. No new result files, detector runs, jobs or tests.
Only this checkpoint changes; preserve all linked historical records. The next
integration action is recorded but not started. Earlier advice is refined:
MC neutrino already partitions naturally by source file; a new within-file
sharding system is not a prerequisite for every source.

Main launcher read-only `--check-handoff shower-features`: PASS.
`git diff --check`: PASS. Next integration action not started.

### 2026-11-19T10:27:52+01:00 — Verify current distribution normalization

Verified pwd/branch and clean initial Git status. Source reads:
`feature_dev/engine.py:150` histograms and report text, `feature_dev/README.md`
normalization section, production distribution plot scaling. Current development
curves independently divide bin counts by their in-range sum, per algorithm /
source group / geometry. Missing sentinels excluded; underflow/overflow tracked
separately; uppermost edge included by numpy.histogram. Empty in-range curves
remain zero. No bin-width, luminosity, cross-section or veto-10% yield scaling.
Production code separately supports raw counts, unit-area bin fractions or
probability-density mode, and configured exposure scaling. This is source
inspection, not a new histogram run. No code, outputs or jobs changed;
implementation remains 11ce8a4. Single next integration action preserved and
not started. Only this checkpoint changed; historical records preserved.

Main launcher read-only `--check-handoff shower-features`: PASS.
`git diff --check`: PASS.

### 2026-11-19T10:33:44+01:00 — Trace luminosity storage and yield normalization

Verified pwd/task branch and clean initial Git status. No implementation edits;
checkpoint remains 11ce8a4. Read-only `git show`/`git grep` of task/em-shower
at 7ec4dfc594a390f3bcb8b56f8f4d7b6853b260d6; no checkout switch/edits.

Current branch: `snakemake/metadata/update_path_file.py:97` allocates recorded
run lumi to source files proportional to n_event; :317 assigns 2024 neutrino
15 fb^-1/file. Manifests preserve lumi_per_file and exposure_kind. LCG107
Python3.11 csv read confirms 976 ve files / 14640 fb^-1 and 890 vm / 13350 fb^-1
in current full catalogue (not proof all feature outputs validated).
`evaluation_region_partitions/unified_feature_distributions.py:328` deduplicates
source_uid then sums lumi_per_file; group source_subfolders applied first.
:152 scales common_exposure_19fb by target/source exposure; config target19.
Raw histogram ROOT stores sample_exposure TParameter<double> and exposure_kind
TNamed (:464); plotting summary CSV records exposure and scale. Converter itself
does not embed a lumi field in inspected output-writing code.

Real-data profile manifest builder :138 deliberately sets lumi_per_file=0,
exposure_kind=event_count_only, preserving original source_lumi_per_file.
Verified existing no-veto11151/veto11150 manifest rows: all active lumi0;
probabilities1/0.1 and weights1/10 respectively. Histogram code uses unweighted
Histo1D and does not apply those manifest weights. Real-data plot config offers
unit_area only. For yield integration preserve complete parent exposure,
including zero-selected sources; do not infer luminosity from retained counts.

Other branch: build_region_v2_inspection_input.py defines inspection_event_weight
= target/source lumi before event filtering and writes it to sndData. ROOT
TParameter<double> fields inspection_source_luminosity_fb,
inspection_target_luminosity_fb, inspection_normalization_weight are embedded;
audit/manifest CSV retains the same information. Target lumi is derived from
selected inclusive-data metadata and checked against configured expected_fb.

No detector reads, new result artifacts, batch jobs, package changes or numeric
physics validation. Only checkpoint changed. User normalization requirement
recorded; next integration action not started. Historical links preserved.

Main launcher read-only `--check-handoff shower-features`: PASS.
`git diff --check`: PASS. Next integration action not started.

### 2026-11-19T10:37:37+01:00 — ABCD normalization source audit

Read task/abcd-bkg-estimation at 8d381ad46c9bf75cfeb0c3877d2ff18dbee98656
with git show/grep; no checkout switch or external edits. Target normalization
files in its worktree have no uncommitted changes. Current worktree/branch and
clean initial status verified. No processing-code changes; checkpoint11ce8a4.

ABCD make_abcd_density_mc_hist.py source_luminosity (:185) sums complete source
metadata lumi_per_file, validates expected totals; build(:310) uses target data
exposure/source MC luminosity. Config abcd_density_neutrino_mc_v1.yaml sets
ve14640, vm13350; CC and NC of each flavour share that denominator. No-veto
regions target19.780680927948, veto regions1.960319252235 fb^-1. Raw histogram
is cloned and Scale(weight) applied; sumw2 plus weighted closure retained.
ROOT metadata and summary CSV store source_mc_luminosity, target_data_exposure,
normalization_weight, raw_events, sum_weights, sum_weights_squared. Data builder
checks summed catalogue lumi_per_partition against frozen region exposure and
uses observed counts. Safe-tight/rejection code confirms data weight1.

For integration: use parent-source exposure, retain region data exposure,
fill unweighted data and luminosity-scaled MC, preserve raw/weighted/sumw2 and
provenance. No blanket veto x10 under the ABCD effective-exposure convention;
if explicitly scaling both data and MC to a common target, data scale is
Ltarget/Leffective and MC scale Ltarget/LMC. Do not also apply sampling factor
already absorbed in effective exposure. These ABCD exposures are not assumed
to describe shower branch's different saved 10% selection. Testbeam remains
shape-only per user. Code inspection only, no new ROOT/data runs, output
artifacts or jobs; single integration next action preserved, not started.

Main launcher read-only `--check-handoff shower-features`: PASS.
`git diff --check`: PASS. No next action started.

### 2026-11-19T10:54:34+01:00 — Audited prepared-sample yield normalization

Implementation: `5ea499c9c5345467d33e94ba1c00220486704256` (existing code commit,
not this record). Verified pwd and branch; starting checkout was clean. Only this
worktree was edited. No push, EOS conversion, full processing or batch submission.

Changed implementation files: feature_dev/exposure.py, cli.py, engine.py,
datasets.py, datasets.yaml, sources.py; evaluation_region_partitions/normalization.py
and unified_feature_distributions.py. Tests: feature_dev/tests/test_exposure.py
and normalization_integration.py. Docs: feature_dev/NORMALIZATION.md, README.md,
TEST_RESULTS.md and README_SHOWER_FEATURES.md. This checkpoint updates only the
task record after the implementation commit.

Validation environment: source snakemake/envs/env_lcg.sh with nounset disabled,
then strict shell; PYTHONNOUSERSITE=1 and PYTHONDONTWRITEBYTECODE=1. Preflight
recorded lxplus9120, expected worktree, LCG107 python3 path, Python3.11.9,
NumPy1.26.4/uproot5.3.11 imports. Commands/results:

- `python3 -m unittest discover -s feature_dev/tests -p 'test_*.py'`: 70 passed.
- `python3 -m unittest discover -s evaluation_region_partitions -p 'test_unified_feature_distributions*.py'`: 11 passed, including tiny ROOT fixtures.
- `python3 feature_dev/tests/normalization_integration.py feature_dev/output/normalization-20261119/verified-integration`: passed both full prepared shape/yield DAGs and cache/error/report assertions.
- `python3 feature_dev/tests/integration.py`: 10 checks passed; FEATURE_DEV_SNAKEMAKE selected the existing shower-snakemake-9.17.2-lcg107 environment.
- `git diff --check`: passed.

Evidence and output paths are listed in Current state and TEST_RESULTS.md.
The new ABCD fixture initially had an incorrect test denominator (14630); corrected
the fixture to 14635+5=14640 and reran all 70 unit tests successfully. No algorithm
fix was needed. Runtime software checks do not establish EOS parent completeness,
external data coverage, luminosity systematics or campaign physics acceptance.
The next action remains unstarted.

Main-launcher handoff validation:
`python3 /afs/cern.ch/work/z/zhibin/snd-ml/docs/tasks/manage_task.py --check-handoff shower-features`
returned `Handoff shower-features: PASS`; log:
`feature_dev/output/normalization-20261119/handoff.log`. Final diff check passed.

### 2026-11-19T11:00:12+01:00 — Luminosity storage clarification

Verified pwd, task/shower-features branch and clean initial checkout. Implementation
remains 5ea499c9c5345467d33e94ba1c00220486704256. Read-only `rg`, `sed`, and
`head -2` inspections confirmed mc_neutrino.csv carries lumi_per_file=15.0 in its
first row, plus source_metadata_file pointing to MC_neutrino_2024_ve_metadata.csv.
The real-data no-veto catalogue preserves source_lumi_per_file (first row
0.0016445188131982) while lumi_per_file=0 and exposure_kind=event_count_only.
update_path_file.py allocates run lumi proportional to original n_event.
Selected-hit writer has no per-event luminosity/weight field; new exposure audit
has source luminosity_fb and run manifest plan.exposure_audit/plan.normalization;
histograms.json stores per-curve scales/exposures. These are exposure and event
weights, not a luminosity to sum once per selected event. No new output products
or jobs; only this checkpoint changed. Existing logs/outputs and single Next
action remain valid; that action was not started.

Main launcher `--check-handoff shower-features`: PASS. `git diff --check`: PASS.

### 2026-11-19T11:01:36+01:00 — ROOT luminosity storage clarification

Read-only source inspection after verifying pwd, branch and clean Git status:
feature_dev/engine.py writes baseline/candidate feature trees without luminosity
metadata; exposure remains in JSON run/histogram records. The production
unified_feature_distributions.py writer stores sample_exposure as a ROOT
TParameter<double> and exposure_kind as TNamed. No source changes, output
regeneration or jobs. Implementation SHA, validation limits, output paths and
single Next action remain unchanged; no follow-up implementation started.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T11:22:49+01:00 — Published ROOT exposure metadata

Implementation: d9b330d81a04ca74eb9d359578b4eeb013bdf455 (existing code commit,
not this checkpoint). Only the authorized worktree/branch was edited. New files:
feature_dev/root_metadata.py and tests/test_root_metadata.py. Changed code:
feature_dev/engine.py, cli.py, Snakefile and tests/normalization_integration.py.
Updated docs: feature_dev/NORMALIZATION.md, README.md, TEST_RESULTS.md, and
README_SHOWER_FEATURES.md. Published <run>/features.root links to export/features.root;
internal calculate/features.root remains normalization-independent. ROOT stores
source/normalization trees, explicit validity flags, audit/checksum and provenance.
Source metadata includes empty and external reference sources. No per-event
luminosity duplication. Every copied feature value and identity was compared.

Verification: shell activated snakemake/envs/env_lcg.sh with nounset off before
strict mode, PYTHONNOUSERSITE=1/PYTHONDONTWRITEBYTECODE=1; preflight recorded
lxplus9120, expected pwd, LCG107 python3, Python3.11.9, uproot5.3.11/NumPy1.26.4.
Commands/results:

- python3 -m unittest discover -s feature_dev/tests -p 'test_*.py': 75 passed.
- python3 feature_dev/tests/normalization_integration.py feature_dev/output/root-exposure-20261119/integration: passed complete DAGs, metadata, exposure refresh/cache reuse, old export preservation and tamper rejection.
- FEATURE_DEV_SNAKEMAKE=/afs/cern.ch/work/z/zhibin/venvs/shower-snakemake-9.17.2-lcg107/bin/snakemake python3 feature_dev/tests/integration.py: all 10 checks passed.
- git diff --check: passed.

Logs and ROOT output paths are listed in Current state; the changed-exposure
fixture is intentionally corrupted for the negative test. No batch jobs, EOS
conversions or push. No actual parent exposure qualification; validation used
bounded artificial inputs. All local tests completed. Existing historical links
are preserved and the single Next action remains unstarted.

Main launcher `python3 /afs/cern.ch/work/z/zhibin/snd-ml/docs/tasks/manage_task.py --check-handoff shower-features`: PASS.
Evidence: feature_dev/output/root-exposure-20261119/handoff.log. Final diff check passed.

### 2026-11-19T12:05:32+01:00 — Review coworker GitHub push

Verified pwd, task/shower-features and clean initial Git state. `git fetch origin`
succeeded and discovered origin/task/silvia-shower-algorithm. Latest commit:
d8cd5d08b4da94a0b453749573ba10150da68f72, Silvia Vicentini,
2026-11-19T11:10:15+01:00, Add energy features and improved report plots. Earlier
feature commit 5c01ce4 adds my_features.py/schema; 22a3609 and merge d6408c5
record environment changes and adoption of the SNDSW fix. `git log`, `git diff`
and `git show` inspected these changes without switching branches or editing
other checkouts. Compared with origin/task/shower-features, changed files are
feature_dev/algorithms/my_features.py, schemas/my_features.yaml, engine.py, and
snakemake/envs/env_sndsw_nue.sh (comment only).

Features include leading QDC fraction and top-two vertical/horizontal cluster
density/fraction/station. Density uses ordered hit pairs within inclusive1cm.
Report adds candidate class overlays, neutrino energy and energy-density 2D plots.
Source-review concerns: energy joins use (runId,eventIndex), omitting eventId and
source_uid; geometry strata are merged; baseline curves are hidden; missing
coordinates are dropped, potentially reporting zero density rather than missing.
No new tests in her diff. These are source findings, not reproduced runtime failures.

Remote task/shower-features is still 4f37831; pre-checkpoint HEAD was ten local
commits ahead of it, and diverged 10-local/4-remote versus Silvia's branch. Local
normalization/export changes overlap engine.py and are not in her branch. No merge,
cherry-pick, push, EOS processing or jobs. Implementation checkpoint remains
d9b330d81a04ca74eb9d359578b4eeb013bdf455; previous output paths/tests unchanged.
Only this task record changed. Single Next action preserved and not started.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T12:10:31+01:00 — Coworker interface explanation

Verified pwd/task branch and clean initial Git status. Read feature_dev/README.md,
engine.py evaluate/validate_values, and algorithms/gap_clusters.py. Interface is
per-event cluster_hits(hits, parameters), calculate_features(hits, clusters,
parameters), optional validate_algorithm; exact schema keys and finite Python
int/float outputs, read-only selected hits, optional cm/ns coordinates. Plugin
receives no labels, truth/energy, identity, geometry metadata or luminosity.
Existing cluster layout exposes planes and orientation-ranked clusters; ranking
is descending QDC. Runner owns dataset selection, baseline comparison, validation,
normalization and outputs. Silvia's plugin/schema are on her remote branch and
local exposure/ROOT publication additions remain unpublished. No source changes,
tests, jobs or new artifacts; implementation SHA, output paths and validation
limits remain unchanged. Next action retained and not started. Only task record
updated for continuity.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T12:14:35+01:00 — Whole-branch workflow explanation

Verified pwd/task branch and clean initial Git status. Read README_SHOWER_FEATURES.md,
docs/project/OVERVIEW.md, feature_dev/PrepareSnakefile, prepare.py and Snakefile.
Confirmed two distinct flows: existing production conversion/validation/histogram
bundles and bounded plugin development. Development resolves EOS catalogues, exports
selected hits in SNDSW, checks identities/baseline parity in LCG, assembles a fixed
sample, calculates baseline/candidate, validates, publishes exposure-bearing ROOT
and creates histograms/report. Cached exports and feature calculations are reused
when their inputs permit it. Production still uses its baseline converter; arbitrary
plugin promotion and automatic full-plugin campaigns are not implemented. Latest
local normalization/ROOT metadata additions remain unpublished; Silvia branch is
not merged. Read-only source explanation only: no implementation changes, new
validation jobs, tests or outputs; prior SHA/limits/output paths remain authoritative.
Single Next action preserved and not started. Only this checkpoint changed.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T12:31:06+01:00 — Add setup to collaborator workflow explanation

Verified pwd/task branch and clean initial status. Read setup and plugin instructions
in README_SHOWER_FEATURES.md and feature_dev/README.md. Confirmed Bash/lxplus
setup via unset FEATURE_DEV_PYTHON FEATURE_DEV_SNAKEMAKE then run_feature_dev.sh
setup; setup installs/configures the coworker's own Snakemake environment.
Synthetic smoke command requires no physics data; real dataset commands resolve
existing catalogues and require account access to inputs and SNDSW. Explanation
combines setup, two-file plugin/schema contract, hit units, dataset execution,
validation/caching/outputs, and contribution workflow. Distinguishes local
unpublished exposure/ROOT updates from her current branch. No setup command
executed, no package installs, source edits, tests, jobs or output artifacts.
Implementation SHA, validation limits, existing outputs and single Next action
remain unchanged; that follow-up was not started. Only this task record changed.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T12:35:15+01:00 — Locate production feature calculation

Verified pwd/task branch and clean initial status. Read-only rg/sed/git-file
inspection traced unified_shower_features.smk rule unified_shower_feature_v1
(line608) to convertData/digi_2_features.py (MC_muon compatibility wrapper delegates
to same converter). main calls process_hits (definition1222), then new_tree.Fill
(line1858) writes sndData. Cluster wrapper fill_scifi_cluster_features (478) calls
scifi_plane_clustering.cluster_feature_payload (227), which calls cluster_scifi_hits
(117) and payload_from_analysis (230). Other production features are computed
inside process_hits via count/QDC, position, topology, time and density helpers;
external getSumDensity called at1355, local hitWeightDensity/fill_mycode_density
are separate functions. feature_dev/algorithms/baseline.py uses the same cluster
core; arbitrary coworker plugins are not invoked by the production converter.
No source edits, tests, processing jobs or new artifacts; implementation SHA,
validation limits, outputs and single Next action unchanged/unstarted. Only
this continuity record was updated.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T13:26:43+01:00 — Coworker production execution/access/output assessment

Verified pwd/task branch and clean initial status. Read unified_shower_features.smk
and unified_shower_features_v1.yaml: production feature root is hard-coded under
/eos/experiment/sndlhc/users/zhibin/snd-ml/unified_shower_features_v1/features;
config consistency checks enforce it. Metadata/local-smoke/shard paths are also
Zhibin-owned. Rules rebuild manifests from original metadata and use an older
SNDSW shell setup, not the validated clean development export wrapper. Thus a
new plugin CLI is only proposed, not usable by Silvia yet.

Live permission checks: getent confirms svicenti UID182858; fs listacl confirms
svicenti rl on all three shared catalogue directories; public/SndBuild grants
anyuser rl; /afs/cern.ch/work/s/svicenti exists and grants owner rlidwka.
`eos root://eosuser.cern.ch attr ls /eos/user/z/zhibin/TestBeam/binary_full_v1/cutflows`
still shows sys.acl u:187895:rx,u:1066349:rx, user.acl empty, mask700; no explicit
svicenti grant. This is not an effective-account access test. Experiment EOS
reader membership and all input dependencies must be checked from her account.
Proposed outputs: per-user campaign directory, small outputs/logs/reports in her
AFS work; full ROOT products in an explicitly selected writable EOS directory.
No write access to Zhibin's outputs should be required by the new design.

No files outside this checkout edited, ACL changes, source edits, setup, tests,
conversion or batch submission. No output products generated; implementation
remains d9b330d81a04ca74eb9d359578b4eeb013bdf455. Existing validation and output
paths retained. Next action updated to user's production-plugin direction and
not started. Only this task record changed.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T13:29:01+01:00 — Production-plugin implementation plan

Verified pwd/task branch and clean initial Git status. Read converter branch
creation/event loop, validate_unified_shower_feature_file.py, source CLI builder,
unified production rules and the clean feature_dev/run_export.sh wrapper. User
requests a plan only; no plugin implementation, conversion, tests or jobs started.

Planned sequence:
1. Separate feature_plugins/silvia folder containing algorithm/schema/tests.
Preserve cluster_hits(hits,parameters), calculate_features(hits,clusters,parameters)
and optional validator. Loader supplies standardized copied selected hits with
x_cm/y_cm/z_cm/time_ns and tracks helper imports. Resolve YAML in launcher to
JSON for SNDSW, without importing the LCG development engine into the converter.
Explicit export mapping/prefix prevents existing baseline keys returned by her
plugin (including overlapping station fields) from overwriting production.
2. Add converter plugin arguments, load once/create typed branches before event
loop, initialize sentinel buffers every event, run on final selected SciFi hits
inside process_hits, fill extra outputs before sndData.Fill. Preserve no-plugin
behavior and original branch values; extend MC_muon compatibility arguments.
3. Extend validator/shard merger for extra schema, finite values, identity,
plugin source/config/schema hashes, and consistent metadata across shards.
Embed source exposure and plugin provenance in production ROOT using the
existing metadata conventions, including unknown validity for capped samples;
merge exposure per source without double counting. Retain zero-selected sources
in campaign coverage and refuse yields without a complete validated audit.
4. Add one production launcher with dataset/plugin/small-full/run/output/profile
options and named Snakemake targets; parameterize manifest, feature, shard, log
and plot roots instead of hard-coded Zhibin roots. Read frozen shared input
catalogues, create own campaign snapshot, hash plugin/schema/helpers/config,
reuse the clean runtime wrapper, record commands/job IDs/logs. Small=bounded
local production test; full=per-source/sharded HTCondor production. Keep old
development entry point until parity and migration are validated.
5. Extend existing distribution configuration to plugin outputs; use energy
already in sndData instead of unsafe external joins. Preserve source/geometry
strata, use shapes for capped/testbeam samples and audited luminosity yields
for eligible full MC/data.
6. Add per-account preflight for catalogue/digi/geometry/cutflow/runtime/output
and batch credentials. Existing catalogue grants confirmed, private testbeam
cutflow and experiment EOS effective access remain unresolved; no ACL edits.
Validate synthetic fixtures first, then one bounded real source in the matching
environment, and only subsequently qualify batch execution. No full campaign
as part of initial implementation validation.

Acceptance: inherited baseline returns cannot replace production branches;
plugin results match old interface for identical hits/parameters; original
identity/order and baseline values unchanged; missing coordinate behavior is
explicit (sentinel/error, not false zero); ROOT branches/provenance/exposure
round-trip; deterministic reruns and config invalidation; shard metadata/exposure
deduplication; small local dry-run and full batch dry-run; output isolation and
clear missing-input failures. Final account access qualification requires Silvia
to run preflight with her credentials. Proposed CLI/paths are not available yet.

Only task record changed. Implementation SHA remains
d9b330d81a04ca74eb9d359578b4eeb013bdf455; prior validation limits/output paths
retained. Single Next action updated to first planned milestone, not executed.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T13:51:55+01:00 — Production plugin implementation and bounded validation

Implementation commit: `799e23d0c082f441aea8565ddc228e2462042fe3` (created before
this checkpoint). Verified worktree/branch; only authorized checkout edited.
Changed files: new convertData/feature_plugin.py; converter and muon wrapper;
production validator and shard merger; feature_dev/exposure.py; new
feature_plugins/ (Silvia implementation/schema/interface guide),
feature_production/ (planner, worker, distributions, Snakefile, tests and guide),
run_shower_features.sh; README_SHOWER_FEATURES.md; feature_dev README,
NORMALIZATION and TEST_RESULTS. Full exact list: `git show --stat 799e23d`.

Commands/results (LCG activation in same shell, user site/bytecode disabled):

- `python3 -m unittest discover -s feature_production/tests -p 'test_*.py'`: 20 passed.
- `python3 -m unittest discover -s feature_dev/tests -p 'test_*.py'`: 75 passed.
- `python3 -m unittest discover -s convertData -p 'test_unified_shower_features.py'`: 13 passed.
- `python3 -m unittest discover -s convertData -p 'test_validate_unified_shower_feature_shards.py'`: 3 passed.
- `./run_shower_features.sh --dataset mc-neutrino --plugin silvia --sample small --files-per-group 1 --events-per-file 2 --run smoke --output-root "$PWD/feature_dev/output/production-plugin-20261119/results"`: passed conversion, validation and report. Identical repeat: nothing to do. Final wrapper-only change forwards setup arguments; checked with setup --check, no physics calculation changed afterward.
- `./run_shower_features.sh --dataset mc-neutrino --plugin silvia --sample full --normalization shape --run full-plan --dry-run --output-root "$PWD/feature_dev/output/production-plugin-20261119/results"`: 1866 per-source jobs planned, no execution/products.
- Original coworker calculation on same four exported events: all 13 outputs match. No-plugin source0 conversion: all 438 original branches and two entry identities match (parity.json).
- `./run_shower_features.sh setup --check`: passed, existing private Snakemake healthy; no installation.
- `bash -n run_shower_features.sh`, `git diff --check`: passed.
- `condor_q -submitter zhibin -af ClusterId ProcId JobStatus Iwd Cmd`: exit1, Collector has no record of schedd/submitter. No submitted task job IDs. Use this command to refresh scheduler evidence; global queue state unverified.

Outputs/logs and validation limits are replaced in Current state above, with
full evidence also in feature_dev/TEST_RESULTS.md. No full campaign started.
Main launcher handoff check is run after this record update; result recorded below.

Main launcher `--check-handoff shower-features`: PASS (exit0).
`git diff --check`: PASS. Single Next action remains unstarted.

### 2026-11-19T14:26:27+01:00 — PDF production report

Implementation commit `864b937251f30a86645173b1285f7cc287f76ee8` predates this
record. Changed feature_production/distributions.py (PdfPages renderer), cli.py
(printed PDF path), README.md (output instructions), feature_dev/TEST_RESULTS.md.
Only authorized worktree on task/shower-features edited. Starting Git clean.

Validation: LCG activation and preflight in same shell, user-site/bytecode
excluded. Called distributions.render with the existing smoke histograms.json
and plan.json, output feature_dev/output/production-pdf-20261119/. No old run
modified. `pdfinfo .../report.pdf`: 61 pages, matching expected count 61;
`pdftoppm -f 2 -singlefile -scale-to 1200 -png .../report.pdf .../page2`:
passed, page visually inspected. `python3 -m unittest discover -s
feature_production/tests -p 'test_*.py'`: 20 passed, unit.log in evidence directory.
`git diff --check`: passed. No new physics validation or HTCondor qualification;
previous limitations retained. No job IDs; no submitted jobs. Single current
Next action remains account/batch qualification and was not started.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T14:35:52+01:00 — Small MC run in the default output directory

Existing implementation SHA remains `864b937251f30a86645173b1285f7cc287f76ee8`;
executed checkout HEAD `d369eac`. No implementation edits. Verified worktree,
branch and clean initial state. User authorized a small MC neutrino test.

Command: `./run_shower_features.sh --dataset mc-neutrino --plugin silvia --sample small --files-per-group 1 --events-per-file 2 --run mc-small-20261119-143325`.
Exit0, all four tasks completed at 14:34:50 local time. Two source jobs ran
sequentially locally; no batch job IDs. Default output (no output-root override):
`/afs/cern.ch/work/z/zhibin/snd-ml-outputs/shower-features/mc-neutrino/mc-small-20261119-143325`.
PDF: `plots/report.pdf`; ROOT files: `sources/{0,1}/features.root`;
commands/runtime/conversion/validation logs: `logs/source-{0,1}.log`.

LCG107 Python3.11.9 preflight on lxplus9102. Post-run uproot inspection and
verify_receipt: two entries and 13 plugin branches per source; identity and
plugin/exposure metadata present; validation_passed true; source and plot
checksums match. Baseline parity receipts record two events/182 scalars each.
`pdfinfo plots/report.pdf`: valid 61-page PDF; no HTML produced.
Controller log, verification JSON and PDF info saved in
`feature_dev/output/production-small-20261119/` (ignored evidence).
No full run, physical yield qualification, other dataset or coworker-account
execution. Existing limits retained. Single Next action remains unchanged and
unstarted. Only this task checkpoint changed in Git.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T14:38:37+01:00 — Plotting backend mismatch confirmed

User questioned the PDF style. Verified pwd/branch and clean Git; inspected
feature_production/Snakefile, distributions.py, existing unified distribution
rules/script and plot_comparison.py. New renderer directly uses Matplotlib
stairs and PdfPages. It does not call either existing ROOT plotting script.
Previous statements implying full plotting-backend reuse were inaccurate;
converter and exposure helper reuse do not imply renderer reuse. No code,
products or jobs changed. Implementation SHA remains 864b937251f30a86645173b1285f7cc287f76ee8.
Only task record updated; previous outputs/history preserved. Current Next
action replaced with the plotting integration correction, not executed.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T14:40:36+01:00 — Exact user plotting reference traced

Read-only inspection: user AFS home/work output alias resolves to the work AFS
em_shower_neutrino_v1/plots directory. snakemake/rules/em_shower_neutrino_evaluation.smk
constructs both requested directory hierarchies from partition/region and
histogram/evaluation versions. 1D uses make_group_hist.py and plot_comparison.py;
2D uses make_group_hist2d.py and plot_group_hist2d.py. Read relevant functions,
configuration hist_features_v1.yaml (em_shower_hist_features_energy_v2),
evaluation_options_v1.yaml (em_shower_evaluation_scifi35_energy_v2), regions_v1.yaml.

Verified existing count_scifi/none/none/summary.csv and
2d/.../total_qdc_vs_hits/scifi35/summary.csv: four neutrino classes; count_scifi
1D integrals normalized to one. Config selects count_scifi > 35, fixed class
colors, per-feature bins/cuts/log axes, overflow folding for 1D. Actual 1D
renderer draws E1 error bars (despite YAML HIST), mean/std legend, and automatic
ratio for exactly two curves; configuration flags alone do not describe it.
2D renderer gives a 2x2 unit-integral COLZ/log-z density page and an overlaid
ProfileX page (profiles made from binned TH2). Current 2D is shape-only.
No products edited/generated, jobs submitted or tests run. Existing
implementation SHA 864b937251f30a86645173b1285f7cc287f76ee8 unchanged.
Only task record updated. Exact reference replaces previous generic backend
proposal; Next action remains unstarted. Previous outputs/limits/history retained.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T14:49:38+01:00 — ROOT plotting integration implementation plan

Scope: user requests an implementation plan for the previously proposed output
structure, own EM shower plotting backend, automatic ranges when unspecified,
and documented editing locations. No code changes yet. Existing implementation
SHA remains 864b937251f30a86645173b1285f7cc287f76ee8. Verified pwd, branch and
clean Git; read backend contracts and current production Snakefile.

1. Configuration: add feature_production/config/histograms.yaml and
plotting.yaml; CLI --hist-config/--plot-config overrides. Snapshot requested and
resolved YAML under each run/config. Defaults control bins, optional ranges,
expressions, missing sentinels, log axes, selection names, class labels/colors,
normalization and explicitly chosen 2D pairs. Default selection is converter
selected events; scifi35 explicitly selects count_scifi > 35. Preserve original
EM shower config as reference without silently imposing its selection. Plugin
schema supplies feature names/types/units/missing values; historical schema
histogram ranges do not silently defeat automatic ranges in the new plot config.
User plot config takes precedence; retain explicit reference ranges where set.

2. Range resolution: bounded-memory scan of validated source ROOTs, applying the
same selection, truth-group filter, expressions, finite-value and sentinel cuts
as filling. One common min/max across comparison classes per feature/selection/
geometry, including both compared algorithms when requested. Default 50 bins;
integer-aware edges, deterministic constant-value padding; empty fallback [0,1]
with no-valid-data annotation. Pad upper edge to include observed max in ROOT
normal bins. For 2D determine each missing axis range from jointly valid pairs.
No implicit quantile clipping. Reject invalid explicit ranges/log-axis bounds;
record effective edges, accepted counts and fallback reason in resolved config.

3. ROOT histogram integration: call/refactor shared make_group_hist.py and
make_group_hist2d.py entry points; introduce explicit input/output adapters rather
than cloning their filling logic. Current sources contain mixed CC/NC truth:
add explicit per-group event filters and preserve family/source_uid/geometry
identity; do not assign an entire source to one class. Preserve empty groups,
parent coverage and audited exposure without summing duplicated source rows.
Make existing CLI/config behavior backward compatible. Produce hist/metadata
and hist2d/profile_x compatible with the existing plotters, with explicit
missing-value exclusions and under/overflow policy. Profiles retain existing
binned-TH2 ProfileX semantics and errors.

4. Rendering: invoke plot_comparison.py shared drawing functions for 1D and
plot_group_hist2d.py for 2D; extend explicit input/output path support so new
campaigns need not imitate legacy directory layouts. Preserve class colors,
markers/error bars, legends, annotations and per-feature log settings. Honor
ratio configuration explicitly (current renderer auto-enables it for two curves).
Generalize 2D panel layout/group styles for testbeam/real-data; preserve 2x2 for
four neutrino classes. Empty classes produce honest empty annotations. No second
Matplotlib implementation. Retire the new standalone PDF report renderer.

5. Normalization: keep audited coverage validation, including zero-selected
parents, upstream of plots. Feed validated scales into shared plotters: shape
in-range normalization with configured folding, MC target/parent luminosity,
data weight1 at effective exposure, no extra sampling factor. Small/testbeam
remain shapes. Extend 2D's current unconditional shape scaling to explicit
shape/yield modes and correct color-axis labels; profiles remain mean Y, not
scaled event yields. Save scales/exposure and sumw2 in summaries/metadata.
No automatic claim of authoritative exposure from catalogues.

6. DAG/output: source validation -> range resolution/coverage -> grouped ROOT
histograms -> per-feature/pair PDF + summary.csv -> aggregate receipt. Named
Snakemake targets; separate configuration/content fingerprints for conversion,
histograms and rendering, so style-only changes do not require reconversion.
Frozen campaign input settings remain immutable; preserve existing run products.
Layout under run: config/, sources/, histograms/1d/<feature>/<selection>/<geometry>/<class>.root,
histograms/2d/<pair>/<selection>/<geometry>/<class>.root,
plots/1d/<feature>/<selection>/<geometry>/{plot.pdf,summary.csv},
plots/2d/<pair>/<selection>/<geometry>/{plot.pdf,summary.csv}, logs/.
Always use geometry level for stable layout. PDFs per feature or configured
pair; 2D PDF contains density panels and profile overlay. Keep campaign coverage,
normalization and complete receipts; no combinatorial auto-generation of pairs.

7. Acceptance: tests for explicit/automatic ranges, negative/constant/empty and
missing values, exact max-edge inclusion, common class ranges and 2D pair masks;
class selection, no accidental cut changes, empty parents, audited shape/yield
scales/errors, geometry separation, cache invalidation and legacy plotting
regressions. Verify backend calls directly and compare histogram bins and PDF
style with EM shower reference at identical settings. Reuse bounded MC ROOTs
for initial plotting test, then a bounded end-to-end small MC run. Inspect PDF
pages and CSV/ROOT agreement. Full batch remains dry-run only. Update production
and plugin guides with exact configuration examples and output tree.

Only task record edited; no implementation or Next action executed. Historical
output paths, job evidence and validation limits preserved above.

Main launcher `--check-handoff shower-features`: PASS; `git diff --check`: PASS.

### 2026-11-19T15:08:45+01:00 — ROOT backend integration implemented and tested

Implementation commit `5f2c0a453898b925b8e0129dbf3635e835485983` exists before
this record. Verified pwd/branch; only authorized checkout edited. Changes:
evaluation_region_partitions/{make_group_hist.py,make_group_hist2d.py,
plot_comparison.py,plot_group_hist2d.py}; feature_production/{cli.py,worker.py,
distributions.py,plot_settings.py,Snakefile,config/histograms.yaml,
config/plotting.yaml,tests/test_campaign.py,tests/test_root_plots.py,README.md};
feature_plugins/README.md; feature_dev/TEST_RESULTS.md. Exact list:
`git show --stat 5f2c0a4`. This checkpoint changes only the task record.

Implementation, output layout, known limits and job state replaced in Current
state above. Historical linked records retained. No next-action work started.

Commands/results (LCG activation and hostname/pwd/interpreter/import preflight
in same shell, PYTHONNOUSERSITE=1 and PYTHONDONTWRITEBYTECODE=1):

- `python3 -m unittest discover -s feature_production/tests -p 'test_*.py'`: 30 passed, unit.log. Earlier fixture used multiple sndData cycles and emitted ROOT warnings; fixture now recreates consistent schemas and final log has no such errors. Missing branches are explicitly rejected before filling.
- `python3 -m unittest discover -s evaluation_region_partitions -p 'test_em_shower*workflow.py'`: 14 passed, legacy.log.
- `./run_shower_features.sh --dataset mc-neutrino --plugin silvia --sample small --files-per-group 1 --events-per-file 2 --run root-backend-small-20261119`: six stages complete at15:01:44 local; four events. Controller exit143 reported after final completion messages; identical command then exit0/nothing to do. small.log/repeat.log retain both observations.
- Same dataset/plugin/caps with `--run root-backend-reuse-20261119 --reuse-sources /afs/cern.ch/work/z/zhibin/snd-ml-outputs/shower-features/mc-neutrino/mc-small-20261119-143325`: exit0/four plotting preparation stages, no source jobs.
- Same dataset/plugin/caps with `--run root-backend-style-20261119 --reuse-sources /afs/cern.ch/work/z/zhibin/snd-ml-outputs/shower-features/mc-neutrino/root-backend-small-20261119 --plot-config "$PWD/feature_dev/output/root-backend-20261119/style.yaml"`: exit0; only plots/all scheduled. Histograms referenced from original run; new requested style snapshot records CC_numu orange.
- Same dataset/plugin/caps, `--run root-backend-final-20261119 --reuse-sources /afs/cern.ch/work/z/zhibin/snd-ml-outputs/shower-features/mc-neutrino/root-backend-small-20261119`: exit0, four stages. Last subsequent paired-feature-cut accounting change is covered by its dedicated unit case, default MC pair selection unchanged.
- `./run_shower_features.sh --dataset mc-neutrino --plugin silvia --sample full --normalization shape --run root-backend-full-preview --dry-run`: exit0, 1870 DAG tasks (1866 sources + ranges/histograms/plots/all), no full campaign execution.
- `python3 feature_dev/output/root-backend-20261119/verify_outputs.py`: passed (verification.json): two source ROOTs/four events/13 plugin branches, successful validators, recursive checksums, 192 ROOT histograms and variances, 48 PDF page counts, CSV normalization, class counts and style-cache reuse.
- `pdftoppm -f 1 -singlefile -scale-to 1100 -png .../plot.pdf .../one-d` and corresponding two-d: rendered and visually inspected; matches ROOT backend colours/markers/annotations and density panels. PDF profile-page structure covered by tests.
- `bash -n run_shower_features.sh`, `git diff --check`: passed. No new scheduler queries/submissions; no batch job IDs. Existing profile/access limitations remain.

User settings are documented at feature_production/config/histograms.yaml
and plotting.yaml with CLI overrides. New runs no longer emit a combined
report.pdf/HTML; each feature/pair has its own PDF and summary.csv. Class and
geometry identifiers, resolved ranges and normalization are retained for review.

Main launcher `--check-handoff shower-features`: PASS (exit0).
`git diff --check`: PASS. Implementation SHA predates this task-only checkpoint;
Next action remains unstarted.

### 2026-11-19T15:17:34+01:00 — Combined geometry plots

Implementation commit: cd13b6c8d1b3ac47a024b8d6076c2bf80de0c5fa.
Removed geometry directory levels, combining raw shapes and independently weighted
yields while preserving geometry provenance. Changed files and validation limits
are listed in Current state; previous historical records remain preserved.

Commands/results: `python3 -m unittest discover -s feature_production/tests -p
 'test_*.py'`: 31 passed. `./run_shower_features.sh --dataset mc-neutrino
--plugin silvia --sample small --files-per-group 1 --events-per-file 2
--run combined-geometry-20261119 --reuse-sources
/afs/cern.ch/work/z/zhibin/snd-ml-outputs/shower-features/mc-neutrino/root-backend-small-20261119`:
exit0, four tasks complete. Independent uproot/receipt checks: 24 PDFs, 96 ROOT
histograms, four conserved events, no geometry directories. Logs and exact output
paths are recorded above and in feature_dev/TEST_RESULTS.md. No new conversions,
full campaign or batch jobs. Local sessions finished; no job IDs. Handoff command:
`python3 /afs/cern.ch/work/z/zhibin/snd-ml/docs/tasks/manage_task.py --check-handoff shower-features`.
Handoff check: PASS (exit0); git diff --check: PASS. Implementation and task
checkpoint committed separately; no push performed. The single Next action
remains unstarted.

### 2026-11-19T15:19:11+01:00 — Larger MC run prepared

User requested more events. Planned command: `./run_shower_features.sh --dataset mc-neutrino --plugin silvia --sample small --files-per-group 2 --events-per-file 500 --run larger-mc-20261119`. Dry-run exit0: four sources plus ranges/histograms/plots/all. Existing implementation cd13b6c8d1b3ac47a024b8d6076c2bf80de0c5fa; launch HEAD49afb76, only task documentation modified. Sequential local Snakemake, at most2000 selected events; no full campaign or coworker qualification. Expected sources/{0,1,2,3}/features.root, logs/source-<index>.log and plots/1d and plots/2d under output base above. Status: tail controller log and verify plots/complete.json; no scheduler IDs. Access preflight log: feature_dev/output/larger-mc-20261119/preflight.log.

### 2026-11-19T15:23:47+01:00 — Larger MC run verified

Completed the prepared command above, exit0/eight tasks complete. 394 selected
events from four files, compared with four events in the previous test. All
source validators and baseline parity checks passed. Independent verifier
`python3 -m feature_dev.output.larger-mc-20261119.verify` passed receipts,13 plugin
branches,96 ROOT histogram counts/variances,24 PDF page counts and shape
normalization. Exact output/evidence paths and class counts are in Current state
and feature_dev/TEST_RESULTS.md. Implementation remains
cd13b6c8d1b3ac47a024b8d6076c2bf80de0c5fa; launch HEAD49afb76. No running task
processes, no batch IDs, no full campaign or coworker qualification started.
Only task record and validation documentation changed.
Main launcher `--check-handoff shower-features`: PASS (exit0).
`git diff --check`: PASS. Task-only validation checkpoint committed; not pushed.

### 2026-11-19T15:36:34+01:00 — Coworker examples checked

Verified pwd, task branch and clean Git; inspected feature_plugins/README.md,
feature_plugins/silvia/features.py, feature_dev/algorithms/gap_clusters.py and
tutorial links in feature_dev/README.md and README_SHOWER_FEATURES.md. Both
production Silvia example and prior annotated standalone gap-clustering example
remain present. No implementation edits, new tests, generated outputs or jobs;
previous394-event verification and implementation SHA remain current. Only this
checkpoint changed; single Next action unchanged and unstarted.
Main launcher handoff check and git diff --check: PASS (exit0).

### 2026-11-19T15:41:19+01:00 — Coworker README rewritten

Replaced primary coworker guide with current production setup, feature/example
locations, dataset access and parameter table including --files-per-group6 and
--events-per-file200 (actual commands include spaces). Explains per-group/geometry
file selection, per-file event caps, combined PDF outputs, own development branch,
configuration and full/yield references. Preserved previous walkthrough verbatim
under README_SHOWER_FEATURES_STANDALONE.md, apart from a historical notice; linked
from the new guide. Root README and production reference updated. Existing
implementation SHA cd13b6c8d1b3ac47a024b8d6076c2bf80de0c5fa remains valid.

Commands/results: pwd and git branch --show-current match required checkout;
initial git status --short clean. Activated LCG107/preflight Python3.11.9; local
file-link checks pass. ./run_shower_features.sh --help exit0, evidence at
/tmp/zhibin/shower-readme-help-20261119.txt. git diff --check passes. Documentation
only; no new scientific tests, outputs or jobs. Historical records preserved;
coworker/full-campaign Next action unchanged and not started.
Main launcher --check-handoff shower-features: PASS; previous walkthrough
preservation check: PASS. Task-only documentation commit; not pushed.

### 2026-11-19T15:47:31+01:00 — Normalization guide clarified

Production-first guide now identifies required source/target exposure, storage
locations, per-file versus event information, shape/MC/data formulas and geometry
combination. Complete JSON format is in NORMALIZATION_AUDIT.md; standalone
reference preserved separately with scope notice. Changed files listed above.
Existing implementation commit cd13b6c8d1b3ac47a024b8d6076c2bf80de0c5fa retained.

Validation in activated LCG107/Python3.11.9: local links pass; parsed documented
audit passed exposure.validate_coverage and asserted both weights2/30. Actual
source0 ROOT metadata and shape normalization records from larger-mc-20261119
match the guide. This validates documentation/software consistency, not physical
luminosities, new yield outputs or full coverage. No new jobs/IDs or products.
Next action remains unchanged and unstarted.
Main launcher --check-handoff shower-features and git diff --check: PASS.
Task-only documentation commit; no push.

### 2026-11-19T15:51:19+01:00 — Data format guide added

Added feature_dev/DATA_FORMAT.md and linked coworker/production/plugin guides.
Covers raw detector collections, MC truth and saved truth subset, feature/hit
units, geometry coordinate meaning, clusters, separate Hit3D schema and event
identity. Existing implementation cd13b6c8d1b3ac47a024b8d6076c2bf80de0c5fa retained.

Validation commands in activated LCG107: uproot.open on raw MC source and saved
source0 feature ROOT (paths above); keys/typenames/MCTrack leaves inspected.
Asserted70 entries,451 branches,13 plugin branches and documented feature names.
Documented arrays(..., entry_stop=5, library=np) example passed. Local link
checks and git diff --check passed. No new conversion, testsuite, products or
jobs. Only documentation changed; other datasets and Hit3D are code-reviewed
references, not newly file-validated. Single Next action remains unstarted.
Main launcher --check-handoff shower-features: PASS (exit0).
Task-only documentation commit; not pushed.

### 2026-11-19T15:53:10+01:00 — Original luminosity provenance documented

Traced metadata generation and copying into feature ROOT: 2024 neutrino15fb-1
constant, older filename conventions, SND run-luminosity tables, passing-muon
pp24 sampling and muon collision exposure. Added source links, allocation formula
and double-sampling warning to NORMALIZATION.md. Upstream MC CSV row327 agrees
with test plan source0 (same digi, lumi15). Commands: targeted rg/sed code review;
LCG-activated Python json/csv read-only comparison and local link check passed.
Implementation remains cd13b6c8d1b3ac47a024b8d6076c2bf80de0c5fa. No external
physics calibration verification, no new jobs/outputs; Next action not started.
Main launcher --check-handoff shower-features and git diff --check: PASS.
Task-only documentation commit; not pushed.

### 2026-11-19T15:54:22+01:00 — GitHub branch published

User authorized commit/push to origin task/shower-features. Verified pwd, branch,
clean working tree and GitHub origin URL. Fetch succeeded; no remote-only
commits,35 local-only commits. Normal push succeeded:4f37831..68d2dec. All
implementation/doc changes already committed; this task-only checkpoint records
the publication. Implementation SHA remains cd13b6c8d1b3ac47a024b8d6076c2bf80de0c5fa,
not this checkpoint commit. No tests/conversions/jobs or outputs generated.
Scientific Next action unchanged and unstarted.
Main launcher --check-handoff shower-features and git diff --check: PASS.

### 2026-11-20T10:37:54+01:00 — Coworker HTCondor profile lookup

Existing relative path snakemake/.config/snakemake/htcondor is tracked, but
config.v8+.yaml uses executor cluster-generic (config.yaml is legacy cluster).
The existing production wrapper passes that profile to the main snakefile;
feature_production requires executor htcondor. Do not claim the old path works
with the new launcher. Verified via ls/cat/rg/git ls-files and LCG Python YAML
parse. No profile edits, installs, tests or batch jobs; no job IDs/new outputs.
Implementation SHA remains cd13b6c8d1b3ac47a024b8d6076c2bf80de0c5fa. Single Next
action replaced with concrete compatibility prerequisite; not started.
Main launcher handoff check and git diff --check: PASS. Local task-only checkpoint.

### 2026-11-20T10:40:21+01:00 — Batch compatibility fix scope clarified

User asked how to fix profile setup. Read-only review found both restrictive
executor guard and owner-specific submit/status/bootstrap paths. Installer only
installs Snakemake; existing hooks use system Python htcondor2. Runtime is passed
directly to MaxRuntime and must be reconciled with new workflow minute semantics.
Proposed coherent fix: support configured cluster-generic backend, explicit batch
package setup, portable per-run logs/interpreter/bootstrap and resource mapping;
then dry-run and bounded canary before full1866-source campaign. No code edits,
package installs, jobs or tests in this explanation turn. Existing implementation
SHA and single Next action retained; not started.
Main launcher handoff and git diff --check: PASS. Local task-only checkpoint.

### 2026-11-20T10:42:17+01:00 — Upstream HTCondor profile identified

User supplied https://github.com/Snakemake-Profiles/htcondor/tree/master.
Read upstream README, config.v8+.yaml and cookiecutter.json using curl -fsSL
after web fetch cache misses. Confirmed profile is deployed with Cookiecutter,
uses cluster-generic for modern Snakemake and requires HTCondor bindings and
executor plugin. Configuration includes profile name, log directory and CERN
flag. This supports retaining the established profile rather than requiring
native executor htcondor. No package install, code change, submission or new
scientific outputs; Next action remains unstarted. Implementation unchanged.
Main launcher handoff check and git diff --check: PASS; task-only checkpoint.

### 2026-11-20T13:35:59+01:00 — Batch implementation pre-submission checkpoint

Implemented managed setup --batch/check with pinned official upstream profile,
cluster-generic/HTCondor packages, private generated CERN adapter, saved selection,
explicit overrides, concurrency and runtime mapping. Isolated test environment
and profile: feature_dev/output/batch-20261120/{venv,profile}; prior environment
unchanged. Setup failed initially on legacy htcondor import; corrected to
htcondor2. Fresh/repeat/check setup passed. Production40 tests and setup5 tests
passed. Full dry-run planned1866 sources plus stages; no full jobs. Canary access
preflight, klist and condor_ping WRITE passed. All logs under same evidence folder.

Authorized canary command: ./run_shower_features.sh --dataset mc-neutrino
--plugin silvia --sample small --files-per-group 1 --events-per-file 2 --batch
--jobs 2 --run batch-canary-20261120. Expected output base
/afs/cern.ch/work/z/zhibin/snd-ml-outputs/shower-features/mc-neutrino/batch-canary-20261120/
with two source ROOTs and24 combined PDFs. Controller log
feature_dev/output/batch-20261120/canary.log; batch logs under
feature_dev/output/batch-20261120/venv/htcondor_logs/<token>/.
Status: condor_q zhibin and controller/log inspection. Job IDs pending actual
submission. No full production authorized by this canary.

Canary submitted from implementation db10611: source0 job16608353.0, token
1f7fb1f6acac4cc28b9d86959d3c394a; source1 job16608354.0, token
79bb3cd3506f4837b32c2cc29ff97cfe. Initial condor_q status idle. Other checkout
job16608352 observed and left untouched. Status command: condor_q16608353
16608354 (with spaces).

Canary milestone: source validation/receipts pass for both two-event ROOTs;
ranges16608356 completed, histogram16608357 submitted. Controller progresses
from remote event-log status automatically. Implementation db10611 committed
before submission; no code edits during canary. Evidence TEST_RESULTS.md and
feature_dev/output/batch-20261120/.

### 2026-11-20T13:51:23+01:00 — Batch setup and end-to-end canary verified

Implementation db1061162f94aa850a17de9cd1056b40f5f81b4a committed before canary. Commands/results,
changed files, output paths and limits replaced in Current state above. Official
profile deploy/repeat/check,40 production tests,5 setup tests and additional
cancellation mock passed. Full dry-run only:1866 sources. Canary command recorded
in pre-submission entry completed exit0: source jobs16608353/16608354, ranges
16608356, histograms16608357, plots16608359. Four worker events,96 histograms,24
PDFs and all receipts independently verified. Identical rerun nothing to do;
condor_q16608353 16608354 16608356 16608357 16608359 (with spaces) returned no
remaining rows. No full campaign. Local tests/docs follow-up commit only; next
action is coworker-account qualification and is not started.
Main launcher --check-handoff shower-features and git diff --check: PASS (exit0).

### 2026-11-20T13:57:27+01:00 — HTCondor update published to GitHub

Verified required pwd and task/shower-features branch, clean initial tree and
GitHub origin. git fetch origin task/shower-features succeeded;
git rev-list --left-right --count origin/task/shower-features...HEAD returned
0 remote-only and 5 local-only commits. git push origin
HEAD:refs/heads/task/shower-features succeeded (ed65b3c..7915088). Existing
implementation SHA db1061162f94aa850a17de9cd1056b40f5f81b4a retained.
Only docs/tasks/active/shower-features.md changed for this publication checkpoint;
implementation files, prior validation limits and output paths remain above.
No tests rerun, outputs generated or jobs submitted; scheduler not rechecked.
LCG107 Python3.11.9 preflight on lxplus9105 passed. Main launcher command
`python3 /afs/cern.ch/work/z/zhibin/snd-ml/docs/tasks/manage_task.py --check-handoff shower-features`
and git diff --check passed before publication. This checkpoint is committed
and pushed separately. The single Next action remains unchanged and unstarted.

### 2026-11-24T12:00:00+01:00 — shape-full-v12 recovery and 20 fb^-1 audit builder (svicenti)

shape-full-v12 (commit 7747bc2): 1865/1866 sources on 2026-11-23; source 1270 failed
on worker b9g18p8447 (SNDSW not found). Rerun rejected because histograms.yaml had
changed after launch; launch-time yaml reconstructed from plan.json (plan diff empty),
backups ~/histograms.yaml.shape-full-v12 and ~/histograms.yaml.ymax. Rerun completed
source 1270; ranges then killed by SYSTEM_PERIODIC_REMOVE at the 60 min default
(jobs 13224140, 13224216). Profile config.v8+.yaml now has set-resources
ranges/histograms "8h", plots "4h" (bare numbers are parsed as seconds by
Snakemake 9.17). Backup config.v8+.yaml.bak-20261124. Stale jobs 13224193/13224240
to be removed by user before relaunch in tmux on lxplus926.

Rewrote feature_plugins/silvia/build_audit.py: builds yield audit from a completed
shape run (plan.json + config/coverage.json), populations ve (nu12) / vm (nu14) across
all geometries, nominal reference_data target --target-lumi (default 20 fb^-1), only
populated (group, geometry) pairs, validated with production validate_coverage.
Tested on shape-large-v1 with --allow-capped: PASS (80 pairs, scale 20/300).
Open issue: --normalization yield changes conversion_signature and --reuse-sources
rejects a different normalization (feature_production/cli.py:78-90), so a yield run
currently requires full reconversion (option A) or a code change (option B, discuss
with Zhibin). Next action: after shape-full-v12 finishes, run build_audit.py on it.

### 2026-11-24T15:10:00+01:00 — shape-full-v12 relaunch and yield-reuse branch (svicenti)

tmux server on lxplus926 died (stale socket /tmp/tmux-182858/default); controller gone,
orphan ranges.3 job 13224247 removed by user. build_audit.py restored to 7747bc2 in this
checkout (workers check plan code hashes; WIP saved as ~/build_audit.py.wip-20261124).
Relaunch in tmux session `shape-v12` (started via systemd-run --scope --user) failed with
LockException: stale .snakemake/locks/0.{input,output}.lock from 11:35. Needs --unlock,
then same command; log ~/shape-full-v12-relaunch-20261124.log.

Worktree ../snd-ml-audit, branch task/silvia-yield-audit (uncommitted): option B in
feature_production/cli.py — normalization/audit moved from conversion_signature to
histogram_signature; --reuse-sources checks only campaign_sha256, plugin, converter code;
plan records reused_source_normalization. Tests: test_campaign 10/10, test_plugin and
test_batch OK; test_root_plots fails at import (circular `cli` import) also on 7747bc2.
build_audit.py moved to feature_production/tools/ because every *.py under
feature_plugins/silvia/ is in the plugin identity (plugin.source_hashes): editing it there
would block reuse of shape-full-v12. Re-tested on shape-large-v1 --allow-capped: PASS, 80 pairs.
Yield reuse must be launched from this checkout (plan code paths are absolute).
Zhibin not yet asked/answered about option B.
Next action: --unlock shape-full-v12 and relaunch; when plots/complete.json exists, build
the 20 fb^-1 audit with feature_production/tools/build_audit.py.

2026-11-24T15:40+01:00: first relaunch ran in a VS Code terminal (not tmux); user stopped it,
removed job 13231004, relaunched inside tmux `shape-v12` on lxplus926. Controller confirmed as
child of the tmux pane; ranges.3 submitted as HTCondor 13231048 at 15:38 (runtime limit 8h).
Snakemake log .snakemake/log/2026-11-24T153846.651546.snakemake.log, no errors at submission.
Status: `tmux ls; condor_q; tail -3 ~/shape-full-v12-relaunch-20261124.log`; done when
plots/complete.json exists.

### 2026-11-25T09:30+01:00 — shape-full-v12 status check (svicenti)

Not finished. On lxplus926 the tmux server is gone again ("no server running on
/tmp/tmux-182858/default"); no snakemake controller process. HTCondor 13231048
(ranges.3) HELD since 2026-11-24 16:35 after 54 min: "Job has gone over cgroup memory
limit of 3000 megabytes. Last measured usage: 5976 megabytes" (HoldReasonCode 34).
Rule resources were mem_mb=2500; profile set-resources only set runtime. No
config/complete.json or plots/ under the shape-full-v12 output. Fix before relaunch:
add mem_mb (e.g. 8000) for ranges (and probably histograms/plots) in
profiles/htcondor/config.v8+.yaml, condor_rm 13231048, --unlock, relaunch in tmux.
2026-11-25T~10:00: relaunch blocked on lxplus926: CVMFS sft.cern.ch broken on the node
("Transport endpoint is not connected"; cvmfs_config probe sft.cern.ch Failed). Relaunch
must be done from another lxplus node (outputs/profile are on AFS; tmux runs on that node).
2026-11-25T~10:30: relaunched on lxplus982 (CVMFS OK) in tmux `shape-v12` (systemd-run --scope
--user). condor_rm 13231048 done. Profile config.v8+.yaml set-resources now also mem_mb:
ranges 8000, histograms 8000, plots 4000. Unlock must use --directory <run dir> (cli.py:152
runs snakemake with cwd=plan.json parent); a mistaken unlock left an empty
mc-neutrino/.snakemake (created 2026-11-25 10:02, safe to delete). Dry-run: 4 jobs. Launch:
`./run_shower_features.sh --dataset mc-neutrino --plugin silvia --sample full --normalization
shape --batch --run shape-full-v12 2>&1 | tee ~/shape-full-v12-relaunch-20261125.log`.
ranges.3 = HTCondor 13232108 (RequestMemory 9000, idle at check). Status: on lxplus982
`tmux attach -t shape-v12`; `condor_q`; done when shape-full-v12/plots/complete.json exists.
Next action: when complete, build 20 fb^-1 audit; then commit option B (Zhibin approved
2026-11-25) on task/silvia-yield-audit; then EOS testbeam access.

### 2026-11-25 — Option B committed and pushed; EOS testbeam access (svicenti)

Zhibin approved option B (chat 2026-11-24 20:16: normalization should be computed after
conversion; asked for a commit to review). Commit ee3a554 on task/silvia-yield-audit
(worktree ../snd-ml-audit), pushed to origin/task/silvia-yield-audit (no PR opened).
Tests on lxplus982, LCG107 Python 3.11.9 (run as `python3 feature_production/tests/<t>.py`):
test_campaign 10/10, test_plugin 10/10, test_batch 10/10 OK; test_root_plots import error
(circular `from cli import find_snakemake`, cli.py:13, present on 7747bc2 too).
Code check: distributions.py applies scale from plan normalization; source metadata check
is only campaign_sha256 + audit_source_id, so shape sources are valid for yield.
Caveat: with option B code, plan of an existing shape run differs (conversion_signature),
so relaunching shape-full-v12 must stay on this checkout (7747bc2 code), not option B.
EOS: Zhibin granted read on /eos/user/z/zhibin/TestBeam/binary_full_v1/cutflows;
verified from svicenti (ls + read of ROOT header OK).
Next action: when shape-full-v12 plots/complete.json exists, build 20 fb^-1 audit with
../snd-ml-audit/feature_production/tools/build_audit.py and launch yield run from
../snd-ml-audit with --normalization yield --exposure-manifest <audit> --reuse-sources <shape-full-v12>.

### 2026-11-25 — testbeam full check-access: 3 missing 2023 H8 cutflows (svicenti)

`./run_shower_features.sh --dataset testbeam --plugin silvia --sample full --run
testbeam-full-v1 --check-access` on lxplus982: 475 sources, campaign 14272232a080...;
failed "Source is missing or unreadable" on unified_tb23_src_18ef455f032606efb0ea.
Not access: directory readable but empty. Audit of digi/geo/cutflow paths in all three
testbeam catalogues (the only inputs worker.py/sources.py use): 2024 MC 75/75 OK,
2024 data 15/15 OK, 2023 H8 382/385 OK. Missing selected_entries.root (catalogue still
claims selected events) for unified_tb23_src_18ef455f032606efb0ea (run_100639 raw-0015,
pi- 300 GeV, 269 sel), unified_tb23_src_b84cfe755b5426cc5f7a (run_100639 raw-0052,
pi- 300 GeV, 269 sel), unified_tb23_src_e6dcbc75b5f52d5fa85f (run_100636 raw-0008,
pi+ 180 GeV, 562 sel). Raw inputs exist. Unused feature_scifi_cluster_v1 paths also missing
for 4 sources (not a blocker). EOS user cutflows access OK. Needs Zhibin to regenerate the
3 selection indices or remove them from the catalogue; no catalogue edits by us.

### 2026-11-25T11:10 — testbeam small blocked by output-root lock (svicenti)

Testbeam small check-access PASS (25 sources, campaign 43c8d71a...; SNDSW preflight PASS),
dry-run 29 jobs. Launch `... --sample small --batch --run testbeam-small-v1` sat 35 min
after the condor lines: cli.py (pid 3445812, lxplus982) blocked in flock on
<output-root>/.production.lock, which cli.py:159-195 holds for the whole Snakemake
execution of shape-full-v12. Only one run per --output-root can execute at a time.
Workaround: separate --output-root for concurrent runs (e.g.
/afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features-testbeam). Also implies the
yield run (same root) must wait for shape-full-v12 to end anyway.

### 2026-11-25T11:20 — testbeam-small-v1 batch run: MC 2024 validation failures (svicenti)

Relaunched with separate output root: `./run_shower_features.sh --dataset testbeam --plugin
silvia --sample small --batch --run testbeam-small-v1 --output-root
/afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features-testbeam` (lxplus982, tmux
`testbeam`), Snakemake log .snakemake/log/2026-11-25T110940.534776.snakemake.log.
Batch works. 14/25 sources OK: all 2023 H8 data (4), all 2024 data (8), MC 2024 e- 150/200.
11/25 fail in convertData/validate_unified_shower_feature_file.py, all testbeam_mc_2024
(cutflows /eos/user/z/zhibin/TestBeam/binary_full_v1/cutflows, first run with access):
- "identity cutflow has N rows, expected M": src 12 e-100 (1200/18000), 15 e-250 (240/360),
  16 e-300 (240/360), 17 e-50 (960/1000), 19 pi150 (360/600), 22 pi250 (200/360),
  23 pi300 (240/360), 24 pi50 (252/600)
- "source PDG/energy mismatch in 20/20 entries": src 18 pi+100, 20 pi+180, 21 pi+200
Per-source logs: <run>/logs/source-<i>.log. Catalogue/cutflow consistency is Zhibin's
product: reported to him; no catalogue edits, no relaunch. Run stopped with WorkflowError.

### 2026-11-25T15:45+01:00 — shape-full-v12: ranges OOM root cause; finish as single HTCondor job (svicenti)

tmux on lxplus982 died again (controller gone); HTCondor 13232108 (ranges) HELD 12:01 after
1h43: 17.9 GB > 9 GB. Cause: in shape-full-v12 every source has its own geometry
(1866 distinct), so coverage() makes 4 x 1866 = 7464 strata and resolve()/fill() build one
JIT-compiled RDataFrame per stratum. Profiled on lxplus982 (60 sources, 240 strata):
~0.5 s and ~2.45 MB never-freed JIT memory per stratum -> ranges ~19 GB, ~1h15; fill
same graphs plus histograms (more). Not a data-size issue (features.root ~0.5 MB each).
No code change (distributions.py is hashed in plan.json; changing it would require a new
--run with --reuse-sources). Cleanup: condor_rm 13232108, removed stale locks and
incomplete marker in shape-full-v12/.snakemake, removed stray mc-neutrino/.snakemake.
Submitted one HTCondor job 13233086 (40 GB -> 42 GB/14 cpu, MaxRuntime 24h) running
`run_shower_features.sh _worker plan.json {ranges,histograms,plots}` sequentially, no
lxplus controller: logs/finish-20261125/{finish.sh,finish.sub,finish.out,finish.err,finish.log}
(per-stage max RSS from /usr/bin/time -v in finish.err). Done when plots/complete.json exists.
Follow-up for Zhibin: group strata per neutrino group for ranges (min/max are combined over
geometries anyway) or isolate per-chunk subprocesses, to avoid O(n_geometries) JIT growth.
lxplus926 CVMFS sft.cern.ch still broken at 15:30; use lxplus982 for LCG commands.

### 2026-11-25T16:00+01:00 — testbeam small-v2 PASS; testbeam full-v2 launched as HTCondor DAG (svicenti)

Worktree ~/snd-ml-testbeam on task/shower-features fdb7ee5 (Zhibin merge + testbeam fixes);
main checkout left on 7747bc2 because MC job 13233086 runs its code. Plugin default ranges
for testbeam (user's histograms.yaml [0,500] overrides NOT used). Output root
/afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features-testbeam.
Root cause of repeated tmux deaths: lxplus kills user processes (incl. systemd-run --scope
tmux) when the last login session on that node closes (tb-small tmux died at ssh exit).
testbeam-small-v2: 29/29 steps, 25/25 sources validation_passed (incl. MC 2024), plots OK.
Full check-access PASS (475 sources, campaign 61eaca7d...).
testbeam-full-v2: plan written by dag-tools/write_plan.py (cli.py via runpy with the
Snakemake call skipped), DAG by dag-tools/make_dag.py (source mem 2500/2h, retry 2;
ranges/histograms 16 GB, plots 8 GB, 8h, retry 1), submitted from lxplus982 with LCG env:
condor_submit_dag -import_env -maxjobs 40 -> DAGMan 13233139. No lxplus controller needed.
Status: tail <run>/logs/dag/production.dag.dagman.out; condor_q -dag. Done when
testbeam-full-v2/plots/complete.json exists. Rescue: condor_submit_dag production.dag
(DAGMan uses production.dag.rescue001 automatically).

### 2026-11-26 — shape-full-v12 done; testbeam-full-v2 done; plots y-axis fix; yield-20fb-v1 launched (svicenti)

shape-full-v12 finished 2026-11-25 18:56 (ranges 1h32/19.9 GB, histograms 1h40/19.8 GB).
testbeam-full-v2: 5 sources failed only on worker b9g02p4471 (sndlhc CVMFS broken), excluded
in DAG submit files; rescue DAG 13234606 completed; plots-by-energy produced with
feature_production/tools/plot_testbeam_by_energy.py (in ~/snd-ml-testbeam, uncommitted).
Y-axis bug: plot_comparison.get_ymax floored ymax at 1 -> unit-area plots always to 1.35.
Fixed (uncommitted) in this checkout and in ../snd-ml-audit; to propose to Zhibin.
MC plots redone as run shape-full-v12-plots (--reuse-sources, histograms reused, plots only).
Audit ~/shower-configs/audit-20fb.json (build_audit.py, validation PASSED; expected at 20 fb^-1:
CC_nue 59.1, CC_numu 133.1, NC_nue 18.1, NC_numu 41.0). Reuse from another worktree fails
(plan stores absolute repo paths in plugin source_hashes/code), so this checkout was
fast-forwarded locally to ee3a554 (no push). Run yield-20fb-v1 plan written via
dag-tools/write_plan.py; finishing job HTCondor 13234622 (40 GB) logs
yield-20fb-v1/logs/finish/. Do not modify this checkout until it finishes.

### 2026-11-26 — testbeam gap-1 cluster scalars; testbeam-full-v3-gap1 launched (svicenti)

Worktree ~/snd-ml-testbeam, branch task/silvia-testbeam-plots (pushed). Tools added:
plot_testbeam_by_energy.py (per-energy plots, iron excluded by default, adaptive x range),
fit_testbeam_peaks.py (Gaussian peak vs E, cluster-1 density fractions, min-x 0.04),
plot_testbeam_compare.py (e- 150 data vs pi 180 data, W). yield-20fb-v1 finished
2026-11-26 13:09 (job 13234853, 26 GB; ranges/histograms ~50 min each, 19.8 GB).
Cluster definitions: unprefixed scifi_* features use strict adjacency
(scifi_plane_clustering, gap 0); silvia__* use gap_clusters.cluster_hits with
max_missing_channels=1 (plugin parameters {}). Strict clustering fragments e- showers in
data (cluster1 ~41 channels, 7% of hits vs ~170, 24% in MC); pion "zero" spike in
cluster_total_count = non-interacting pions with 1-10 clusters (not zero clusters).
Commit 177cfe0 declares the 178 remaining baseline scalars in the silvia schema, so all
are exported with gap-1 clusters as silvia__<name> (191 plugin features).
Run testbeam-full-v3-gap1 (plan via dag-tools/write_plan.py, source 4 converted locally as
test: total clusters 236 -> 156, V cluster1 nhits 213 -> 264, total nhits unchanged);
DAGMan 13235274 (474 sources, maxjobs 40, b9g02p4471 excluded). Done when
testbeam-full-v3-gap1/plots/complete.json exists; then run the three testbeam tools on it.

### 2026-11-28 — TB2024 electron run choice vs Riddhi Biswas 26th CM slides (svicenti)

User wants 100 GeV e- data run replaced by the one in R. Biswas, 26th CM (23/9/2026), p.13/27:
"10016" in the old tables is a typo for run 100916 (15 raw files on EOS testbeam_24).
Catalogue testbeam_data_2024.csv (Zhibin) uses different runs for several energies:
50 GeV 100933 (+100932, 26 evts) = slides; 100 GeV 100890 (1 file) vs slides 100916;
150 100928 (only raw-0000) = slides; 200 100902 vs 100924; 250 100904 vs 100931;
300 100905 vs 100927 (p.27) / 100926 (p.13). 100916 is not in the catalogue (no row, no
cutflow); metadata real_data_testbeam_24_metadata.csv and master_sources.csv not readable
by svicenti. Proposed: ask Zhibin to add/replace runs in the catalogue; no edits by us yet.

### 2026-11-28 — electron data-vs-MC peak comparison (svicenti)

~/snd-ml-testbeam commit (task/silvia-testbeam-plots, not pushed): fit_testbeam_peaks.py writes
peak_vs_energy_data_vs_mc_electron.pdf per feature (e data vs e MC peak vs E + data/MC ratio,
--compare-pdg). Run on lxplus982 (LCG107) for testbeam-full-v2: outputs under
testbeam-full-v2/peak-vs-energy/selected/<cluster1 density|density_fraction H/V>/.
Vertical cluster-1 density fraction data/MC ~0.46 (50), 0.27 (100, run 100890 flagged),
0.61 (150), 0.78, 0.86, 0.92 (300). Data density has no fitted peak at 50/100 GeV.
2026-11-28: same comparison produced for testbeam-clk500-d12-m12, -d20-m12, -d20-m20 (lxplus982,
code ed68daa). Electron cluster-1 data/MC peak ratio, 150-300 GeV: density ~0.21-0.35 for full-v2
and d12-m12, ~0.60-0.75 for d20-*; fractions improve too (vertical 0.73-0.89 for d20). d20-m12 and
d20-m20 give identical peaks. 100 GeV (run 100890) has no data peak in densities for any run.

### 2026-11-28 — yield-20fb-dssplit-v1: DS split selections at 20 fb^-1 (svicenti)

Zhibin suggested `selections: no_ds: 'count_ds == 0'` + --reuse-sources. Config
~/shower-configs/histograms-ds-split.yaml = checkout histograms.yaml with selections replaced by
no_ds ('count_ds == 0', nue-like 0mu) and with_ds ('count_ds > 0', numu-like); 'selected' omitted
(already in yield-20fb-v1-normL; ~20 GB per selection in ranges/histograms). Checkout yaml unchanged.
Plan-writer recreated durably as ~/shower-configs/write_plan.py (runs cli.py, skips only the
Snakemake call; needs FEATURE_DEV_SNAKEMAKE from .feature-dev-snakemake and LCG env with PYTHONPATH).
Dry-run: 4 jobs, sources reused. Plan (lxplus982, main checkout ee3a554 + uncommitted plot_comparison):
--dataset mc-neutrino --plugin silvia --sample full --normalization yield --exposure-manifest
~/shower-configs/audit-20fb.json --reuse-sources .../mc-neutrino/shape-full-v12 --hist-config
~/shower-configs/histograms-ds-split.yaml --batch --run yield-20fb-dssplit-v1.
Finishing job HTCondor 13249400 (44 GB, 24h): <run>/logs/finish/{finish.sh,finish.sub,out,err,log}.
Status: condor_q 13249400; tail <run>/logs/finish/finish.out. Done when
yield-20fb-dssplit-v1/plots/complete.json exists. Do not modify this checkout until it finishes.

### 2026-11-29 — DS split: two-selection job crashed; split into two runs (svicenti)

13249400 (yield-20fb-dssplit-v1) ran on b9p36p3007 from 18:58, died 20:07 in ranges: "cling JIT
session error: Cannot allocate memory" then segfault, exit 129, RSS 27 GB of 45 GB allocated.
Not the slot limit: two selections double the per-stratum JIT frames (~15k for 7464 strata).
Left as failed (no products). Replaced by one selection per run:
yield-20fb-no-ds-v1 (~/shower-configs/histograms-no-ds.yaml) -> HTCondor 13249515
yield-20fb-with-ds-v1 (~/shower-configs/histograms-with-ds.yaml) -> HTCondor 13249516
Same plan command as before with --hist-config/--run changed; finish jobs 30 GB, logs
<run>/logs/finish/. Done when each <run>/plots/complete.json exists. Do not modify this checkout.

### 2026-11-29 — run100916 testbeam reruns (svicenti)

Zhibin's update (origin/task/shower-features 5aaa98a: feature_dev/catalogues/testbeam_data_2024_run100916.csv,
default in datasets.yaml; e- 100 GeV run100890 -> 15 files run100916, direct_input, 100k events each;
SciFi clock-cycle options) checked: 29 rows, all inputs readable; 200/250/300 GeV still 100902/100904/100905
(not Riddhi's 100924/100931/100927). Merged into ~/snd-ml-testbeam task/silvia-testbeam-plots -> 594f110
(clean, not pushed). Default window without options is -0.5 1.2 (= full-v2 behaviour).
Plans via ~/shower-configs/write_plan.py from ~/snd-ml-testbeam, output root shower-features-testbeam:
- testbeam-full-v4-run100916: --sample full (as full-v2): 489 sources -> DAGMan 13249520
- testbeam-clk500-d20-m20-run100916: --sample small --files-per-group 3 --events-per-file 500
  --scifi-data-window-cycles -0.5 2.0 --scifi-mc-window-cycles -0.5 2.0 (as clk500-d20-m20): 66 sources -> DAGMan 13249519
DAGs by new ~/shower-configs/make_dag.py (source 4 GB/6 h retry 2; ranges/histograms 16 GB, plots 8 GB, 8 h),
submitted from lxplus982 with LCG env: condor_submit_dag -import_env -maxjobs 40.
Status: condor_q -dag; tail <run>/logs/dag/production.dag.dagman.out. Done when <run>/plots/complete.json.
Then: plot_testbeam_by_energy.py and fit_testbeam_peaks.py on both. Do not modify ~/snd-ml-testbeam meanwhile.
2026-11-29 11:20: testbeam-clk500-d20-m20-run100916 DONE (DAG exited 0 at 10:33); plots-by-energy and
peak-vs-energy produced (lxplus982, 594f110). e- 100 GeV data now fits in all four cluster-1 features:
data/MC 0.91-0.93 (was 0.33-0.36 for fractions, no peak for densities with run100890); data N=1497 vs 454.
Other energies unchanged. full-v4: 468/489 sources at 11:15. MC no-ds/with-ds still in ranges (RSS 14/19 GB).
2026-11-29 11:30: fit_testbeam_peaks.py run100890 note now conditional on plan.json partition (commit in
~/snd-ml-testbeam, not pushed). feature_production/tools/*.py are not in plan['code'], so tool edits do not
affect running jobs. Regenerated peak-vs-energy for clk500-d20-m20-run100916 (no note) and clk500-d20-m20
(note kept). full-v4 will get the tools when it finishes.

### 2026-11-29 — DS split done; clean yield plots (svicenti)

yield-20fb-no-ds-v1 (13249515) and yield-20fb-with-ds-v1 (13249516) finished (plots done 12:54 / 12:33).
User asked to remove the info box ("Audited luminosity yields..., Region, Selection") and the yield values
from the legend of the yield MC plots. evaluation_region_partitions/plot_comparison.py (uncommitted, main
checkout): new plot options show_info_box (default true) and legend_values (default true); defaults keep old
behaviour. Config ~/shower-configs/plotting-clean.yaml sets both false. Plots-only reruns (histograms reused,
reuse_histograms set) via write_plan.py with --plot-config plotting-clean.yaml:
yield-20fb-v1-clean (reuse yield-20fb-v1-normL) -> 13250105; yield-20fb-no-ds-clean -> 13250106;
yield-20fb-with-ds-clean -> 13250107 (16 GB, logs <run>/logs/finish/). Done when <run>/plots/complete.json.
2026-11-29 13:40: plot_comparison.py gains plot.feature_overrides.<feature> (axis_title, legend_position, legend_text_size;
display only). plotting-clean.yaml: scifi_other_clusters_qdc_fraction -> title "Other cluster QDC fraction", legend
top-left [0.15,0.68,0.45,0.88] size 0.03; scifi_cluster_qdc_per_hit -> "Cluster QDC per hit" (= total cluster QDC /
total clustered hits, both views, event level). Plots-only reruns *-clean-v2 (reuse normL / no-ds-v1 / with-ds-v1):
HTCondor 13250111/13250112/13250113 (initialdir points to the *-clean folder; harmless, all paths absolute).
2026-11-30: fit_testbeam_peaks.py --combined-data (commit in ~/snd-ml-testbeam, not pushed) -> peak_vs_energy_data_W_Fe.pdf
(W e-/pi data + Fe 2023 H8 pi data, separate series). Run on testbeam-clk500-d20-m20-run100916. Horizontal density
fraction peaks: e- W 0.19-0.31; pi+ Fe 0.11 (100), 0.11 (140), 0.15 (180); pi- W 180 0.13; pi+ W 180 and pi- Fe 300:
no fitted peak (small sample).
2026-11-30: testbeam-full-v2 peak fits regenerated with --min-x-fraction 0.02 --combined-data into
testbeam-full-v2/peak-vs-energy-minx002/ (originals kept). Reason: e- 50 GeV data fraction peak ~0.06 sits at the 0.04
cutoff, fit mean pinned to window edge -> has_peak 0. With 0.02: H fraction 50 GeV 0.080 (data/MC 0.29), V 0.133.

### 2026-12-01 — DS-hit cut optimisation, FOM scan at 20 fb^-1 (svicenti)

New tool feature_production/tools/ds_cut_fom.py (uncommitted). Events: shape-full-v12 sources
(1866), weights from yield-20fb-v1-normL/plots/normalization.json (per group, geometry); group from pdgCode.
Cut count_ds <= t, t = 0..30 step 0.2. FOM = eff_S/(a/3 + sqrt(B)), a = 3 (user definition); Punzi a/2
also in CSV. Signal CC_nue; background CC_numu + NC_nue + NC_numu; eff_S denominator = CC_nue after
production preselection. Command (LCG, lxplus926): python3 feature_production/tools/ds_cut_fom.py --run
.../mc-neutrino/yield-20fb-v1-normL --output /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features-plots/ds-cut-fom-20fb
(outputs fom_ds_cut.{pdf,png}, fom_scan.csv, summary.json, events.npz cache). Totals match audit
(CC_nue 59.10, CC_numu 133.10, NC_nue 18.06, NC_numu 40.98).
Result: optimum count_ds <= 6 (FOM 0.0713, eff_S 0.583, S 34.5, B 51.5) vs count_ds == 0 (FOM 0.0532,
eff_S 0.360, S 21.3, B 33.2). Punzi a/2 gives the same optimum. Cause: CC_numu jumps at count_ds = 7
(0-6: 0.9-1.2 events per bin; 7: 20.6 events), i.e. through-going muon hitting the 7 DS planes.
Remaining background at t = 6 is NC-dominated (NC_numu 30.0, NC_nue 10.7, CC_numu 10.9).
Next action: user decides whether to adopt count_ds <= 6 (or check signal = CC+NC nue) before rerunning yield plots.
2026-12-01: rerun with --step 0.01 (3001 points, same full-MC events.npz cache from shape-full-v12, 172682 events)
-> (deleted; superseded below). Same optimum: FOM
0.0713 constant on 6.00 <= t < 7.00 (count_ds is integer). The small-sample run shape-large-v1-ymax01 is not used.
2026-12-01: shower-features-plots/ds-cut-fom-* folders deleted by user. Canonical scan rerun from ROOT (full MC,
step 0.01) -> /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/ds-cut-fom-20fb-step001.
2026-12-01: user renamed ds-cut-fom-20fb-step001 -> shower-features/mc-neutrino/ds-cut-fom-20fb (step 0.01).
count_ds is integer, so step 1 suffices (user decision): .../mc-neutrino/ds-cut-fom-20fb-step1 (31 points, markers,
same full-MC events.npz). Optimum unchanged: count_ds <= 6.

### 2026-12-01 — Testbeam MC FOM scan: horizontal cluster 1 density fraction (svicenti)

New tool feature_production/tools/testbeam_fom_scan.py (uncommitted). Run testbeam-full-v4-run100916 (full,
594f110), all MC sources (2412 events per particle/energy). Signal MC e- (pdg 11), background MC pi+ (pdg 211),
raw MC counts (shape-only run, no exposure). Cut silvia__scifi_horizontal_cluster1_density_fraction >= t,
t = 0..1 step 0.01, same FOM eff_S/(a/3+sqrt(B)), a = 3. Sentinel -999 kept in denominators. pi 180 GeV skipped
(no e- MC). Output: <run>/fom-h-cluster1-density-fraction/{fom_scan,best_cut_vs_energy}.{pdf,png},
fom_scan.csv, summary.json, events.npz. Best t: 50 0.21, 100 0.28, 150 0.27, 200 0.22, 250 0.21 (Punzi 0.18),
300 0.21; eff_S 0.70-0.90, eff_B 0.14-0.36. FOM plateau ~0.21-0.28 at 100-150 GeV.
Next action: user to decide whether raw MC counts are the right B (vs normalizing pions to data rates).
2026-12-01: same scan on testbeam-clk500-d20-m20-run100916 (small, SciFi window -0.5 2.0), --fom-only (new option,
FOM panel only). MC events 852-1360 per particle/energy, e-/pi sizes not equal. Output
<run>/fom-h-cluster1-density-fraction/. Best t: 50 0.21, 100 0.28 (Punzi 0.21), 150 0.27, 200 0.23, 250 0.18, 300 0.21.
2026-12-01: data version (user choice: same energy, different detector). testbeam_fom_scan.py gains
--signal-family/--background-family/--signal-label/--background-label (MC rerun identical). clk500-d20-m20-run100916:
signal testbeam_data_2024 e- (W), background testbeam_data_2023_h8 pions (Fe); common energies 100 (pi+), 300 (pi-).
Output <run>/fom-h-cluster1-density-fraction-data/. Best t: 100 GeV 0.21 (eff_S 0.69, eff_B 0.048, FOM 0.073);
300 GeV 0.00 (no cut). Caveat: 87-95% of 2023 Fe pion data have sentinel -999 (no horizontal cluster 1) vs
0.1-4% of e- data, so background rejection comes mostly from cluster existence, not the cut. Not a reliable optimum.
2026-12-01: user renamed MC output to <run>/fom-h-cluster1-density-fraction-mc; data same-energy folder removed by user.
testbeam_fom_scan.py gains --pairs (signal:background energies). Data pairs (user request, from peak-vs-energy
W+Fe plot): 2024 W e- vs 2023 H8 Fe pi+ -> <run>/fom-h-cluster1-density-fraction-data-pairs/. Best t:
e100/pi100 0.21 (eff_S 0.69, eff_B 0.048), e150/pi140 0.17 (0.75, 0.057), e200/pi180 0.13 (0.87, 0.047).
No-cluster (sentinel) fraction in Fe pions 0.87-0.93 vs e- <0.01: background mostly removed by cluster existence.
2026-12-01: testbeam_fom_scan.py explicit mode (--signal-sample family:pdg:E, --background-samples list; each alone
+ combined). e- 200 GeV data (2024 W, 1500) vs pi180: pi- 2024 W (500, 39 no-cluster), pi+ 2023 Fe (1500, 1397
no-cluster), combined. Step 0.001 -> <run>/fom-h-cluster1-density-fraction-data-e200-pi180/. Best t: pi- W 0.126
(eff_S 0.88, eff_B 0.60, FOM 0.048), pi+ Fe 0.148 (0.82, 0.040, 0.094), combined 0.126 (0.88, 0.19, 0.044).
FOM within 2% of max for t ~0.07-0.15 in all three: flat optimum. Not shown in plot: 2024 W pi+ 180 (1500 events).
2026-12-01: three data trends, step 0.001 (testbeam_fom_scan.py --trend 'label|signal|bkg1+bkg2'):
<run>/fom-h-cluster1-density-fraction-data-trends-step0001/. Best t: e100/pi+100 Fe 0.201 (98%: 0.167-0.228);
e150/pi+140 Fe 0.167 (0.165-0.202); e200/(pi-180 W + pi+180 Fe) 0.126 (0.067-0.147, eff_B 0.19, dominated by W pi-).

### 2026-12-01 — other_density_fraction MC study (svicenti)

New tool feature_production/tools/other_density_fraction_study.py (uncommitted). other_density_fraction =
1 - (f_V1+f_V2+f_H1+f_H2) of silvia density fractions (same total-density denominator) = density of clusters
ranked >= 3 per view / total density, analogue of scifi_other_clusters_qdc_fraction; no reproduction needed.
Full MC shape-full-v12, weights yield-20fb-v1-normL; 6/172682 events undefined.
Output .../mc-neutrino/other-density-fraction-study/. Medians (count_ds<=6): CC_nue 0.15, CC_numu 0.48,
NC_nue 0.35, NC_numu 0.43. FOM (signal CC_nue, cut <= t, eff vs all CC_nue): presel t=0.27 FOM 0.084;
count_ds<=6 t=0.27 FOM 0.094 (eff_S 0.47, B 16.0) vs 0.071 without. Same scan on other QDC fraction:
presel t=0.36 FOM 0.092; count_ds<=6 t=0.35 FOM 0.101 (eff_S 0.39, B 8.2). Density version does not beat QDC alone.
2026-12-01: other_density_fraction yield plot like the other variables (user request: no cuts, full MC, 20 fb^-1).
Configs ~/shower-configs/histograms-other-density.yaml (include_baseline/plugin false, selection selected:'true',
one feature other_density_fraction via RDataFrame expression, 25 bins [0,1] as other QDC fraction; expression
validated vs numpy on sources 0-4, diff 0) and plotting-clean-other-density.yaml (= plotting-clean + override).
Plan (lxplus926, main checkout): python3 ~/shower-configs/write_plan.py feature_production/cli.py --dataset
mc-neutrino --plugin silvia --sample full --normalization yield --exposure-manifest ~/shower-configs/audit-20fb.json
--reuse-sources .../mc-neutrino/shape-full-v12 --hist-config ~/shower-configs/histograms-other-density.yaml
--plot-config ~/shower-configs/plotting-clean-other-density.yaml --batch --run yield-20fb-other-density-v1
(campaign 02d9dfec..., 1866 sources). Finish job HTCondor 13268460 (16 GB, 24 h), logs <run>/logs/finish/.
Status: condor_q 13268460; tail <run>/logs/finish/finish.out. Done when <run>/plots/complete.json exists;
plot at <run>/plots/1d/other_density_fraction/selected/plot.pdf. Do not modify this checkout until it finishes.
2026-12-02: DONE. Finish job 13268460 terminated normally 2026-12-01 19:04 (return 0; ranges 16:03-17:40, histograms
-19:04, plots 19:04:44). complete.json present; plot.pdf + summary.csv in <run>/plots/1d/other_density_fraction/selected/.
2026-12-02: other_density_fraction full MC normalized to 1 per class (unweighted, no cuts, 25 bins [0,1], overflow
folded). Study output dir was empty (events.npz missing), so reran other_density_fraction_study.py --run
.../yield-20fb-v1-normL --output .../mc-neutrino/other-density-fraction-study (rebuilt events.npz, summary, FOM scans);
then odf_norm1.py (copied into that dir) -> other_density_fraction_full_mc_norm1.{pdf,png}. Medians: CC_nue 0.16,
CC_numu 0.38, NC_nue 0.31, NC_numu 0.38. Pipeline-style alternative (not run): same write_plan command with
--normalization shape, no exposure manifest, new run name.
2026-12-02: other_density_fraction yield plot with count_ds <= 6 (user request). New tool
feature_production/tools/odf_cut_plot.py (uncommitted): fills from other-density-fraction-study/events.npz with the
run's resolved binning and draws with plot_comparison.draw_overlay (run plot settings). No-cut histograms validated vs
run hist_yield (max bin diff < 1e-12). Output (outside plots/ to keep its receipt intact):
yield-20fb-other-density-v1/extra-plots/other_density_fraction/count_ds_le6/{plot.pdf,plot.png,summary.csv,validation.json}.
Yields after cut (eff): CC_nue 34.46 (0.58), CC_numu 10.92 (0.08), NC_nue 10.65 (0.59), NC_numu 29.95 (0.73).
Weighted means: CC_nue 0.19, CC_numu 0.50, NC_nue 0.41, NC_numu 0.46.
Background MC note: pipeline only catalogues mc-muon = mc_muon_up.csv (15 passing-muon files, luminosity unvalidated).
No catalogue for /eos/experiment/sndlhc/MonteCarlo/NeutralHadrons (FTFP_BERT, QGSP_BERT_HP_PEN) or MuonBackground/muonDis.
2026-12-02: yield-20fb-ds-le6-density-v1 (user request: density fractions, count_ds <= 6, full MC, 20 fb^-1).
Config ~/shower-configs/histograms-density-fraction-ds-le6.yaml (selection ds_le6 'count_ds <= 6'; V1/V2/H1/H2 density
fractions + other_density_fraction, all 25 bins [0,1]); plot config plotting-clean-other-density.yaml. Plan written on
lxplus926 (this checkout) with FEATURE_DEV_SNAKEMAKE=$(cat .feature-dev-snakemake), same write_plan command as
yield-20fb-other-density-v1 with --hist-config/--run changed. Finish job HTCondor 13278911 (16 GB, 24 h, copy of the
other-density finish.sh/sub), logs <run>/logs/finish/. Status: condor_q 13278911. Done when <run>/plots/complete.json.
Do not modify this checkout until it finishes.
2026-12-03: DONE. Finish job 13278911 terminated normally 2026-12-02 19:06 (exit 0; histograms done 19:05:44, plots
19:06:08). complete.json present; plot.pdf + summary.csv for V1/V2/H1/H2 density fractions and other_density_fraction
in <run>/plots/1d/<feature>/ds_le6/ (run = /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/
yield-20fb-ds-le6-density-v1).

### 2026-12-03 — muonDIS catalogue (svicenti)

User request: background MC for shower features, starting with muonDIS. Zhibin's metadata_config.yaml uses two
2024 productions (his updated/*.csv are not readable by svicenti): cvilela
/eos/experiment/sndlhc/users/cvilela/muonDIS_prod_20240826 (620 dirs muonDIS_NNNN, each digi
sndLHC.muonDIS-TGeant4_digCPP.root ~4 GB, ~477k cbmsim entries, own geofile) and sii
/eos/experiment/sndlhc/users/sii/MC_2024/dis_Mar (single digCPP 20 GB, 767066 entries, has vetoPoint).
The older MonteCarlo/MuonBackground/muonDis (2021/2022) is not used.
New tool feature_production/tools/build_muondis_catalogue.py (uncommitted): lists only the production dir,
one row per digi file, same columns as unified_shower_features_v1 manifests, sample_type MC_muonDIS,
selection_mode direct_input, exposure_kind event_count_only, domain id 7. Test --limit 3 OK.
Full cvilela build running (lxplus926, SNDSW via feature_dev/run_export.sh), output
~/shower-configs/catalogues/mc_muondis_cvilela.{csv,report.json,log}.
Blockers before a run: (1) source_domain_id 7 / mc_muondis does not exist in convertData/source_provenance.py
SOURCE_DOMAINS (validator rejects it); changing convertData changes converter code hash and would break
--reuse-sources of shape-full-v12 from this checkout -> do it on a separate branch/worktree, agree with Zhibin.
(2) Volume: ~300M events in 620 files, one job per file reads every entry; needs a pre-filter (e.g.
convertData/filter_muonDIS.py, events with SciFi hits) or a file subset. (3) No per-event weights / exposure:
shape-only comparison until muonDIS normalisation is defined. Converter detects muonDIS by "muondis" in path
(digi_2_features.py:230): true for cvilela, false for sii dis_Mar.

2026-12-03: yield-20fb-ds-gt6-density-v1 (user request: same density fractions with count_ds > 6). Config
~/shower-configs/histograms-density-fraction-ds-gt6.yaml (= ds-le6 config, selection ds_gt6 'count_ds > 6').
Plan via write_plan.py on lxplus926 (this checkout), same command as ds-le6 with --hist-config/--run changed
(campaign 02d9dfec..., 1866 sources). Finish job HTCondor 13282692 (copy of ds-le6 finish.sh/sub, run name
replaced). Status: condor_q 13282692. Done when <run>/plots/complete.json; plots in <run>/plots/1d/<feature>/ds_gt6/.
Do not modify this checkout until it finishes.
2026-12-03 (cont.): catalogue done: 620 dirs, 602 sources, 286.8M events; 18 dirs have digi without cbmsim (listed
in mc_muondis_cvilela.report.json). User decisions: own the work (inform Zhibin afterwards), separate branch OK,
only 2024 productions (cvilela Aug 2024; older MonteCarlo/MuonBackground/muonDis excluded), subset, shape (norm 1)
first, all v12 variables. Subset mc_muondis_cvilela_sub10.csv = every 10th dir per number prefix (20,21,22,23,50,
51,52,53): 62 sources, 29.5M events. Only ~1.5% of events have SciFi hits (306/20000 in muonDIS_2001).
Worktree ../snd-ml-muondis, branch task/silvia-muondis, commit 57efc6e (domain 7 mc_muondis in
convertData/source_provenance.py; not pushed). Test 500 events: converter + silvia plugin + validator PASS.
Dataset config ~/shower-configs/datasets-muondis.yaml (= datasets.yaml, mc-muon catalogue -> sub10 CSV);
hist config ~/shower-configs/histograms-v12.yaml (= ~/histograms.yaml.shape-full-v12, selection 'selected: true',
i.e. all events incl. empty ones). Plan via write_plan.py from ../snd-ml-muondis (--dataset mc-muon --dataset-config
... --plugin silvia --sample full --normalization shape --hist-config ... --profile <htcondor profile> --run
muondis-cvilela-sub10-shape-v1), campaign 2b928bd5...; DAG via make_dag.py (source 4 GB/6 h) ->
DAGMan 13282693 (maxjobs 40). Output /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-muon/
muondis-cvilela-sub10-shape-v1. Status: condor_q -dag; tail <run>/logs/dag/production.dag.dagman.out.
Done when <run>/plots/complete.json. Normalization: MCTrack weights seen (track0/1 0.0013, track2 ~1.8e3), meaning
not yet verified; yield needs sndsw MuDIS generator weight definition + muon flux per fb^-1.
Security note: EOS muonDIS_prod_20240826/*/cvilela.cc is a world-readable Kerberos credential cache, not code.
2026-12-03: muonDIS weights (cvilela production) from sndsw sources (Zhibin's SndBuild master-local14):
shipLHC/muonDis.py makeMuDISEvents (Pythia6, nMult re-use per muon) and shipgen/MuDISGenerator.cxx.
Input FLUKA /eos/experiment/sndlhc/MonteCarlo/FLUKA/muons_down/scoring_1.8_Bfield/
LHC_-160urad_magfield_2022TCL6_muons_rock_2e8pr.root (nt: 1544492 muons, sum w 8112.9, 6201.8 for E-27>=5 GeV;
"2e8pr" = 2e8 pp collisions, to confirm). Jobs 2NNN nucleon p+, 5NNN n0; job k uses FLUKA muons [5000(k-1),5000k)
-> 310 jobs per nucleon cover the whole file; nMult = 100 (4774 muons x 100 = 477400 in job 2001).
Verified on job 2001: MCTrack[0].GetWeight() = FLUKA w (same order as FLUKA nt); MCTrack[0,1] = muon (fwd/back);
MCTrack[2..] weight = mean density x length along the muon between startZ/endZ [g/cm^2] (MuDISGenerator), ~1600-1840.
Cross sections: /eos/experiment/sndlhc/MonteCarlo/Pythia6/MuonDIS/muDIScrossSec_new.root graphs g_{13,-13}_{p+,n}
[mb] vs E (e.g. 0.0045 mb at 100 GeV, 0.011 mb at 1 TeV). Event weight for luminosity L:
W = w_mu * (sigma_inel L / N_pp_sim) / nMult * sigma_DIS(E,q,N)[cm2] * rhoL / m_N * f_N * (N_mu_FLUKA / N_mu_used),
sigma_inel L = 8e13 per fb^-1 (as in muonDis.py analyze: 8e8/s at 1e34, 1e5 s per fb^-1), m_N = 1.67e-24 g,
f_N = nucleon fraction (~0.5; Z/A of material for p), last factor = subset correction. Order of magnitude:
2.5e9 muons/fb^-1 in the FLUKA plane x P_int ~5e-3 -> ~1e7 DIS/fb^-1 before any detector requirement.
Pipeline normalises per source (lumi_per_file), not per event: per-event weights need either a weight branch
written by the converter on task/silvia-muondis or a weight file joined on (runId,eventId,eventIndex).
2026-12-03 11:10: DAGMan 13282693: 25/62 sources failed (3 attempts each) only on workers b9p36p3004, b9p36p4003,
b9p06p3703: "sndsw/latest-event_level_info_output-release was not found" (alienv on Zhibin's SndBuild), then
No module named SndlhcGeo. 36 sources running OK. Excluded these 3 nodes in <run>/logs/dag/{source,stage}.sub and in
~/shower-configs/make_dag.py (backup make_dag.py.bak-20261203). Background watcher (this chat, lxplus926) waits for
13282693 to exit and resubmits the rescue DAG (condor_submit_dag -import_env -maxjobs 40 production.dag in
<run>/logs/dag). If the watcher died: do that by hand from ../snd-ml-muondis with LCG env.
2026-12-03 (option a, user approved): per-event muonDIS weights. Worktree ../snd-ml-muondis-weight, branch
task/silvia-muondis-weight, commit e9179ef (on top of 57efc6e; not pushed). New convertData/muondis_weight.py;
digi_2_features.py writes muondis_mu_weight, muondis_mu_energy, muondis_mu_pdg, muondis_rho_l, muondis_sigma_mb,
muondis_weight_fb (events per fb^-1 per simulated event, incl. nucleon_fraction 0.5 and file_fraction) when
--muondis-nucleon is given; sources.py forwards catalogue columns muondis_*; histogram config key event_weight
(1D+2D, counts unweighted) in distributions.py / make_group_hist{,2d}.py; catalogue tool moved into the branch
(feature_production/tools/build_muondis_catalogue.py; untracked older copy remains in the main checkout).
Nucleon/muon range from directory number (2NNN p, 5NNN n, first muon 5000*(k-1)), cross-checked with
_condor_stdout where present (all 602 agree). Catalogues ~/shower-configs/catalogues/mc_muondis_cvilela_w.csv
(602; file_fraction p 0.984, n 0.964) and mc_muondis_cvilela_sub10_w.csv (same 62 files; fraction 0.1004 each).
Checks: 20k events of muonDIS_2001: 306 with SciFi hits, no zero weights, hand calculation matches (0.4387/fb^-1);
validator PASS with plugin; weighted RDF histogram integral = sum of weights; test_campaign 10/10, test_plugin
10/10, test_batch OK. Run muondis-cvilela-sub10-w20fb-v1 (hist ~/shower-configs/histograms-v12-muondis-20fb.yaml =
v12 + event_weight 'muondis_weight_fb * 20'; dataset ~/shower-configs/datasets-muondis-w.yaml; shape plots;
campaign af34ff92...), DAG from ../snd-ml-muondis-weight, bad nodes excluded -> DAGMan 13282841. Done when
<run>/plots/complete.json; hist raw_integral = expected events in 20 fb^-1. Do not modify ../snd-ml-muondis-weight
(or ../snd-ml-muondis while 13282693/rescue runs) until the runs finish.
Open: confirm N_pp_sim = 2e8 for the FLUKA file and nucleon fraction (0.5) with cvilela / production owners.

### 2026-12-03 — AFS quota full; BDT CC nue vs rest (svicenti)

work.svicenti hit 100% (40 GB) ~11:56; BDT cache write failed. du of project run dirs: testbeam runs ~32 GB
(mostly sources/). User approved deleting sources/ of testbeam-full-v2, testbeam-clk-d12-m12,
testbeam-clk500-d12-m12, testbeam-clk500-d20-m12 (histograms/plots/config kept) -> 65% used. Running jobs
(gt6 finish 13282692, muonDIS DAGs 13282693, 13282841) still running after recovery; check for quota failures.
BDT: new tool feature_production/tools/bdt_cc_nue.py (uncommitted, main checkout; tools/ not in plan code
hashes). XGBoost 2.1.3 (LCG 107), signal CC_nue vs CC_numu+NC_nue+NC_numu, v12 sources, physics weights =
yield-20fb-v1-normL scales (balanced for training), split 40/10/50 train/early-stop/test by hash of event id;
15 shower variables (slide 6 + v12, no MC truth), variant + count_ds. Run locally on lxplus926 (scratch), outputs
copied to /afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features/mc-neutrino/bdt-cc-nue-v12-v1/{shower,
shower_plus_ds}/ (roc, feature_importance, feature_importance_permutation, correlation_{signal,background},
score, summary.json, model.json). Results: shower AUC test 0.888 (train 0.895); shower+count_ds 0.916 (0.925).
Top variables (gain): cluster QDC per hit 0.51, H/V cluster1 density 0.15/0.09, SND density 0.08.

2026-12-03 14:55 status check (lxplus926): no svicenti jobs in condor_q. yield-20fb-ds-gt6-density-v1 DONE
(complete.json 12:21). muondis-cvilela-sub10-w20fb-v1 DONE (complete.json 13:53, 62/62 sources).
muondis-cvilela-sub10-shape-v1 FAILED: DAGMan 13282693 aborted 13:02, 14 done / 48 failed, rescue001 written;
watcher not running, rescue NOT resubmitted. Causes: 25 on excluded bad nodes (11:00, before exclusion), 8 converter
exit 1 on b9p36p3005, b9g18p8447, b9g18p5946 (11:22-11:38, likely same alienv issue), 14 "[Errno 39] Directory not
empty" 11:43-11:59 (AFS quota full). Quota now 74%. Leftover .N-* temp dirs in <run>/sources.
2026-12-03 14:57: user approved resubmit. Excluded b9p36p3005, b9g18p8447, b9g18p5946 in <run>/logs/dag/{source,stage}.sub
(backups *.bak-20261203b) and ~/shower-configs/make_dag.py (backup make_dag.py.bak-20261203b). Rescue DAG submitted
from <run>/logs/dag on lxplus926 with LCG_107 env: condor_submit_dag -import_env -maxjobs 40 production.dag ->
DAGMan 13283408 (USING RESCUE DAG production.dag.rescue001; 14 done, 48 sources to redo). Status: condor_q -dag
svicenti; tail <run>/logs/dag/production.dag.dagman.out. Done when <run>/plots/complete.json.

2026-12-04 09:10 status check (lxplus926): condor_q empty. muondis-cvilela-sub10-shape-v1 FAILED again: DAGMan
13283408 aborted 12-03 16:20, 33 done / 29 failed / 3 futile, production.dag.rescue002 written, no complete.json.
Done sources: 0-29, 33, 38, 39. All 29 failures ran on b9p36p* nodes (3006, 3007, 4008, 4009, 5000, 5002, 5014)
at 15:49: logs/source-N.log "ERROR: sndsw/latest-event_level_info_output-release was not found" ->
ModuleNotFoundError SndlhcGeo (alienv package missing on those nodes; same family as excluded b9p36p3004/3005/4003).
Not resubmitted. Proposed: exclude whole b9p36p* family in logs/dag/{source,stage}.sub (and make_dag.py), then
condor_submit_dag -import_env -maxjobs 40 production.dag (uses rescue002) from <run>/logs/dag with LCG_107 env.
2026-12-04 09:11: user approved. Added (regexp("^b9p36p", TARGET.Machine) =!= true) to requirements in
<run>/logs/dag/{source,stage}.sub and ~/shower-configs/make_dag.py (backups *.bak-20261204). Resubmitted from
<run>/logs/dag on lxplus926 with LCG_107 env (snakemake/envs/env_lcg.sh): condor_submit_dag -import_env -maxjobs 40
production.dag -> DAGMan 13284635 (USING RESCUE DAG production.dag.rescue002; 33 done, 32 nodes to run).
Status: condor_q -dag svicenti; tail <run>/logs/dag/production.dag.dagman.out. Done when <run>/plots/complete.json.

2026-12-04 10:20 status check (lxplus926): condor_q empty. muondis-cvilela-sub10-shape-v1 FAILED again: DAGMan
13284635 aborted 09:59:48, 41 done / 21 failed / 3 futile, production.dag.rescue003 written, no complete.json.
Not done: s32, s34-37, s40-50, s54, s55, s58, s59, s61. All 21 ran on the single node b9g18p4177 (black-hole node,
fails fast and absorbs retries): logs/source-N.log "ERROR: sndsw/latest-event_level_info_output-release was not
found" -> ModuleNotFoundError SndlhcGeo. Not resubmitted. Proposed: also exclude b9g18p4177 in
logs/dag/{source,stage}.sub and make_dag.py, then resubmit rescue003 as before.
2026-12-04 10:30: user approved. Added (TARGET.Machine =!= "b9g18p4177.cern.ch") to requirements in
<run>/logs/dag/{source,stage}.sub and ~/shower-configs/make_dag.py (backups *.bak-20261204b). Quota 78%.
Resubmitted from <run>/logs/dag on lxplus926 with LCG_107 env: condor_submit_dag -import_env -maxjobs 40
production.dag -> DAGMan 13284785 (rescue003; 41 done, 21 sources + 3 downstream to run).
Status: condor_q -dag svicenti; tail <run>/logs/dag/production.dag.dagman.out. Done when <run>/plots/complete.json.
Note: a single bad node can absorb all retries in seconds; if it fails again, check hosts in <run>/logs/source-N.log.

### 2026-12-04 — BDT v3-v5, neutral hadrons, legend N, y-axis fix (svicenti)

muondis-cvilela-sub10-shape-v1 DONE: DAGMan 13284785 (rescue003) finished 11:32, 65/65 nodes, plots/complete.json.
BDT (bdt_cc_nue.py, new options --drop/--add VAR; user's file edit = v3 FEATURES). All with --run
mc-neutrino/yield-20fb-v1-normL, events.npz copied from bdt-cc-nue-v12-v2 (cache reused when it holds all variables).
Outputs mc-neutrino/bdt-cc-nue-v12-v{3,4,5}/ + .log. AUC test weighted shower / shower+count_ds:
v2 (10 vars) 0.8821/0.9107; v3 (file: V1/H1 frac, other frac, total clusters, SciFi hits, V1/H1 station) 0.8788/0.9080;
v4 = v3 + V cluster1 density 0.8807/0.9097; v5 = v2 minus V1/H1/other density fractions 0.8813/0.9102.
Legend N: commit 358ebb7 (this branch): plot.legend_entries: true -> label ", N=<valid_entries>" (1D only).
y-axis: unit-area ymax = 1.35 x tallest curve (from e7e1add); muonDIS branches had max(ymax,1)*1.35.
Merged task/silvia-shower-algorithm into task/silvia-muondis (28db11c) and task/silvia-muondis-weight (1ac1fd9)
(conflict build_muondis_catalogue.py: kept weighted version); converter code unchanged, so sources reusable.
Replots (reuse sources, new hist+plots): plot configs ~/shower-configs/plotting-muondis{,-unweighted}.yaml.
- mc-muon/muondis-cvilela-sub10-w20fb-v2 from ../snd-ml-muondis-weight, finish job HTCondor 13285015.
- mc-muon/muondis-cvilela-sub10-shape-v2 from ../snd-ml-muondis, finish job HTCondor 13285346.
  Plans: write_plan.py with FEATURE_DEV_SNAKEMAKE=$(cat .feature-dev-snakemake) and --profile
  /afs/cern.ch/work/s/svicenti/venvs/shower-snakemake-9.17.2-lcg107/profiles/htcondor (other worktrees lack the
  saved profile files). Status: condor_q <id>; tail <run>/logs/finish/finish.out. Done when <run>/plots/complete.json.
Neutral hadrons: worktree ../snd-ml-neutral-hadrons, branch task/silvia-neutral-hadrons (32fab5c + merge d1a89f4):
source domain 8 mc_neutral_hadron, dataset mc-neutral-hadron, tool build_neutral_hadron_catalogue.py.
Catalogue ~/shower-configs/catalogues/mc_neutral_hadron_ftfp_e10k.csv: FTFP_BERT, neutrons (2112) + K0L (130),
bins 5_10..150_200 (no _highstat), ~10k events per bin (max 100 files/bin; neutrons >100 GeV only 1000/bin since
10 events per file), 581 sources, groups nh_neutron / nh_k0l. Test 300 events neu_50_60: converter + validator PASS,
94% with SciFi hits. Run mc-neutral-hadron/nh-ftfp-e10k-shape-v1 (shape, hist v12, plotting-neutral-hadron.yaml,
dataset ~/shower-configs/datasets-neutral-hadron.yaml), DAG make_dag.py --source-hours 3 -> DAGMan 13285016.
Status: condor_q -dag svicenti; tail <run>/logs/dag/production.dag.dagman.out. Done when <run>/plots/complete.json.
Known: feature_production/tests/test_root_plots.py fails to import (circular 'from cli import find_snakemake'),
independent of these changes; test_campaign 10/10 OK in main checkout and NH worktree.
Next: check the three jobs; then ask which mc-neutrino runs to replot with N in the legend.
2026-12-07 status check (lxplus926): NH DAGMan 13285016 FAILED 2026-12-04 12:07 (181 done, 400 failed,
3 futile; rescue production.dag.rescue001; no plots/). All 400 failures = the 100_150 and 150_200 bins (neutrons
and K0L, 100 sources each); all bins <=100 GeV OK. Error in digi_2_features.py:219 init_event_geometry:
Scifi::InitEvent(SNDLHCEventHeader*) 'could not convert argument 1'. Cause: those input files (created Mar 2023)
have only FairEventHeader in branches EventHeader/EventHeader. (no SNDLHCEventHeader); files <=100 GeV
(Aug 2023) have SNDLHCEventHeader. Checked with ROOT in run_export.sh env on neu_90_100/10 vs neu_100_150/10.
Fix (uncommitted, worktree ../snd-ml-neutral-hadrons): feature_dev/sources.py routes MC_neutral_hadron to
convertData/digi_2_features_mc_muon.py (existing legacy FairEventHeader wrapper, now allows MC_neutral_hadron);
test added in feature_dev/tests/test_sources.py (17/17 OK, LCG_107). sndsw source: without InitEvent
eventHeader=0 -> default alignment tag "" (= position tag selected for MC runId>=1e5).
Rescue DAG NOT usable: plan.json stores code sha256 and worker check_code refuses changed code -> new plan needed.
2026-12-07 local tests (lxplus926, run_export.sh SNDSW env, plugin.json of v1, 200 events max):
(a) wrapper on FTFP neu_100_150/10: exit 0, 'Legacy MC FairEventHeader detected', 10 events (10/file), features filled.
(b) neu_90_100/10, normal converter vs InitEvent skipped: 453 branches x 200 events identical -> skipping InitEvent
does not change MC features. Test files deleted afterwards.
Committed 8a53c0f on task/silvia-neutral-hadrons (user OK). Run mc-neutral-hadron/nh-ftfp-e10k-shape-v2 (lxplus926,
LCG env, from ../snd-ml-neutral-hadrons): FEATURE_DEV_SNAKEMAKE=<main checkout .feature-dev-snakemake> python3
~/shower-configs/write_plan.py feature_production/cli.py --dataset mc-neutral-hadron --dataset-config
~/shower-configs/datasets-neutral-hadron.yaml --plugin silvia --sample full --normalization shape --hist-config
~/shower-configs/histograms-v12.yaml --plot-config ~/shower-configs/plotting-neutral-hadron.yaml --profile <htcondor
profile> --run nh-ftfp-e10k-shape-v2 (581 sources; plan differs from v1 only in code/commit-derived fields);
make_dag.py <run> ../snd-ml-neutral-hadrons --source-hours 3; condor_submit_dag -import_env -maxjobs 40 -> DAGMan
13299496 (2026-12-07 11:23). Status: condor_q -dag svicenti; tail <run>/logs/dag/production.dag.dagman.out.
Done when <run>/plots/complete.json. v1 dir kept until v2 succeeds (user to decide deletion).
BDT v6 = v4 minus V cluster1 station (--add silvia__scifi_vertical_cluster1_density --drop
silvia__scifi_vertical_cluster1_station; 7 vars): AUC test weighted 0.8800 / +count_ds 0.9090. Output bdt-cc-nue-v12-v6/.
BDT v7 = v6 minus scifi_cluster_total_count (--add silvia__scifi_vertical_cluster1_density --drop
silvia__scifi_vertical_cluster1_station scifi_cluster_total_count; 6 vars). Output bdt-cc-nue-v12-v7/ (AUC in .log).
2026-12-04: testbeam BDT e vs pi (user: train on half MC, test MC + data, keep 2023 H8). New tool
feature_production/tools/bdt_testbeam.py (uncommitted): v7 variables (+count_ds variant), E in [100,200] GeV,
MC 2024 W train 40% / early stop 10% / test 50%, equal weight per (class, energy). Input sources of
testbeam-full-v4-run100916 (257 sources used; skip non-numeric temp dirs). Output
shower-features-testbeam/testbeam/bdt-testbeam-e-pi-100-200-v1/{shower,shower_plus_ds}/ + .log.
MC test AUC 0.9885 (train 0.9946); data AUC: e200/pi180 2024 W 0.948, e150/pi180 W 0.864, e100 W/pi100 Fe 0.352,
e150 W/pi140 Fe 0.762, e200 W/pi180 Fe 0.912. At the cut giving 90% MC-test e efficiency: data e 100/150/200 pass
0.0/0.002/0.03. Cause: strong data/MC disagreement in inputs (medians, e: V1 density MC 1.0e4-2.0e4 vs data
2.4e3-5.6e3, count_ds MC 72-100 vs data 19-29; pi180: count_scifi MC 38 vs data 156, V1 density 6 vs 30).
The MC-trained BDT does not transfer to data. Open: understand the MC/data difference before using MC training,
or train on data with beam labels (contamination).
2026-12-09: BDT score vs V cluster 1 density, 2D, MC and data separately (request pasted by user). New tool
feature_production/tools/bdt_score_vs_density.py (uncommitted): reuses bdt-testbeam-e-pi-100-200-v1/events.npz and
<variant>/model.json (no retraining); MC test half vs data 2024 W; e100/150/200, pi180; also V density fraction.
Command (LCG_107, lxplus926): python3 feature_production/tools/bdt_score_vs_density.py --bdt
/afs/cern.ch/work/s/svicenti/snd-ml-outputs/shower-features-testbeam/testbeam/bdt-testbeam-e-pi-100-200-v1
Output <bdt>/{shower,shower_plus_ds}/score_vs_density/{score_vs_vertical_cluster1_density{,_fraction}_{mc,data}.{pdf,png},correlation.csv}.
Spearman (shower, density) MC e100/150/200/pi180 0.70/0.72/0.60/0.58; data 0.29/0.57/0.36/0.26.
Density fraction: MC 0.53/0.58/0.37/-0.07, data ~0 for e. Data density has a sharp upper edge at ~1e4 in all
samples (MC e reaches 3e4): possible saturation/cap in data, to check.
2026-12-09: BDT diagnostics for Zhibin (feature importance, confusion matrix, learning curve, all versions). New tool
feature_production/tools/bdt_diagnostics.py (uncommitted): no retraining; evaluates saved model.json with the first k
trees on the same hash splits; writes learning_curve, confusion_matrix (score >= 0.5), diagnostics.json in each
<version>/<variant>/, plus importance_vs_version_{shower,shower_plus_ds} in mc-neutrino/bdt-diagnostics-summary and
testbeam/bdt-diagnostics-summary. Reproduced test AUCs match summary.json for all versions. v1 had no events.npz:
rebuilt bdt-cc-nue-v12-v1/events.npz (15 vars) from yield-20fb-v1-normL with bdt_cc_nue.load.
Findings: test AUC plateaus after ~200 trees; train keeps rising (gap 0.008 testbeam, 0.01-0.017 cc_nue), test never
degrades -> mild memorisation, no harmful overfit. Confusion at 0.5 (cc_nue, all versions): CC_nue 0.78-0.79 pass,
CC_numu 0.17-0.18, NC_nue 0.29-0.30, NC_numu 0.18. Bundle for sharing:
/afs/cern.ch/work/s/svicenti/snd-ml-outputs/bdt-diagnostics-bundle-20261209{,.zip} (103 files, README.txt).
AFS work ACL gives others only 'l': the bundle must be sent (zip) or put on CERNBox; not in git.

### 2026-12-10 — Testbeam per-energy SciFi data windows + 7 p.e. threshold (svicenti)

User request (table from 25th Collab Meeting, indico 1684413): data timing windows per geometry/energy from
column "New MC + 7pe", applied per energy to all catalogue runs (catalogue unchanged); MC window fixed -0.5 2.0;
SciFi hit threshold GetSignal(0) >= 7 p.e. on data and MC. Table "0.5-X" read as [-0.5, X] cycles.
Code in ~/snd-ml-testbeam (task/silvia-testbeam-plots, uncommitted, on top of bcd95d8):
convertData/scifi_timing.py (--scifi-min-signal-pe, load_data_window_table/source_settings/filter_signal;
min_signal_pe enters effective policy only when set, so old products still validate), digi_2_features.py and
digi_2_hits3D.py (threshold right after selectHits, both converters), feature_production/cli.py
(--scifi-data-window-table -> per-job scifi_timing; table stored in plan.json), new table
feature_dev/scifi_windows/testbeam_new_mc_7pe_v1.yaml, test in feature_production/tests/test_scifi_timing.py.
Tests (lxplus926, LCG_107): test_scifi_timing 7/7, test_campaign, test_testbeam_validation, test_batch OK;
test_scifi_timing_sndsw OK (run_export.sh). Pre-existing, unrelated: test_plugin
test_inherited_baseline_outputs_not_exported fails also on clean tree; convertData shard test uses /tmp/zhibin.
Dry assignment over the testbeam catalogues verified: Fe 2023 100/140/180/300 -> 1.9/2.0/2.1/2.2 (240 GeV not
in catalogue); W 2024 e- 100/150/200/250/300 -> 2.0/2.0/2.0/2.1/2.2 (200/250/300 use catalogue runs
100902/100904/100905, not table runs 100924/100931/100926); W 2024 e- 50 and pi+-180 not in table -> -0.5 2.0.
Not submitted. Next action: user OK to commit, then plan run, e.g. testbeam-7pe-run100916 with
--scifi-data-window-cycles -0.5 2.0 --scifi-mc-window-cycles -0.5 2.0 --scifi-min-signal-pe 7
--scifi-data-window-table feature_dev/scifi_windows/testbeam_new_mc_7pe_v1.yaml (write_plan.py + make_dag.py as before).
2026-12-10 (cont.): committed 348d4ee in ~/snd-ml-testbeam (task/silvia-testbeam-plots, not pushed).
Plan testbeam-full-7pe-run100916 (489 sources; full, default hist/plot settings as full-v4; windows table + MC
-0.5 2.0 + --scifi-min-signal-pe 7; FEATURE_DEV_SNAKEMAKE=<venv shower-snakemake-9.17.2-lcg107>/bin/snakemake).
Smoke test source 76 (e- 50 GeV run100932, 26 events) locally: converted + validated, but SciFi hits/event
14.2 (v4) -> 0.3. v4 per-hit QDC = GetSignal(0): MC median 2-5 (p90 <= 5.2), W data 1.4-6.3 (p90 ~7-8),
Fe data 0.25-1.5. So '>= 7' on GetSignal(0) removes nearly all hits; "7pe" in the slide is probably the
MC digitisation threshold of "New MC", not an offline hit cut -> to clarify with slide author.
User decision: run both. Second plan testbeam-full-windows-run100916 (same, no p.e. cut).
DAGs (make_dag.py defaults: source 4 GB/6 h retry 2) submitted lxplus926 11:35, LCG env,
condor_submit_dag -import_env -maxjobs 40: 7pe -> DAGMan 13305747; windows -> DAGMan 13305788.
Status: condor_q -dag svicenti; tail <run>/logs/dag/production.dag.dagman.out. Done when <run>/plots/complete.json.
Next: on both runs (LCG, from ~/snd-ml-testbeam) plot_testbeam_by_energy.py <run> and
fit_testbeam_peaks.py <run> --min-x-fraction 0.02 --combined-data; compare with testbeam-full-v4-run100916.
Do not modify ~/snd-ml-testbeam while these DAGs run (worker check_code).
2026-12-10 15:20: AFS work quota 98% -> testbeam 7pe/windows DAGs lost sources (7pe 37 failed, windows 23; Errno 39
temp cleanup). Freed AFS (sources/ of testbeam-full-v3-gap1, small-v1, small-v2 deleted, user OK) -> 88%.
Plan: when both DAGs exit, resubmit (rescue DAG) from <run>/logs/dag: condor_submit_dag -import_env -maxjobs 40 production.dag.
MC width study moved to worktree ~/snd-ml-cluster-width (task docs/tasks/active/cluster-width.md there).
2026-12-10: sources/ of testbeam-clk500-d20-m20 deleted (user OK; no plan reuses it; plots/histograms kept).
2026-12-11: AFS full again (97%) -> 7pe rescue001 left s103 failed, windows 30 failed (quota). sources/ of
testbeam-full-v4-run100916, -windows-, -7pe- moved to /eos/user/s/svicenti/snd-ml-outputs/shower-features-testbeam/
testbeam/<run>/sources (cp -a, names+sizes verified: 1924/1836/1952 files), AFS path is now a symlink -> AFS 51%.
Rescue DAGs resubmitted ~10:05 (see condor_q -dag); then plot_testbeam_by_energy.py + fit_testbeam_peaks.py.
2026-12-11: testbeam-full-7pe-run100916 DONE 11:51 (rescue002), testbeam-full-windows-run100916 DONE 13:58 (rescue001).
plot_testbeam_by_energy.py and fit_testbeam_peaks.py --min-x-fraction 0.02 --combined-data run on both (~/snd-ml-testbeam
348d4ee, LCG) -> <run>/plots-by-energy, <run>/peak-vs-energy. testbeam-full-v4-run100916 never produced histograms/plots
(DAG left at rescue001), so comparison uses testbeam-full-v2 (-0.5 1.2) and clk500-d20-m20-run100916 (-0.5 2.0, small).
e- W data/MC of means: windows run ~ d20-m20 (count_scifi 0.66-0.85, H density fraction 0.75-1.03); 7pe run:
count_scifi 0.44-1.74, qdc 0.95-5.9, V cluster1 density fraction 0.04-0.65 (threshold removes most MC hits).
2026-12-14 SciFi MC threshold: default 3.5 p.e. = run_digiSND.py -ts/--thresholdScifi (default 3.5) -> Scifi/nphe_min;
applied in sndsw shipLHC/sndScifiHit.cxx (ly_total > nphe_min sets flag; isValid() false below). MC GetSignal(0) is QDC =
A*Npix+B (A~0.172, B~-1.31, smeared). So the 7pe run cut (GetSignal(0) >= 7) is ~48 p.e. in MC, NOT 7 p.e.
7 p.e. in MC QDC ~ -0.11. testbeam-full-7pe-run100916 results are therefore not a 7 p.e. threshold.
2026-12-14 fit_testbeam_peaks.py (~/snd-ml-testbeam, uncommitted): data-vs-MC lower pad now (MC - Data)/Data (ref line 0, err = (m/d)*sqrt((de/d)^2+(me/m)^2)). Regenerated peak-vs-energy of testbeam-full-{windows,7pe}-run100916 (--min-x-fraction 0.02 --combined-data).
2026-12-14 fit_testbeam_peaks.py DEFAULT_FEATURES += density_sndsw_scifi (uncommitted); reran on testbeam-full-{windows,7pe}-run100916 -> peak-vs-energy/selected/density_sndsw_scifi/.
2026-12-14 testbeam cluster-1 width: cherry-picked 508da77 onto task/silvia-testbeam-plots -> a772f20 (schema conflict:
kept both blocks). test_plugin: only pre-existing failure. Plans (same commands as windows/7pe + --feature-root
/eos/user/s/svicenti/snd-ml-outputs/shower-features-testbeam): testbeam-full-windows-width-run100916 DAGMan 13339429,
testbeam-full-7pe-width-run100916 DAGMan 13339430 (489 sources each, sources on EOS). fit_testbeam_peaks.py
DEFAULT_FEATURES += H/V cluster1 width (uncommitted). Next: when done, plot_testbeam_by_energy.py <run> and
fit_testbeam_peaks.py <run> --min-x-fraction 0.02 --combined-data. 7pe cut is QDC>=7 (~48 p.e. in MC), see above.
2026-12-14 testbeam QDC per hit binning: observed-extent range reaches ~3184 (rare outliers) -> 65-wide bins, all in first
bin. Config ~/shower-configs/histograms-tb-qdc-per-hit.yaml (scifi_cluster_qdc_per_hit + silvia__ version, range [0,10],
50 bins, overflow folded; like MC neutrino 0.26-9.9). Reuse of testbeam-full-windows-run100916 sources impossible (plugin
spec changed with width; worktree at 348d4ee rejected: plugin). User OK: when testbeam-full-{windows,7pe}-width-run100916
finish, light runs from ~/snd-ml-testbeam (a772f20) --reuse-sources <width run> --hist-config histograms-tb-qdc-per-hit.yaml
--dataset-config/window table as in the width plans; then plot_testbeam_by_energy.py on them.
2026-12-14 talk: Conclusions + open question merged into one slide (sections/05_takeaways.tex, new macro \takeawaysmall in 00_macros.tex; notes takeaways+question on that slide). Rebuilt main.pdf (latexmk -g), no overfull. Uncommitted.
2026-12-15 talk edits (uncommitted): slide 2 conclusion removed; slide 5 adds W1, no 'new'/'for comparison'/bottom line; slide 7 SND density linear (v13 snd-density-all), log bullet removed; slide 8 DS line removed; slide 9 f_other label; new width slide; slide 11 Method removed; new slides windows table, SND 100 GeV, fit (SND 100 GeV, replaces old 250 GeV fit), SND peak vs E. Backup of sections in scratchpad talk-bak-1215. Open: slide 10 changes; place of 'Initial discrepancy' and 'wider window' slides.
2026-12-15 talk edits (b) done
2026-12-15 talk: slide 17 right plot = mean f1 profile (2D page 2). Backup: old 3 H-density sixgrids (1.2/2.0 cc, run 100980/100916) replaced by H density, H density fraction, H width per energy from testbeam-full-windows-width-run100916 (figures/backup/win_{hdens,hfrac,hwidth}_1..6). main-20261215.pdf = copy of main.pdf for the IDE viewer.
2026-12-15 talk: slide 11 neutral hadrons only; new slide 12 muon DIS (H f1 + mean profile from muondis-cvilela-sub10-w20fb-v2 2D page 2). 40 pages.

## 2026-12-15 — BDT wH2 in the talk + test-beam BDT wH2
- bdt_testbeam.py: new `--variables {v7,wH2}` (default v7).
- Test-beam BDT wH2 on testbeam-full-windows-width-run100916 (new per-energy data windows):
  $O/shower-features-testbeam/testbeam/bdt-testbeam-e-pi-100-200-wH2 (log alongside). MC AUC 0.988;
  data e100 W / pi100 Fe 0.850 (v1: 0.352); data e passing 90% MC-e cut 48/65/80% at 100/150/200 (v1: 0/0.2/3%).
- Comparison run (v7 variables, new windows): bdt-testbeam-e-pi-100-200-v7-windows (running, lxplus926).
- Talk: 04_bdt.tex, 99_backup.tex (table + wH2 score/ROC/importance + correlations), 05_takeaways.tex, notes updated.
- Next: when v7-windows finishes, state in talk whether the improvement comes from the windows or from the width.
- v7-windows done: data e100/pi100 Fe AUC 0.864, data e pass 48/65/84% -> gain is from the new timing windows, not the width. Stated on slide 24 and conclusions.

## 2026-12-15 — neutral hadrons with width + other density (talk slide 12)
- v2 sources have no width (plugin before 508da77) -> cherry-picked 508da77 onto task/silvia-neutral-hadrons as b89799a.
- Run mc-neutral-hadron/nh-ftfp-e10k-shape-v3-width from ~/snd-ml-neutral-hadrons (same command as v2, hist
  ~/shower-configs/histograms-neutral-hadron-width.yaml: H f1, other density fraction, V/H width; shape), make_dag --source-hours 3.
- Submitted lxplus926: DAGMan 13363188 (581 sources, on AFS). Next: add H width + other density distributions to slide 12.

## 2026-12-21 — Zhibin's study plan, section 2 (section 1 to be ignored, user)
- Script feature_production/notes/single_feature.py (uncommitted). Run lxplus926, LCG env, --run mc-neutrino/yield-20fb-v13-width-all,
  output mc-neutrino/study-section2 (events.npz cache, roc, distributions, ranking.csv, validity.csv, summary.json, run.log).
- Sample after 0<=DS<=6: 25,224 CC nue / 27,793 NC (2 NC invalid, common sample). Test half S/B 12548/13938.
- Held-out AUC / NC at 70% signal: QDC per hit 0.881/9.7%, H width 0.881/10.6%, V width 0.883/10.7%, D 0.878/10.9%,
  V frac 0.773/29.1%, H frac F 0.700/38.1% (bootstrap errors ~0.002 AUC, ~0.3-0.6% NC). Exploratory label.
- Next: section 3 (conditional AUC of F, width, QDC per hit in D intervals) on the same events.npz.
- 2026-12-22 section 3: feature_production/notes/density_matched.py (uncommitted), output mc-neutrino/study-section3 (held-out half).
  Conditional AUC within D bins of 1000 (D control 0.501): QDC per hit 0.659, V width 0.602, H width 0.589, V frac 0.584, H frac F 0.553.
  Six intervals: last one (D>=25000) has only 127 NC on dev (<200): consider merging with 20000-25000.
  Next: section 4 (A: D alone, B: X alone, C: D and X) starting with F, then QDC per hit and width.
- 2026-12-22 section 3 rerun with 5 D intervals (last = D>=20000, 502 NC on dev).
- Section 4: feature_production/notes/combined_cut.py (uncommitted), output mc-neutrino/study-section4. Held-out NC at 70% signal,
  A (D alone) 10.9%: F -> C 10.9% (+0.2% [-0.7,1.0]); V frac -0.5% [-2.5,1.8]; H width +2.3% [-1.5,5.8]; V width +1.1% [-0.6,2.8];
  QDC per hit -> C 9.2%, +15.3% [10.9,19.0] (B alone 9.7%). Only QDC per hit gives an established gain (MC only; testbeam QDC/hit data ~2x MC).
  Next: section 5 (cutflow at 20 fb^-1 with frozen cuts) for D+QDC per hit (and D+F for reference).
- 2026-12-23 section 5: feature_production/notes/cutflow.py (uncommitted), output mc-neutrino/study-section5
  (--events study-section2/events.npz --section4 study-section4/summary.json). Yield at 20 fb^-1 = full valid yield x held-out eff.
  Common valid 0-6 DS: CC nue 34.46, NC nue 10.65, NC numu 29.96, CC numu 10.92 (matches Zhibin's table).
  A (D>=14050): 24.29 / bkg 5.18 (NC nue 1.80, NC numu 2.73, CC numu 0.65), purity 0.824.
  QDC B: 24.39 / 4.72, purity 0.838. QDC C (D>=11558, QDC>=4.02): 24.31 / 4.41 (1.51, 2.35, 0.54), purity 0.847.
  F C: identical to A (24.28 / 5.17). CC numu leakage also decreases with QDC. Bootstrap errors ~0.04-0.15 events.
  Next: ask user about committing cutflow.py and about section 6 (BDT comparison).
- 2026-12-23 section 5 committed/pushed (0e9e907). Section 6: feature_production/notes/bdt_compare.py (uncommitted), run lxplus926
  (nohup, LCG env), output mc-neutrino/study-section6 (new events.npz with baseline vars read from EOS, ~10 min).
  Baseline = D, SciFi hits, SciFi QDC, total cluster count, cluster QDC per hit, QDC asymmetry V/H, other clusters QDC fraction, DS hits.
  Clustering = silvia__ V/H cluster1 density, V/H f1, other density fraction, V/H width, V/H station. Same events (0-6 DS, NaN missing),
  train<0.4 / valid 0.4-0.5 (early stopping) / test>=0.5, identical hyperparameters (depth 4, lr 0.05, seed 1).
  Test AUC / NC at 70%: BDT1 0.898/8.62%, BDT2 0.892/9.72%, BDT3 0.901/8.55%, BDT1+F 0.899/8.69%; cut D alone 10.92%.
  Paired bootstrap NC reduction vs BDT1: BDT3 +0.9% [-2.3,+3.3], BDT1+F -0.7% [-2.7,+1.3], BDT2 -12.7% [-18.1,-8.0].
  -> clustering adds no significant gain once QDC per hit and D are in the BDT; QDC per hit dominates permutation importance.
