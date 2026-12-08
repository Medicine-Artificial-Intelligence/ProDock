# ProDock experiment protocols

Complete the [environment setup](../../REPRODUCIBILITY.md#set-up-the-environment) and run commands from the repository root. Input paths beginning with `data/` are relative to `$STUDY`. Use a fresh output directory for each run.

## Receptor preparation, docking and pose recovery

For §3.1.1 (S4), run one receptor chain or all 58 from `data/preparation.zip`. The setup supplies Meeko’s `mk_prepare_receptor.py` and Open Babel’s `obabel`. Each case uses one CPU thread and a 900-second timeout.

```bash
python "$STUDY/prepare.py" --pdb 6CEP --out "$RUNS/prep-example"
python "$STUDY/prepare.py" --out "$RUNS/prep-58"
```

For §3.1.2 (S5) and the EGFR screens (§3.4), select a panel from `data/docking.zip`. The archive includes prepared inputs, docking boxes and task settings. Both crystallographic panels also include reference ligands, atom maps and saved poses.

| Panel passed to `dock.py` | Intended tasks | Search conditions |
| --- | ---: | --- |
| `heldout` | 234 | 39 complexes × three seeds × two engines. Smina and QuickVina 2, exhaustiveness 8, up to five poses, one CPU per task. The 12 development and 39 evaluation IDs are in `split.json`. |
| `fresh` | 72 | 24 separately selected complexes × three seeds. Smina, exhaustiveness 64, up to 20 poses, eight CPUs per task. |
| `egfr1000` | 3,000 | 1,000 compounds × 6WA2, 7ZYM and 5UGA. Smina, seed 42, exhaustiveness 64, up to 20 poses, eight CPUs. The 39 preparation or format failures have no engine input. |
| `egfr48` | 432 | 48 compounds × 2RGP, 9FRD and 7U99 × three seeds. The Vina Python backend uses Vinardo scoring, exhaustiveness 64 and up to 20 poses. |

Install Smina or QuickVina 2 on `PATH`, or pass the executable with `--smina` or `--qvina`. Both crystallographic panels use seeds 42, 43 and 44. Calculate heavy-atom RMSD in the receptor frame using the supplied atom maps and ligand symmetries. [Smina](https://sourceforge.net/projects/smina/) · [QuickVina](https://github.com/QVina/qvina) · [Engine hashes](../../prodock/dock/binary/manifest.json)

```bash
python "$STUDY/dock.py" heldout --task heldout_1I2L_qvina_42 --out "$RUNS/one-search"
python "$STUDY/poses.py" heldout --runs "$RUNS/one-search"

# Each command below performs every intended search in that panel.
python "$STUDY/dock.py" heldout --all --out "$RUNS/heldout"
python "$STUDY/dock.py" fresh --all --out "$RUNS/fresh"
python "$STUDY/poses.py" heldout --runs "$RUNS/heldout"
python "$STUDY/poses.py" fresh --runs "$RUNS/fresh"
python "$STUDY/dock.py" egfr48 --all --out "$RUNS/egfr48"
python "$STUDY/dock.py" egfr1000 --all --out "$RUNS/egfr1000"
```

Each task writes its status to `result.json`. Engine calls also produce `engine.log`. The table gives recovery at RMSD ≤2 Å across all intended runs.

| Panel | Engine | Rank 1 | Best returned |
| --- | --- | ---: | ---: |
| 39 held-out complexes | Smina | 25/117 | 37/117 |
| 39 held-out complexes | QuickVina 2 | 25/117 | 38/117 |
| 24 new complexes | Smina | 27/72 | 55/72 |

### Agreement among RMSD backends

Compare the 50 archived pose pairs using the RDKit, PyMOL and Open Babel backends installed during setup. All 50 agreed within 0.0001 Å using shared atom maps. With Open Babel's native mapping, 35 of 50 met the tolerance.

```bash
python "$STUDY/rmsd_backends.py" --out "$RUNS/rmsd-backends"
```

### Paired GNINA rescoring

For §3.1.3 (S5), use the 1,120 saved poses from the 63 Smina runs that returned candidates. All 72 intended runs count toward recovery.

Use the GNINA 1.3.3 executable installed with ProDock. To select another copy explicitly, pass its path with `--gnina`. The driver scores the full panel on CPU with the default CNN, one thread and seed 42. [GNINA 1.3.3 release](https://github.com/gnina/gnina/releases/tag/v1.3.3)

```bash
gnina --version
python "$STUDY/cnnscore.py" --all --out "$RUNS/cnn-1.3.3-all"
```

Each task writes a CSV with the new and archived scores and a JSON file with the executable version, hash and command. For a single ensemble, use `--first` and a fresh output directory.

To reproduce the recorded scores, use the original GNINA 1.1 executable (build `master:e4cb380+`, SHA-256 `cd5f12d88f63bef2f637ef183beb24f1620ba97944d88173b76fbd373e46d84f`). The replay checks each CNNscore within 0.0001 of its archived value.

```bash
python "$STUDY/cnnscore.py" --all --replay-1-1 --gnina gnina-1.1 --out "$RUNS/cnn-1.1-replay"
```

## EGFR application and database checks

Run the [five EGFR queries](../../REPRODUCIBILITY.md#query-the-egfr-screen) on the bundled records (§3.4.1, S7). Each answer is checked against the raw-file analysis. For coordinates, event geometry and timings, use the full database described below.

| Query | Expected result |
| --- | --- |
| Q1 | CHEMBL1090360 and CHEMBL583403 meet both the top-decile and Met793 hinge criteria in 6WA2 and 5UGA. |
| Q2 | 214 compound–receptor pairs have a top-decile rank-1 score and a measured profile without the hinge contact. |
| Q3 | 306 compounds differ in hinge-contact status between the two structures. |
| Q4 | The union of selected compounds retrieves 659 assay-record IDs. Individual activity records retain their assay context. |
| Q5 | Three compounds fail preparation and ten fail the format check. The query also retrieves stereochemistry, minimization, acrylamide and native-control flags. |

For §3.2 (S4, S6), test database round trips, injected failures and checkpoint recovery.

```bash
python "$STUDY/identity.py"
python Data/validation/integrity_experiments.py --output "$RUNS/integrity"
python Data/validation/revision_audit.py --sizes 1000 10000 --output "$RUNS/synthetic"
python -m pytest -q Test/dock/test_pool_cancellation.py Test/dock/test_scheduler.py -k 'signal_preserves or killed_scheduler'
```

`identity.py` checks both stored protocol histories. Of 35 shared pose keys, 31 have different coordinates or scores. To repeat the eight-task Smina restart experiment on Linux, run the four interruptions and compare the outputs in `engine_summary.json`.

```bash
python "$STUDY/restart.py" --smina smina --out "$RUNS/restart-study"
```

## Compound ranking from scores and contacts

For §3.4.3–3.4.4 (S7), use the labels and splits in `data/ranking.json.gz`. ESR1 uses 3,089 training and 819 validation compounds. EGFR uses nested folds. Each model takes either the native score or binary residue contacts.

```bash
# Quick native-score results for all platforms and receptors, including the EGFR-48 hinge rule.
python "$STUDY/ranking.py" all --raw-only

# Exercise both packaged ESR1 models, then refit using the original training split.
python "$STUDY/ranking.py" esr1_prodock
python "$STUDY/ranking.py" esr1_prodock --refit

# Rebuild the paper's GB score and contact comparisons across all nine evaluations.
python "$STUDY/ranking.py" all
```

For the 48-compound EGFR counterscreen on 2RGP, both native and hinge-rule rankings yield ROC-AUC 0.4954. Compare predictions with `data/predictions.json.gz`. The archived `models.py` defines the 2,000 paired, class-stratified bootstrap draws (seed 20261207). The DockM8 validation uses the stock SDF/Gypsum workflow with the original training features. [LIT-PCBA](https://drugdesign.unistra.fr/LIT-PCBA/) · [ESR1 assay](https://pubchem.ncbi.nlm.nih.gov/bioassay/743080) · [EGFR assay](https://www.ebi.ac.uk/chembl/explore/assay/CHEMBL4038017)

## ESR1 from ligand preparation through export

For §3.4.2 (S7), use the validation SMILES, 2D SDF, labels, prepared 5UFX_A receptor and box in `data/esr1-inputs.zip`. Each platform prepares its own ligands. All use GNINA 1.3.3 with Vina scoring and CNN off (CPU, seed 1, exhaustiveness 16, up to 20 poses). Allocate six cores per workflow, one CPU per engine call and a one-hour timeout. The box center is (−2.32, −30.82, 21.83) Å and its size is (18.70, 21.93, 23.70) Å.

The original runs used the upstream GNINA executable with SHA-256 `3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172`. The ProDock wheel changes the executable’s library search path, which gives the installed copy a different checksum. Use that same copy across all three platforms. [GNINA build details](../../prodock/dock/binary/GNINA-NOTICE.md)

Activate the corresponding Python environment before each platform command. Set `REPORT_PY` in the ProDock environment for the shared analysis. Use EasyDock 1.3 and DockM8 v1.1.1 with their upstream dependencies. [EasyDock](https://github.com/ci-lab-cz/easydock/tree/d6b0793aa855dc8ec24f09cd6eced50f44796789) · [DockM8](https://github.com/DrugBud-Suite/DockM8/tree/3b765ea1122d01b6d3484ea25ec789f4456d8f8a) · [Gypsum-DL](https://github.com/durrantlab/gypsum_dl/tree/b6dcf8aa2d6e01e0d85c02ead5f7a03971974832)

```bash
# In the ProDock environment, save the interpreter and GNINA executable for all three runs.
export REPORT_PY="$(command -v python)"
export STUDY_GNINA="$(python -c 'from prodock.dock.gnina_executable import find_gnina; print(find_gnina())')"
python "$STUDY/esr1/run.py" prodock --gnina "$STUDY_GNINA" --smoke 3 --out "$RUNS/esr-prodock-smoke"
python "$STUDY/esr1/run.py" prodock --gnina "$STUDY_GNINA" --out "$RUNS/esr-prodock"

# In the EasyDock environment, using the same GNINA executable.
python "$STUDY/esr1/run.py" easydock --gnina "$STUDY_GNINA" --report-python "$REPORT_PY" --out "$RUNS/esr-easy"

# In the DockM8 environment, obtain the two upstream sources under this run directory.
git clone https://github.com/DrugBud-Suite/DockM8.git "$RUNS/DockM8"
git -C "$RUNS/DockM8" checkout --detach 3b765ea1122d01b6d3484ea25ec789f4456d8f8a
git clone https://github.com/durrantlab/gypsum_dl.git "$RUNS/gypsum_dl"
git -C "$RUNS/gypsum_dl" checkout --detach b6dcf8aa2d6e01e0d85c02ead5f7a03971974832
PYTHONPATH="$RUNS/DockM8${PYTHONPATH:+:$PYTHONPATH}" python "$STUDY/esr1/run.py" dockm8 --gnina "$STUDY_GNINA" \
  --gypsum "$RUNS/gypsum_dl" --report-python "$REPORT_PY" --out "$RUNS/esr-dockm8"
```

Use `--smoke 3` for a three-compound test. For full runs, inspect `native/receipt.json` for execution, `identity.json` for prepared-state checks and `report/` for compound records, contacts and the exported `score-shortlist.sdf`.

| Platform | Valid scores and profiles (of 819) | Actives in top 20 by docking score |
| --- | ---: | ---: |
| ProDock | 819 | 1 |
| EasyDock | 817 | 1 |
| DockM8 | 232 | 0 |

## Full-size data and performance experiments

The recorded timings and table units are available in the checkout. Extract the [supplementary tables](../../REPRODUCIBILITY.md#other-experiments-and-data) and open `$RUNS/si-tables/index.csv` to locate each measurement. The tables retain the original S14, S15, S16 and S18 directory names. The final ESR1 validation results for stock DockM8 appear in the [platform comparison](#esr1-from-ligand-preparation-through-export).

To repeat the benchmarks on the full study records, download the three ZIP files listed below from the [Google Drive study data folder](https://drive.google.com/drive/folders/1CowXyBY0qYJsXleerOF-AKhh4dONZX3T?usp=share_link). Save them in `$RUNS/downloads/` with their original filenames.

| File | Download size | Contents |
| --- | ---: | --- |
| `egfr-application.zip` | 660 MiB | Full EGFR database, three-receptor raw pose and interaction batches, returned docking files, task states, preparation records and assay context |
| `screening-comparators.zip` | 111 MiB | ESR1 inputs, retained outputs and reports by workflow, native databases where available, and the 48-compound counterscreen database and SDF poses |
| `inspection-inputs.zip` | 13 MiB | Complementary assay and event records, profiling receptors, input graphs, atom maps and protocol records for loading and inspection |

The extraction command verifies all three files before unpacking them into a new directory. [SHA-256 checksums](zenodo-sha256.txt)

```bash
export ARCHIVES="$RUNS/data"
python "$STUDY/archives.py" "$RUNS/downloads" --extract "$ARCHIVES"
python "$STUDY/application.py" --database "$ARCHIVES/egfr/application.sqlite"
```

### Store size, insertion, profiling and end-to-end load

For §3.3 (S6), print the archived median times with `python "$STUDY/performance.py" summary`. To measure insertion, profiling or loading, extract the full data first.

`storage.py` inserts batches of 128 poses in the original compound order. With `--events` and up to ten poses per task, the 100-compound database contains 2,810 poses and 121,301 events (0.057 GiB). The 1,000-compound database contains 29,595 poses and 1,294,554 events (0.609 GiB).

```bash
python "$STUDY/storage.py" "$ARCHIVES/egfr/application.sqlite" --compounds 100 --events --out "$RUNS/store-100"
python "$STUDY/performance.py" profile --archives "$ARCHIVES" --compounds 50 --workers 1 --out "$RUNS/profile-50"
python "$STUDY/performance.py" load --archives "$ARCHIVES" --compounds 50 --workers 1 --out "$RUNS/load-50"
```

| Experiment | Conditions to repeat in separate fresh output directories | Output to inspect |
| --- | --- | --- |
| Storage | Three repetitions at 100, 250, 500 and 1,000 compounds, each with and without `--events`. Use `--all-ranks` for the separate all-pose comparison. | `metrics.json`, insertion-only seconds, integrity and query checks, closed `poses.sqlite` size |
| Profiling | 50 compounds, 1, 4, 8, 16 and 24 workers, three repetitions | `run/report.json`, pose and event counts, `run/signature.json` and coordinate checks |
| End-to-end loading | 50, 250 and 1,000 compounds, 1 and 16 workers, three repetitions | `run/report.json`, stage timings, event checks and any boundary adjudications |

Allocate at least one CPU per worker. Record hardware, package versions, filesystem and worker count with the timings. Use the full database for query benchmarks.

### Repeated inspection and the three-workflow comparison

Run an inspection or workflow comparison on the 48-compound dataset. Each session checks the retrieved records and exports against the raw molecular records.

```bash
python "$STUDY/performance.py" inspect --archives "$ARCHIVES" --dataset assay48 \
  --method prodock --out "$RUNS/inspect-assay"
python "$STUDY/performance.py" compare --archives "$ARCHIVES" --dataset assay48 \
  --method prodock --out "$RUNS/compare-assay"
```

For the 20-sequence study, run `inspect` with `prodock`, `cached_reference` and `raw_rereader` on `assay48` and `application1000`, three sessions per condition. For the platform comparison, run `compare` with `prodock`, `easydock_adapter` and `dockm8_adapter` on both datasets. Install the matching upstream Python modules for the two adapters. Each session writes its checks and timings to `run/report.json`.

## Earlier illustrative campaign and prepared-input pilot

Run the S2 example on 25 compounds against EGFR structures 4WKQ, 1M17 and 4ZAU. [Inputs and engine prerequisites](../benchmark/README.md)

```bash
bash Data/benchmark/run_all.sh --no-paper
```

For the S3 pilot, run `python "$STUDY/identity.py"` on the archived rank-1 exports from 32 compounds × two receptors × three repeats. ProDock and EasyDock each have 192 matching structures. DockM8 has three matches, 183 mismatches and six missing outputs.

For the separate GNINA/DiffDock Optuna example, install the reranking extra and use the ABL1 data in `Project/benchmark`.

```bash
python -m pip install '.[reranking]'
python Project/Optimization_script/optuna_combine_all_structure.py \
  --protein ABL1 --base-dir Project/benchmark --dude-labels --combine-only
```
