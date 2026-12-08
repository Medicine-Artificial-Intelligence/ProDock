# Replicate the ProDock 0.6.0 results

The checkout includes the prepared inputs, saved poses, activity labels and result tables used below in `Data/reproduction/data`. The [study code index](Data/reproduction/STUDY_CODE.md) lists the original scripts for each experiment.

## Set up the environment

Clone the repository and install ProDock on Linux x86-64 with CPython 3.11, its development headers and a C++11 compiler.

```bash
git clone https://github.com/Medicine-Artificial-Intelligence/ProDock.git
cd ProDock
export STUDY="$PWD/Data/reproduction" RUNS="$PWD/reproduction-runs"
mkdir -p "$RUNS"

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[test]' 'scikit-learn==1.6.1' gemmi networkx psutil
python -m pip check
gnina --version
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENMM_CPU_THREADS=1
```

## Calculate pose recovery

Run the analysis on the saved poses from the 39 held-out complexes and the separate 24-complex panel.

```bash
python "$STUDY/poses.py" heldout
python "$STUDY/poses.py" fresh
```

## Query the EGFR screen

Run the five queries on the bundled records from the 1,000-compound screen.

```bash
python "$STUDY/application.py" --answers "$RUNS/egfr-answers.json"
```

## Evaluate ESR1 compound ranking

Calculate average precision on the 819-compound validation set using the saved ProDock records and study models.

```bash
python "$STUDY/ranking.py" esr1_prodock
```

## Rescore saved poses with GNINA 1.3.3

The installation supplies GNINA 1.3.3. Use it to generate new scores for all 1,120 saved Smina poses from the 24-complex panel.
```bash
python "$STUDY/cnnscore.py" --all --out "$RUNS/cnn-1.3.3-all"
```

## Other experiments and data

For receptor preparation, RMSD method comparisons, fresh docking, database and restart tests, and EGFR and ESR1 workflow comparisons, follow the [experiment protocols](Data/reproduction/PROTOCOLS.md).

To repeat the storage, profiling, loading and inspection benchmarks, download the [three study archives from Google Drive](https://drive.google.com/drive/folders/1CowXyBY0qYJsXleerOF-AKhh4dONZX3T?usp=share_link) and follow the [extraction instructions](Data/reproduction/PROTOCOLS.md#full-size-data-and-performance-experiments).

Extract the supplementary tables and print the recorded timings from the checkout.

```bash
python -m zipfile -e "$STUDY/data/si_tables.zip" "$RUNS/si-tables"
python "$STUDY/performance.py" summary
```

`$RUNS/si-tables/index.csv` lists the tables and their units.
