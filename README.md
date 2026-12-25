# DI-BCQ

Continuous diagnosis-intensity-aware batch-constrained reinforcement learning for antibiotic
recommendation in sepsis.

The repository holds the data pipeline for MIMIC-IV and eICU-CRD, DI-BCQ, ten comparison policies, and the
evaluation protocol.

- [docs/MODULES.md](docs/MODULES.md): what each module does and which command produces which output
- [docs/SETTINGS.md](docs/SETTINGS.md): settings that have no fixed value, the default used, and where to change it

## Requirements

```bash
pip install -r requirements.txt
python -m pytest tests          # unit tests of the code; they do not need the databases
```

Training and evaluation need a GPU in practice (`--device cuda`).

## Data

Both datasets are credentialed. Request access on PhysioNet, complete the data-use training, and download
the files. The loaders read the CSV files directly (plain `.csv` or `.csv.gz`).
Point `--root` at the folder that contains the files. The folder is searched recursively, so the usual
`hosp/` and `icu/` sub-folders of MIMIC-IV work unchanged, and file-name case does not matter.

| Dataset  | Files used                                                                                                                                                                                 | Optional                                                                             |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ |
| MIMIC-IV | `hosp`: `patients`, `admissions`, `diagnoses_icd`, `labevents`, `microbiologyevents`, `prescriptions`; `icu`: `icustays`, `chartevents`, `outputevents`, `procedureevents`, `inputevents`  | MIMIC-IV-ECG `machine_measurements` for QTc; MIMIC-IV-Note `discharge` for allergies |
| eICU-CRD | `patient`, `diagnosis`, `vitalPeriodic`, `vitalAperiodic`, `lab`, `nurseCharting`, `respiratoryCharting`, `intakeOutput`, `treatment`, `microLab`, `infusionDrug`, `medication`, `allergy` | a QTc file of your own                                                               |

MIMIC-IV is processed from these raw tables, so the mimic-code derived concepts are not required. The
item ids and mappings are at the top of `di_bcq/data/mimic.py` and `di_bcq/data/eicu.py`.

eICU-CRD has no structured QTc. Without a QTc source for it, the fluoroquinolone QT rule can never fire on
eICU data. If you have one, pass a CSV with the columns `stay_id`, `time` (minutes from unit admission) and
`value` (ms) through `--qtc-file`.

## Pipeline

```bash
# 1. Read each dataset into harmonized event tables (data/raw/<dataset>)
python -m di_bcq extract mimic --root /path/to/mimiciv --ecg-root /path/to/mimic-iv-ecg --note-root /path/to/mimic-iv-note
python -m di_bcq extract eicu  --root /path/to/eicu-crd

# 2. Cohorts, four-hour decision grid, 50-feature states and one fixed patient-level split
python -m di_bcq prepare

# 3. Experiments (resumable: finished runs are skipped)
python -m di_bcq run all --dry-run               # list the runs and the training budget
python -m di_bcq tune --device cuda              # optional: hyperparameter search on MIMIC-IV validation data
python -m di_bcq run all --device cuda

# 4. Tables and figures
python -m di_bcq report --device cuda
```

Reading `chartevents`, `labevents` and the eICU vital-sign files takes the longest, because they are
filtered while they are read in chunks; expect tens of minutes per dataset and a moderate memory use.
`extract` prints the share of stays that have each of the 50 features. `run` stops and names any feature that is missing from the
training data. You can override this with `--allow-unobserved`, which sets such a feature to a constant;
state that when you report results.

`prepare` writes the cohort flow table, one row per antibiotic-start decision, and the patient-level
train/validation/test split to `data/prepared`. Use `--max-mimic N` and `--max-eicu N` to draw a random
subsample of episodes.

`prepare` also writes `data/prepared/audit`: feature and safety-input coverage per dataset and partition,
the cohort flow and counts (`cohort_audit.json`), and a split manifest in which patient identifiers are
replaced by salted SHA-256 hashes (`split_manifest.csv`; `--split-salt` sets the salt, which is stored in
`data/prepared/split_salt.txt` and must stay private). `--min-sofa-components`, `--mimic-version` and
`--eicu-version` control and document the cohort. `extract` takes `--allergy-time` and `--lab-time`; see
`docs/SETTINGS.md` for what each choice means for information available at each decision.

`run` and `report` write `runs/reproducibility/manifest.json` (data fingerprint, code and environment versions,
seeds, training and baseline settings, reward scale and the commands used). `report` copies the audit files
there and adds `per_seed_metrics.csv` and `validation_curves.csv`.

## Experiments

| Command            | Content                                                                                                                                                                                                                                                                            |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run main`         | Random, Guideline, BC, CQL, BCQ-Steward-style, Vanilla BCQ, UBER-CQL, SafeCQL, CRR, IQL and DI-BCQ trained on MIMIC-IV and tested on MIMIC-IV and eICU; FQE with composite, outcome-only and terminal-only rewards; WDR comparisons; concordant-episode outcomes; SHAP consistency |
| `run formulation`  | Continuous, threshold and severity-blind stewardship, for DI-BCQ and BCQ-Steward-style                                                                                                                                                                                             |
| `run combined`     | Training on MIMIC-IV and eICU together                                                                                                                                                                                                                                             |
| `run ablation`     | Without VAE, without perturbation, without the multi-objective reward, without the safety term, without the stewardship term                                                                                                                                                       |
| `run sensitivity`  | Severity center, smoothness and outcome weight                                                                                                                                                                                                                                     |
| `run single_start` | Intervals with a single antibiotic start only                                                                                                                                                                                                                                      |

With five seeds, `run all` trains 135 policies and fits 490 FQE evaluators. Each run stores its settings,
seed, commit and a data fingerprint. `report` refuses to combine runs that used different data or settings.

`--debug` shortens training to a few dozen iterations so that you can check that `run` and `report` work on
your files.

## Data protection

`data/` and `runs/` hold patient-level information and are excluded by `.gitignore`. Publish only the
aggregate files in `runs/tables` and the files in `runs/reproducibility` that contain counts or hashed
identifiers (`manifest.json`, `cohort_audit.json`, coverage files, `split_manifest.csv`, per-seed metrics),
in line with your data use agreements.
