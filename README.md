# Climate Risk Modeling for Supply Chain Resiliency

A predictive risk model that classifies climate anomalies from Pacific buoy sensor data and gives organizations months of lead time before supply chain disruptions hit.

## Business Problem

Global climate events, particularly the El Nino-Southern Oscillation (ENSO), cause severe supply chain disruptions, logistics delays, and infrastructure vulnerabilities. This project builds a predictive risk model that forecasts SSTAs and classifies climate risk levels, giving organizational stakeholders early warning to mitigate downstream impacts.

## Dataset

**UCI Machine Learning Repository: El Nino Dataset (ID: 122)**
https://archive.ics.uci.edu/dataset/122/el+nino

The dataset contains spatial-temporal oceanographic and atmospheric measurements from buoy sensors, including sea surface temperatures, air temperatures, wind vectors, and humidity across the tropical Pacific.

### Data Dictionary

Raw columns:

| Column | Meaning | Units |
| --- | --- | --- |
| `year`, `month`, `day` | Date parts (year stored as 80–98 in the raw file) | — |
| `date` | Observation date | — |
| `latitude`, `longitude` | Buoy position at reading | degrees |
| `zon_winds` | East-west wind | m/s |
| `mer_winds` | North-south wind | m/s |
| `humidity` | Relative humidity | % |
| `air_temp` | Air temperature | °C |
| `ss_temp` | Sea surface temperature | °C |

Derived columns (in `data/processed/baselines_table.csv`):

| Column | Meaning |
| --- | --- |
| `obs_id` | Original row number |
| `site_id` | Physical mooring (SITE_001–SITE_080) |
| `split` | train / validation / test |
| `use_for_climatology` | Row eligible for climatology |
| `clim_sst` | Training-only site/month normal SST (°C) |
| `ssta` | `ss_temp − clim_sst` (°C) |
| `current_class` | Today's class |
| `target_class` | Class about 3 months later (the label) |
| `target_date` | `date` + 3 months |
| `label_date` | Date of the reading that supplied the label |
| `ss_temp_lag1` | Previous same-site SST |
| `ss_temp_roll30` | Trailing 30-day same-site mean SST |

_Note: Some features may contain missing values due to sensor malfunctions. Programmatic imputation is part of the pipeline._

### Buoy sites (`site_id`)

Raw coordinates drift, so the data has 8,536 distinct lat/lon pairs. `python src/site_assignment.py` groups them into 80 physical mooring sites (65 matched to the official TAO/TRITON site list) and writes `data/processed/site_assignments.csv`, with one `site_id` per observation. Group by `site_id`, not by raw coordinates, and keep rows where `use_for_climatology` is true. See [docs/site_id.md](docs/site_id.md) for the method, validation and unresolved cases.

To explore the sites interactively, open `reports/site_id/site_explorer.html` in a web browser (in Finder, double-click it or drag it into Chrome). VS Code and GitHub show only the code, because the page is drawn by JavaScript.

## Chronological split

The buoy record is split on the calendar date built from `year`, `month`, and `day`. A year stored as 80 through 98 means 1900 plus that year. A year stored as 1980 through 1998 is kept. Each range includes its first and last day, and the next range starts on the following day.

| Partition | First day | Last day |
| --- | --- | --- |
| train | 1980-03-07 | 1994-12-31 |
| validation | 1995-01-01 | 1996-12-31 |
| test | 1997-01-01 | 1998-06-23 |

`n_splits` is 5. `python -m src.split` reads `data/el_nino_features.csv` and writes `data/processed/train.csv`, `data/processed/validation.csv`, and `data/processed/test.csv`. Each file keeps the original columns and adds `split`, whose values are `train`, `validation`, and `test`. The raw table stays at `data/el_nino_features.csv`.

Custom cutoffs must use `datetime.date` values. Each start must be on or before its end, with training ending before validation starts and validation ending before test starts. Invalid ranges raise `ValueError` before splitting.

The missing-data export uses only earlier measured values to fill supported gaps in wind, humidity, and air temperature; it leaves SST unchanged. Monthly modeling uses NOAA's fixed 1981–2010 site/month SST baseline; wind and humidity baselines still use training rows. The older daily classification path still uses a training-only site/month SST baseline. The daily table includes two backward-looking history features, `ss_temp_lag1` and `ss_temp_roll30`. No learned scaler is part of preprocessing.

Climatology, imputation, and any scaler must be fit only on the fitting partition and then applied forward. During chronological CV, this means refitting inside each fold. The shared modeling table is `data/processed/baselines_table.csv`.

The modeling targets are future anomalies from the same site. The current row's SST and SSTA can be used as predictors because they are available at forecast time. Lags and rolling windows must use earlier observations from the same site. The reported results use the target defined under [Target variable](#target-variable). Future target information must never be used as an issue-time feature. The [evaluation guide](docs/evaluation.md) describes a stricter protocol that was not used.

Upstream leakage checks must show that measurements after the fitting cutoff cannot affect fitted statistics or training features. With fitted statistics held fixed, changing later observations must not change earlier lags or rolling windows. The evaluation guide documents the evidence the stricter protocol would require.

The existing `src.split` utility emits five zero-gap folds on distinct training dates. These legacy split examples are not the evaluation model-selection protocol. On the current raw file:

1. train 1980-03-07 through 1982-11-16, test 1982-11-17 through 1985-09-09
2. train 1980-03-07 through 1985-09-09, test 1985-09-10 through 1988-01-07
3. train 1980-03-07 through 1988-01-07, test 1988-01-08 through 1990-05-06
4. train 1980-03-07 through 1990-05-06, test 1990-05-07 through 1992-09-02
5. train 1980-03-07 through 1992-09-02, test 1992-09-03 through 1994-12-31

The unused stricter protocol would require three expanding calendar folds scoring 1989–90, 1991–92, and 1993–94, with requested and observed target dates purged at each partition boundary. Validation covers 1995–96. The 1997–98 test block is held out and has not been scored.

## Baselines

`python -m src.baselines --data data/processed/baselines_table.csv` scores three baselines on the three-month-ahead risk class: majority class, persistence (today's class stays the same) and logistic regression. It writes predictions, scores and settings to `reports/baselines/` and does not touch the test block unless `--use-test` is passed. The combined results are in [reports/lightgbm/leaderboard.csv](reports/lightgbm/leaderboard.csv). `src/interim_dataset.py` is legacy; see [docs/baselines.md](docs/baselines.md) for the input contract.

## Results

| Model | Train macro F1 | Validation macro F1 |
| --- | --- | --- |
| persistence | 0.515 | **0.517** |
| logistic | 0.542 | 0.317 |
| lightgbm | 0.813 | 0.314 |
| majority | 0.251 | 0.194 |

On the 1995–96 validation years, persistence scores 0.517 macro F1. Logistic regression (0.317) and LightGBM (0.314) beat the majority baseline (0.194) but not persistence. LightGBM over-predicts neutral, missing most warming cases (warming F1 0.11 vs 0.38 for persistence). The 1997–98 test block is still held out and has not been scored.

Model settings were chosen on these same validation years, so the logistic and LightGBM validation scores are not independent estimates. Per-class metrics and confusion matrices are in [reports/lightgbm/report.md](reports/lightgbm/report.md).

![SHAP feature importance by class](reports/lightgbm/shap_importance_by_class.png)

## Project Goals

**Primary:** Build a classification model using Gradient Boosted Trees and time-series feature engineering that significantly outperforms a naive baseline at predicting climate risk thresholds (extreme warming/cooling spikes vs. normal states), evaluated on Macro F1-Score.

**Stretch:** Explore temporal LSTMs (PyTorch) for sequence modeling, or wrap the trained model into a minimal interactive dashboard (Streamlit or Gradio) for real-time risk scoring demonstrations.

## Evaluation Metrics

| Criterion              | What We Measure                                                                                                              |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Pipeline Completeness  | Modular ingestion of raw UCI data, programmatic imputation of sensor logs, and reproducible train/validation/test splits     |
| Predictive Performance | Macro F1-Score that significantly outperforms a naive baseline, capturing rare high-impact anomalies                         |
| Model Interpretability | Feature importance or SHAP value plots explaining which variables drive risk flags for business audiences                    |
| Professional Handoff   | Clean repository, well-commented code, data dictionary, and a final presentation translating findings into business insights |

## Timeline

| Month     | Milestone                                 | Key Activities                                                                                                                                                                         |
| --------- | ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| September | Technical scoping document                | Deconstruct the business problem, initialize coding environments, define team roles and task distributions, confirm initial data loading                                               |
| October   | Modular preprocessing script              | Clean the raw dataset, engineer time-series features, implement programmatic imputation, produce reproducible train/validation/test splits                                             |
| November  | Final model, repository, and presentation | Train and tune models, serialize model artifacts, generate SHAP plots and a validation leaderboard, finalize a production-grade GitHub repo, deliver a live presentation to leadership |

## Repository Structure

```
.
├── data/           # Raw features, gap-filled data, NOAA reference
│   ├── processed/  # Site assignments, splits, modeling tables
│   └── reference/
├── docs/           # Baselines, evaluation and site-ID notes
├── models/         # lightgbm_classifier.txt (other model files are ignored)
├── notebooks/      # Data fetch, preprocessing, missing-data work
├── reports/        # LightGBM, NOAA check and site-ID outputs
├── src/            # Sites, split, baselines, LightGBM, evaluation
├── tests/
├── requirements.txt
└── requirements-evaluation.txt
```

Files that are easy to confuse:

- `data/el_nino_features.csv`: raw features before gap filling
- `data/processed/train.csv`, `validation.csv`, `test.csv`: raw split outputs from `src.split`, not the modeling table
- `src/interim_dataset.py`: legacy stand-in table, superseded by `baselines_table.csv`
- `src/evaluate.py`, `src/explain.py`, `src/_evaluation_reports.py`: the stricter manifest-based audit path, implemented but not used for the reported results
- `src/training_lightgbm_regression.ipynb`: monthly SSTA regression experiment, not part of the leaderboard

## Getting Started

Our team uses **VS Code locally** as the primary development environment.

1. Clone this repository and open its folder in VS Code.
2. Read `README.md`.
3. Install the requirements from `requirements.txt`.

### Target variable

The dataset has no pre-labeled target. The reported results use three classes of sea surface temperature anomaly (SSTA), measured against a site/month climatology fit on training rows only:

- `warming`: SSTA ≥ +0.5 °C
- `neutral`: −0.5 °C < SSTA < +0.5 °C
- `cooling`: SSTA ≤ −0.5 °C

The label is the class at the same site about 3 months ahead: the first reading on or after `date` + 3 calendar months, left blank if that reading falls past the row's split. There is no limit on how late that reading can be. About 4% of labels come from readings more than 7 days after the target date, and the largest delay is 1,745 days.

### Prerequisites

- Python 3.10+
- pip or conda
- A virtual environment

### Installation

```bash
git clone https://github.com/Break-Through-Tech/AWS-1B-climate-risk-modeling-for-supply-chain-resiliency.git
cd AWS-1B-climate-risk-modeling-for-supply-chain-resiliency
pip install -r requirements.txt
```

## Tech Stack

- **Runtime:** Python 3.10+ with pandas, NumPy, and scikit-learn
- **Site assignment:** pandas, NumPy, scikit-learn DBSCAN, and matplotlib
- **Data acquisition:** `ucimlrepo` in `notebooks/fetch_el_nino.py`
- **Modeling:** LightGBM, with SHAP interpretability
- **Not built (stretch goals):** LSTM sequence models and a dashboard

### Choice of primary environment

VS Code

### Team

| Member | Contributions (from git history) |
| --- | --- |
| Taniya Agrawal | Data types and date conversion; repository merges |
| Tina Zeng | Site identification (80 sites), site quality checks, site explorer, persistence and logistic baselines |
| Jonathan Cortez | Missingness audit, gap-fill testing, past-only fill dataset |
| Tejaswi Amatya | Data fetch, climatology/SSTA target, label cutoff, preprocessing integration, NOAA monthly path |
| Momin Khan | Chronological split, shared modeling table, history features, LightGBM training and evaluation, SHAP |
| Shivangi Manel | TODO: confirm with team |
| Ayushi Das | TODO: confirm with team |

## Current Implementation Workflow

The codebase covers data acquisition, physical-site reconstruction,
site-quality checks, chronological splitting, preprocessing, baselines,
LightGBM training and SHAP explanations. A dashboard was not built.

### Reproduce

Run from the repository root, in this order:

```bash
python -m pip install -r requirements.txt
python src/site_assignment.py
python src/site_quality_check.py
python -m src.split
python -m notebooks.preprocessing
python -m src.build_baselines_table
python -m src.baselines --data data/processed/baselines_table.csv
(cd src && jupyter nbconvert --to notebook --execute train_lightgbm_classification.ipynb --stdout > /dev/null)
python -m src.lightgbm_scores
python -m src.explain_lightgbm_quick
python -m unittest discover -s tests -t .
```

The gap-filled input `data/el_nino_missing_handled.csv` is committed, and its
builder never overwrites files. To rebuild it for comparison, write to a new path:

```bash
python notebooks/build_el_nino_missing_handled.py --check-notebook --output data/interim/missing_handled.csv
```

Optional: `python notebooks/fetch_el_nino.py` fetches the UCI dataset, and
`python src/site_explorer.py` rebuilds the site explorer page.

The trained model is committed at `models/lightgbm_classifier.txt`; the notebook
step regenerates it. Rerunning preprocessing can change the last digits of some
floating-point values in the processed CSVs.

`requirements-evaluation.txt` is the pinned environment for the evaluation path
(see [docs/evaluation.md](docs/evaluation.md)). It does not include `xarray`,
which the full test suite also needs.

### Workflow stages

1. **Site assignment:** `src/site_assignment.py` adds an original-row
   `obs_id`, recovers station-series boundaries from date order, flags fast
   drift, clusters stable coordinates with haversine DBSCAN, merges nearby
   relocations, and attaches stable `site_id` values. It writes
   `data/processed/site_assignments.csv`, `data/processed/site_lookup.csv`, and
   site reports under `reports/site_id/`.
2. **Quality check:** `src/site_quality_check.py` compares SST relative to
   neighboring sites before and after on/off-position transitions. The result is
   `reports/site_id/flagged_sst_check.csv`; assigned rows remain eligible for
   climatology through `use_for_climatology`.
3. **Interactive exploration:** `src/site_explorer.py` combines the assignment
   outputs with `src/site_explorer_template.html` and writes the standalone
   `reports/site_id/site_explorer.html` page.
4. **Chronological split:** `src/split.py` converts two-digit years, validates
   dates, sorts rows by date and coordinates, and writes
   `data/processed/train.csv`, `validation.csv`, and `test.csv`. The split
   boundaries are the ones documented above; random shuffling is not used.
5. **Target construction:** `notebooks/preprocessing.py` reads the validated
   `data/el_nino_missing_handled.csv` input, verifies its row alignment with the
   original observations, joins site assignments, and
   creates two modeling datasets. The daily classification path uses a training-only
   site/month climatology and the first available same-site class at least three
   months ahead. The monthly regression path averages readings within each site
   and calendar month, subtracts NOAA's 1981–2010 site/month mean SST, and matches
   SSTA exactly three calendar months ahead. Its wind and humidity baselines use
   the training-year monthly means. Both paths
   exclude targets beyond their chronological split cutoff.

### NOAA monthly SST baseline

The [NOAA PSL ERSSTv5 1981–2010 monthly climatology](https://www.psl.noaa.gov/thredds/catalog/Datasets/noaa.ersst.v5/catalog.html) is stored at `data/reference/sst.mon.ltm.1981-2010.nc`. NetCDF (`.nc`) holds gridded SST by latitude, longitude, and month. Run `python -m src.noaa_climatology` to interpolate its 12 monthly normals to the nominal coordinates in `data/processed/site_lookup.csv` and export `data/processed/noaa_buoy_baseline.csv`. The monthly preprocessing script performs the same extraction directly, joins on `site_id` and calendar `month`, then calculates `ssta = monthly_sst - clim_sst`.

Run `python -m notebooks.preprocessing`, then `python -m src.plot_noaa_check` to plot the 0N110W buoy. December 1997 should be about +4.9 °C (currently +4.88 °C). The plot is saved at `reports/noaa_baseline/0N110W_ssta.png`.

ERSSTv5's 2° grid smooths the narrow strip of cold water near the equator. At 0N110W and 0N125W, its June–August normal can be 1.0–1.6 °C warmer than the local buoy normal, shifting those summer anomalies toward La Niña. The fixed 1981–2010 reference includes validation and test years; these account for four of its 30 years. This reference-period overlap is disclosed when interpreting model scores, even though NOAA's ONI also uses a fixed multidecade reference.

### Repository outputs

| Location | Description |
| --- | --- |
| `data/processed/site_assignments.csv` | One site-assignment row per raw observation |
| `data/processed/site_lookup.csv` | Site-level nominal coordinates and statistics |
| `data/processed/noaa_buoy_baseline.csv` | NOAA 1981–2010 monthly SST normal for each buoy site |
| `data/processed/train.csv` | Chronological training partition |
| `data/processed/validation.csv` | Chronological validation partition |
| `data/processed/test.csv` | Chronological held-out test partition |
| `data/el_nino_missing_handled.csv` | Past-only fills for missing wind, humidity, and air temperature; measured SST unchanged |
| `data/processed/model_data_classification.csv` | Daily observations and future risk classes |
| `data/processed/model_data_monthly.csv` | Monthly site means, SSTA, and exact three-month future SSTA and class |
| `reports/site_id/` | Clustering diagnostics, maps, review queue, SST check, and explorer |
| `docs/site_id.md` | Detailed site-identification method and validation |

For detailed site-assignment rationale and output columns, see
[docs/site_id.md](docs/site_id.md). The repository tests are in
[tests/](tests/).

## Evaluation and LightGBM explanations

The reported results come from `src/lightgbm_scores.py` (scores) and
`src/explain_lightgbm_quick.py` (SHAP).

`src/evaluate.py` and `src/explain.py` are a stricter, manifest-based option
that checks training receipts and upstream review records. It is tested on
synthetic data but was not used for the reported results. See
[docs/evaluation.md](docs/evaluation.md).

## License

TODO: confirm with team. No license file has been added yet.
