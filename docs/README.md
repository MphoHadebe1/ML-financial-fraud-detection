# Fraud Detection on IEEE-CIS

A machine learning pipeline for detecting fraudulent online card transactions, built on the IEEE-CIS Fraud Detection dataset. The pipeline scores each transaction for fraud risk, selects the transactions to send to analysts within a fixed review budget, explains its decisions, and is evaluated on later time periods rather than on random samples.

## Objective

Catch as many fraudulent transactions as possible within a fixed daily alert budget, and show that the result holds on future data.

## Approach

1. **Load and clean** the raw tables: consistent column names, identity records joined to transactions, invalid values corrected.
2. **Split chronologically** so that models are always evaluated on transactions later than those they were trained on.
3. **Engineer features** from card, address, email and device fields, plus behaviour windows that look only at earlier transactions. Every step that learns from data is fitted on the training period only.
4. **Train and compare models**: a logistic regression baseline and gradient-boosted trees, with several strategies for the class imbalance.
5. **Set the decision threshold** from a cost model and from an alert budget (the top 0.5% of scored transactions).
6. **Explain and monitor**: SHAP explanations for individual alerts, and drift and label-delay analysis.
7. **Serve** the model through an API and an analyst dashboard.

The full task list and marking scheme are in [`docs/Fraud_Detection_Project_Specification.pdf`](docs/Fraud_Detection_Project_Specification.pdf). The order of work is in [`docs/BUILD_ORDER.md`](docs/BUILD_ORDER.md).

## Dataset

[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) (Vesta Corporation, via Kaggle) contains real card-not-present e-commerce transactions. Access requires joining the competition and accepting its rules. The data may not be redistributed and is excluded from this repository.

| File | Rows | Columns | Description |
|---|---|---|---|
| `train_transaction.csv` | 590,540 | 394 | Transactions with the label `isFraud` |
| `train_identity.csv` | 144,233 | 41 | Device, browser and network details for some transactions |
| `test_transaction.csv` | 506,691 | 393 | Transactions without labels |
| `test_identity.csv` | 141,907 | 41 | Identity details for test transactions |
| `sample_submission.csv` | 506,691 | 2 | Kaggle submission format |

Notes on the data:

- The fraud rate is 3.5% (20,663 fraud cases) and rises from about 2.5% in the first 30 days to about 4% later.
- Training transactions span 183 days. The test files cover days 213 to 396 and carry no labels, so all evaluation uses a chronological split of the training data.
- The transaction and identity tables join on `TransactionID`. Only 24.4% of training transactions (28.0% of test) have an identity record, so missing identity data is expected.
- `TransactionDT` is a time offset in seconds from an undisclosed start date, not a calendar timestamp.
- The columns `C1`-`C14`, `D1`-`D15`, `V1`-`V339` and `id_01`-`id_11` are masked and undocumented.
- The identity columns are named `id_01` to `id_38` in the training file but `id-01` to `id-38` in the test file.

### Chronological split

Transactions are sorted by `TransactionDT` and divided 60/20/20:

| Split | Days | Rows | Fraud rate |
|---|---|---|---|
| Train | 1-101 | 354,324 | 3.4% |
| Validation | 101-141 | 118,108 | 3.9% |
| Test | 141-183 | 118,108 | 3.4% |

### Verifying the download

SHA-256 checksums of the extracted CSV files (archive checksums are not listed because zip files can differ between downloads):

| File | SHA-256 |
|---|---|
| `train_transaction.csv` | `3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642` |
| `train_identity.csv` | `b63c725d8377be90a995268d97f347c17d456b95db45807adcf9f59cd603c37c` |
| `test_transaction.csv` | `2a8e51f1d335a86025d2b7f45beb9b78d0ab1edd726ef531d8b71a8a0065c011` |
| `test_identity.csv` | `3e5978cb13ca5e72f52babc4349ae0125e14b87ca8bfabe952ab67bb4ff1e10b` |
| `sample_submission.csv` | `50d7e0d6fcfc6e498efc297001f252101512ccdcb34aefbde6db98f8242a3626` |

Use `sha256sum <file>` on Linux, `shasum -a 256 <file>` on macOS, or `Get-FileHash <file>` in Windows PowerShell.

## Getting started

### Requirements

- Python 3.12
- About 3 GB of free disk space for the download, the extracted files and derived data
- 8 GB of RAM recommended. The training table needs about 0.9 GB when loaded with compact data types, against roughly 1.9 GB with the default 64-bit floats.
- macOS only: the OpenMP runtime required by LightGBM, installed with `brew install libomp`

### Installation

```bash
git clone <repository-url> fraud-detection
cd fraud-detection
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.config               # creates the data/ and models/ folders
pytest
```

`requirements.txt` pins the direct dependencies. `requirements-lock.txt` pins the complete environment, including transitive packages.

### Data

1. Join the competition on Kaggle and accept its rules. Kaggle may ask you to verify your account first.
2. Download the files, either from the competition's Data tab or with the Kaggle command line tool:

   ```bash
   kaggle competitions download -c ieee-fraud-detection -p data/raw
   ```

   The command line tool authenticates with an access token in the `KAGGLE_API_TOKEN` environment variable or the legacy `~/.kaggle/kaggle.json` file (`C:\Users\<user>\.kaggle\kaggle.json` on Windows). Kaggle has changed its authentication recently, so consult its API documentation if these details differ for your version.
3. Extract the archive so that the five CSV files sit directly in `data/raw/`:

   ```bash
   unzip data/raw/ieee-fraud-detection.zip -d data/raw
   ```

## Project structure

```
.
├── docs/                  Specification and build order
├── data/                  Raw, interim and processed data (git-ignored)
│   ├── raw/
│   ├── interim/
│   └── processed/
├── models/                Trained models (git-ignored)
├── notebooks/             Exploration and experiments
├── reports/               Cleaning report, figures and final report
├── src/
│   ├── config.py          Paths, seed, split settings, expected file shapes
│   ├── data/              Loading and cleaning
│   ├── features/          Feature engineering
│   ├── models/            Model training and tuning
│   ├── evaluation/        Metrics, plots and cost analysis
│   └── serving/           API and analyst dashboard
├── tests/
├── pytest.ini
├── requirements.txt
└── requirements-lock.txt
```

## Configuration

`src/config.py` is the single place where project-wide settings are defined: file locations, the random seed, the split fractions, the alert budget, the expected shape of each raw file, and the LightGBM parameters used for reproducible training.

## Reproducibility

- All random generators are seeded from `SEED` in `src/config.py`.
- LightGBM models are trained with `deterministic=True` and `force_row_wise=True`, as its documentation recommends for stable results on the same data and parameters. Results can still differ between LightGBM versions, operating systems and compilers.
- Dependencies are pinned in `requirements.txt` and `requirements-lock.txt`.
- Anything that learns from data (encoders, imputers, rare-category thresholds, resampling) is fitted on the training split only, and rolling features use only earlier transactions.

## Troubleshooting

| Symptom | Cause | Resolution |
|---|---|---|
| `403 Forbidden` when downloading | The competition has not been joined, its rules have not been accepted, or a URL was used instead of the competition name | Accept the rules on the competition page and use `-c ieee-fraud-detection` |
| `401 Unauthorized` | Missing, expired or misplaced credentials, or an outdated `kaggle` package | Create a new token, check where it is stored, and run `pip install -U kaggle` |
| OpenMP or import error from LightGBM on macOS | The OpenMP runtime is not installed | `brew install libomp` |
| `Unable to find a usable engine` when reading parquet | `pyarrow` is not installed | `pip install pyarrow` |
| Out-of-memory error while loading | Data loaded with default 64-bit types | Load with explicit compact dtypes and close other applications |
| Metrics change between runs | Seeds or LightGBM determinism not set | Use the settings in `src/config.py` |

## References

- IEEE-CIS Fraud Detection, Kaggle competition: <https://www.kaggle.com/competitions/ieee-fraud-detection>
- Le Borgne, Siblini, Lebichot and Bontempi (2022). *Reproducible Machine Learning for Credit Card Fraud Detection - Practical Handbook*: <https://fraud-detection-handbook.github.io/fraud-detection-handbook/>
- LightGBM documentation: <https://lightgbm.readthedocs.io>
- FastAPI documentation: <https://fastapi.tiangolo.com>
- Kaggle API: <https://github.com/Kaggle/kaggle-api>

## Data terms

The dataset is provided by Vesta Corporation through the Kaggle competition and is subject to the competition rules. It is not included in this repository.