# Fraud Detection on IEEE-CIS

A machine learning project that scores online card transactions for fraud risk, decides which ones go to a human analyst, explains each decision, and is evaluated the way a real fraud team would use it: on **future** data, under a fixed **alert budget**.

**Central question:** how many frauds can the system catch within a fixed daily alert budget, and does that hold up on future data?

## Project status

| Item | State |
|---|---|
| Specification (`docs/Fraud_Detection_Project_Specification.pdf`) | Done |
| Build order (`docs/BUILD_ORDER.md`) | Done |
| Data audit of the raw files (cleaning register in the specification) | Done |
| Code in `src/`, tests, API, dashboard | **Not started.** The layout below is the target. |

Commands marked *(Phase N)* only work once that phase of `BUILD_ORDER.md` has been built.

## Dataset

**IEEE-CIS Fraud Detection** (Vesta Corporation, via Kaggle): real card-not-present e-commerce transactions. It is the only dataset in this project.

- Source: <https://www.kaggle.com/competitions/ieee-fraud-detection/data>
- Joining the competition and accepting its rules is required. Do not redistribute the data and never commit it to git.

| File | Rows | Columns | Size (bytes) | Contents |
|---|---|---|---|---|
| `train_transaction.csv` | 590,540 | 394 | 683,351,067 | One row per transaction, including the label `isFraud` |
| `train_identity.csv` | 144,233 | 41 | 26,529,680 | Device, browser and network details for some transactions |
| `test_transaction.csv` | 506,691 | 393 | 613,194,934 | Same layout, **no label** |
| `test_identity.csv` | 141,907 | 41 | 25,797,161 | Same layout as train identity |
| `sample_submission.csv` | 506,691 | 2 | 6,080,314 | Kaggle submission format only |

Key facts, measured on these files:

- Fraud rate is 3.5% (20,663 fraud cases) and drifts from about 2.5% in the first 30 days to about 4% later.
- Training covers days 1 to 183. The test files cover days 213 to 396 and have **no labels**.
- The two tables join on `TransactionID`. Only 24.4% of training transactions (28.0% of test) have an identity row.
- Many columns are masked (`C1`-`C14`, `D1`-`D15`, `V1`-`V339`, `id_01`-`id_11`) and have no public description.

## Quick start

### 1. Requirements

- Python 3.12 (the data checks in this project were run on 3.12.3 with pandas 3.0.6, numpy 2.5.4, scikit-learn 1.9.1, lightgbm 4.7.0, pyarrow 26.0.1). Other versions may work, but run the Phase 1 shape checks before trusting results.
- Disk: about 124 MB for the download, 1.35 GB extracted, and extra space for the cleaned parquet files. Keep at least 3 GB free.
- RAM: the typed training table needs about 0.9 GB (default float64 would need about 1.9 GB). Loading and a small LightGBM experiment were run on a 3 GB machine. Training on all rows with engineered features needs more, and 8 GB is a recommendation, not something tested.
- macOS only: LightGBM needs the OpenMP runtime, installed with `brew install libomp`.

### 2. Set up the environment

```bash
git clone <your-repo-url> fraud-detection
cd fraud-detection
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # created in Phase 0
```

### 3. Get the data

1. Create a free Kaggle account, open the competition page and join it, accepting the rules. Kaggle may ask you to verify your account first.
2. Download, using either method:
   - **Website:** use the Download button on the Data tab.
   - **CLI:** `kaggle competitions download -c ieee-fraud-detection -p data/raw`. Authenticate with a token in the `KAGGLE_API_TOKEN` environment variable or the legacy `~/.kaggle/kaggle.json` (on Windows `C:\Users\<you>\.kaggle\kaggle.json`; on Linux or macOS run `chmod 600` on it). Kaggle's authentication has changed recently, so follow Kaggle's current API documentation if these steps differ for your version.
3. Extract so the five CSV files sit directly in `data/raw/`:

```bash
unzip data/raw/ieee-fraud-detection.zip -d data/raw
```

4. Check integrity (see [Edge cases](#edge-cases-and-gotchas)).

### 4. Run the pipeline

```bash
pytest                          # (Phase 0 onward)
python -m src.data.clean        # (Phase 2, planned entry point) build cleaned data and the cleaning report
```

Later phases (features, models, evaluation) are described in `docs/BUILD_ORDER.md`. Serving:

```bash
uvicorn src.serving.api:app --reload      # (Phase 13) API, docs at http://127.0.0.1:8000/docs
streamlit run src/serving/dashboard.py    # (Phase 13) analyst dashboard
mlflow ui                                 # (Phase 13) experiment tracking
```

`src/` and its sub-folders need `__init__.py` files for the `python -m` and `uvicorn src...` forms to work.

## Project structure

```
fraud-detection/
├── README.md
├── requirements.txt          # pinned versions
├── .gitignore                # data/ and models/ are not committed
├── docs/                     # specification PDF and BUILD_ORDER.md
├── data/
│   ├── raw/                  # the 5 Kaggle CSVs (not committed)
│   ├── interim/              # typed raw parquet
│   └── processed/            # cleaned data, split indices
├── src/
│   ├── config.py             # paths, seeds, split boundaries, rename map
│   ├── data/                 # load.py (dtype maps), clean.py (Cleaner class)
│   ├── features/             # learned.py (fit on train), behaviour.py (past-only)
│   ├── models/               # fraud_model.py (FraudModel), tuning.py
│   ├── evaluation/           # evaluator.py (Evaluator), cost.py
│   └── serving/              # api.py (FastAPI), dashboard.py (Streamlit)
├── notebooks/                # 01_eda, 02_cleaning, 03_experiments ...
├── tests/                    # one test per cleaning rule, split and feature
├── reports/                  # cleaning_report.md, figures, final report
└── Dockerfile
```

## How the pipeline works

1. **Load** the five files with explicit dtypes (`float32`, `int32`, `category`).
2. **Clean** deterministically: rename columns, left-join identity onto transactions, merge label variants, fix invalid values, derive time features.
3. **Split chronologically**, 60/20/20:

   | Split | Days | Rows | Fraud rate |
   |---|---|---|---|
   | Train | 1-101 | 354,324 | 3.4% |
   | Validation | 101-141 | 118,108 | 3.9% |
   | Test | 141-183 | 118,108 | 3.4% |

4. **Learn preprocessing and features on the training split only**, then train, tune, set a cost-based threshold, explain with SHAP, and study drift and label delay.
5. **Score the test split once**, at the end, then deploy as an API and dashboard.

The five ground rules that fix this order are in `docs/BUILD_ORDER.md`. The most important: anything that learns from data is fitted on the training period only, and rolling features may only use earlier transactions.

An exploratory check (not a project result): a quick LightGBM on a quarter of the training rows and 137 columns gave a PR-AUC of 0.51 on a time-based split and 0.66 on a random split. That gap is the leakage effect the project is designed to avoid.

## Edge cases and gotchas

**Data files**

- **Mismatched identity column names.** `test_identity.csv` uses hyphens (`id-01` ... `id-38`) while `train_identity.csv` uses underscores (`id_01`). Code that looks up `id_01` in the test file fails unless the columns are renamed first.
- **Test files have no label.** `test_transaction.csv` has 393 columns, with no `isFraud`. You cannot compute metrics on it. Local evaluation uses the chronological test split of the training data. Scoring the Kaggle test files requires submitting to Kaggle, which is optional and depends on the competition still accepting submissions.
- **Not every transaction has identity data.** A missing identity row is normal, not an error. Keep these rows and use the `has_identity` flag. The same applies to live requests to the API.
- **Time is not a date.** `TransactionDT` is seconds from an unknown start, so hour and weekday are approximate.
- **Masked columns.** Do not guess what `C`, `D` and `V` columns mean. Judge them by importance and SHAP.
- **Integrity check.** SHA-256 of the five CSVs this project was built on (zip archives can differ between downloads, so only the CSVs are listed):

  | File | SHA-256 |
  |---|---|
  | `train_transaction.csv` | `3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642` |
  | `train_identity.csv` | `b63c725d8377be90a995268d97f347c17d456b95db45807adcf9f59cd603c37c` |
  | `test_transaction.csv` | `2a8e51f1d335a86025d2b7f45beb9b78d0ab1edd726ef531d8b71a8a0065c011` |
  | `test_identity.csv` | `3e5978cb13ca5e72f52babc4349ae0125e14b87ca8bfabe952ab67bb4ff1e10b` |
  | `sample_submission.csv` | `50d7e0d6fcfc6e498efc297001f252101512ccdcb34aefbde6db98f8242a3626` |

  Compute with `sha256sum <file>` (Linux), `shasum -a 256 <file>` (macOS) or `Get-FileHash <file>` (Windows PowerShell). A mismatch most likely means a truncated download or a different data version; check the row counts in the table above.

**Modelling**

- Never use `TransactionID` or raw `TransactionDT` as features. Both follow time, and the test period never overlaps the training period.
- Do not impute missing values for tree models: missingness is informative. Imputation with missing indicators is only for the logistic regression baseline, fitted on the training split.
- Do not compute frequency counts or aggregates using validation or test rows. That would use future data.
- Judge models by PR-AUC and precision and recall at your alert budget, not accuracy or ROC-AUC. With 3.5% fraud, a model that flags nothing is 96.5% accurate.
- At prediction time, new browsers, devices and screen sizes will appear that were never in training. Map rare or unseen values to `other`.
- SMOTE and other resampling go inside the training split only.
- The fraud label comes from reported chargebacks (including transactions linked to them), so treat it as imperfect.

**Reproducibility**

- Set the same seed everywhere (`config.py`). For LightGBM also set `deterministic=True` together with `force_row_wise=True` or `force_col_wise=True`, which LightGBM's documentation recommends for stable results on the same data and parameters. Results can still differ across LightGBM versions, operating systems and compilers.
- Record library versions in `requirements.txt` and in MLflow runs.

**Git and submission**

- `data/` and `models/` are in `.gitignore`. Raw data must never be committed or submitted.
- If a submission needs the full history, keep the `.git` directory intact when archiving.
- Test the archive: extract it in a clean folder and run the setup steps from scratch.
- The API needs a trained model file, which is not in git. Train and save one first (Phases 5 to 12), or the API has nothing to load.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `403 Forbidden` on download | Competition not joined, rules not accepted, or a full URL used instead of the name | Accept the rules on the competition page and use `-c ieee-fraud-detection` |
| `401 Unauthorized` | Missing, expired or wrongly placed credentials, or an old `kaggle` package | Create a new token, check its location, run `pip install -U kaggle` |
| `KeyError: 'id_01'` on test identity | Hyphenated column names | Apply the `Cleaner` rename step first |
| LightGBM import or OpenMP error on macOS | OpenMP runtime missing | `brew install libomp` |
| `MemoryError` or the machine freezes on load | Default float64 dtypes | Load through `load.py` with the dtype map; close other programs |
| `Unable to find a usable engine` when reading parquet | `pyarrow` not installed | `pip install pyarrow` |
| Different metrics on every run | Unset seeds or non-deterministic LightGBM | Set seeds and `deterministic=True` (see Reproducibility) |

## Documentation

- `docs/Fraud_Detection_Project_Specification.pdf`: tasks, marks, data cleaning register, rubric.
- `docs/BUILD_ORDER.md`: the phase-by-phase build order with "Done when" checks.

## AI usage

If you use generative AI tools for code, explanation or writing, declare it in the AI usage statement at the end of your report: which tools, for what, and how much they influenced the result.

## References

- IEEE-CIS Fraud Detection, Kaggle competition: <https://www.kaggle.com/competitions/ieee-fraud-detection>
- Le Borgne, Siblini, Lebichot, Bontempi (2022), *Reproducible Machine Learning for Credit Card Fraud Detection - Practical Handbook*: <https://fraud-detection-handbook.github.io/fraud-detection-handbook/>
- LightGBM documentation (installation and parameters): <https://lightgbm.readthedocs.io>
- FastAPI documentation: <https://fastapi.tiangolo.com>
- Kaggle API: <https://github.com/Kaggle/kaggle-api>

## Licence

Choose a licence for your own code before publishing. It does not cover the dataset, which stays under the Kaggle competition rules.