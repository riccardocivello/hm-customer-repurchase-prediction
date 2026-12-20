# H&M Customer Repurchase Prediction

Predicting which customers will buy again in the next 30/60/90 days, and testing how well the model holds up when customer behaviour shifts (pre-pandemic training, 2020 evaluation).

> **Status:** work in progress. Currently at step 1 (data audit).

## Project roadmap

1. Data acquisition and audit  
2. Data preparation and reproducible pipeline *(current)*
3. Exploratory analysis
4. Prediction problem definition (observation/prediction windows, leakage prevention)
5. Feature engineering
6. Baselines and predictive modelling
7. Temporal validation and pandemic-related distribution shift
8. Model adaptation (retraining windows)
9. Final report and documentation

## Data

The data comes from the Kaggle competition
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations).

| File | Content |
|---|---|
| `transactions_train.csv` | One row per purchased item: date, customer, article, price, sales channel (about 32M rows) |
| `customers.csv` | One row per customer: age, club membership status, news-frequency preference, etc. |
| `articles.csv` | One row per article: product type, colour, department and other descriptors |

### How to download

1. Create a free Kaggle account and **accept the competition rules** on the competition page (downloads fail otherwise).
2. Install the Kaggle CLI and add your API token (see the [Kaggle API docs](https://www.kaggle.com/docs/api)):
   ```bash
   pip install kaggle
   ```
3. Download only the three tables (the full competition also contains many GB of images, which this project does not use):
   ```bash
   mkdir -p data
   kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f transactions_train.csv -p data
   kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f customers.csv -p data
   kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f articles.csv -p data
   ```
   Unzip any `.zip` files that are produced so the three `.csv` files sit directly in `data/`.

Alternatively, download the files manually from the competition's *Data* tab.

**Do not commit the data to Git** (it is large and covered by the competition's terms). The `data/` folder is listed in `.gitignore`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Loading `transactions_train.csv` needs several GB of RAM.

## Scripts

### `hm_inspect.py`: structural audit of the three tables

Read-only inspection script. It prints a report and changes nothing.

```bash
python hm_inspect.py [DATA_DIR]
```

`DATA_DIR` must contain the three CSV files (default: `data`).

What it reports:

1. **Loading.** Reads the tables with compact data types to keep memory manageable.
2. **Per-table overview.** Shape, memory, data types, missing values, unique values and fully duplicated rows.
3. **Transactions checks.** Duplicate rows (there is no quantity column, so repeated rows can mean several units bought), price summary and online/store split.
4. **Customers checks.** Distribution of categorical fields and age.
5. **Articles checks.** Whether `*_no` code columns and `*_name` label columns are redundant (one-to-one).
6. **Date coverage.** First and last date, days without any transactions, and a monthly activity table (to spot partial first/last months).
7. **Table relationships.** Key uniqueness, orphan IDs (IDs in transactions missing from the other tables), customers who never bought, articles never sold, distribution of transactions per customer and per article, and a join sanity check (row count must not change).

The findings from this audit drive the cleaning decisions in step 2.

### `prepare_data.py`: cleaning and organisation (step 2)

```bash
python prepare_data.py [RAW_DIR] [OUT_DIR]
```

Reads the three CSVs and writes cleaned Parquet files (default output: `RAW_DIR/processed`). It:

1. Validates the raw tables (missing values, bad prices, duplicate keys, orphan IDs)
2. Collapses identical transaction rows into a `quantity` column
3. Cleans customer fields (flags, labels, implausible ages)
4. Replaces the 64-character customer hash with an integer `customer_idx`
5. Sorts transactions by customer and date

Takes several minutes and several GB of RAM on the full data.

## Tests

```bash
python -m pytest
```

Tests use small synthetic tables and never need the real data.

## Repository layout

```
.
├── hm/                  # reusable pipeline code
│   ├── __init__.py
│   └── clean.py         # cleaning, validation, customer encoding
├── tests/               # unit tests (pytest)
├── hm_inspect.py        # step 1: data audit
├── prepare_data.py      # step 2: raw CSVs -> clean Parquet
├── pytest.ini
├── requirements.txt
└── README.md
```

The raw data is not stored in the repository (see *Data* above).

## License and data terms

Code in this repository is for portfolio/educational purposes. The H&M data is subject to the Kaggle competition's terms of use; check them before redistributing anything derived from it.
