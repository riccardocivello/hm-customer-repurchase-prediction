"""Step 1 - structural inspection of the H&M tables.

Usage:  python hm_inspect.py [DATA_DIR]
Expects in DATA_DIR: transactions_train.csv, customers.csv, articles.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")

pd.set_option("display.width", 160, "display.max_columns", 50, "display.max_rows", 100)


def h(title):
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


# --------------------------------------------------------------------------
# 0. Check headers 
# --------------------------------------------------------------------------
# files = {
#     "transactions": "transactions_train.csv",
#     "customers": "customers.csv",
#     "articles": "articles.csv",
# }

# for name, fname in files.items():
#     preview = pd.read_csv(DATA_DIR / fname, nrows=5)
#     print(f"\n{'=' * 80}\n{name.upper()}  ({fname})\n{'=' * 80}")
#     print("columns:", list(preview.columns))
#     print(preview.dtypes.to_string())
#     print()
#     print(preview)

# exit()
# --------------------------------------------------------------------------
# 1. Load with compact dtypes (transactions is ~32M rows)
# --------------------------------------------------------------------------
h("LOADING")
tx = pd.read_csv(
    DATA_DIR / "transactions_train.csv",
    usecols=["t_dat", "customer_id", "article_id", "price", "sales_channel_id"],  # your choice
    dtype={"customer_id": "category", "article_id": "int32",
           "price": "float32", "sales_channel_id": "int8"},
    parse_dates=["t_dat"],
)
customers = pd.read_csv(DATA_DIR / "customers.csv", dtype={"customer_id": "category"})
articles = pd.read_csv(DATA_DIR / "articles.csv")
tables = {"transactions": tx, "customers": customers, "articles": articles}
print({k: v.shape for k, v in tables.items()})


# --------------------------------------------------------------------------
# 2. Per-table overview: dimensions, dtypes, missing values, duplicates
# --------------------------------------------------------------------------
def overview(name, df):
    """Print a structural summary of one table.

    Prints, in order:
      - shape and memory footprint,
      - a per-column table with dtype, number and percentage of missing
        values, and number of unique values,
      - the number and percentage of fully duplicated rows.

    Nothing is modified or returned; the function only prints.

    Parameters
    ----------
    name : str
        Label used in the section header (e.g. "transactions").
    df : pandas.DataFrame
        Table to inspect.

    Notes
    -----
    Duplicated rows are counted over all columns. In `transactions` they are
    not necessarily errors: there is no quantity column, so buying the same
    article twice on the same day appears as two identical rows.
    """
     
    h(f"{name.upper()}: overview")
    print(f"shape: {df.shape[0]:,} rows x {df.shape[1]} cols | "
          f"memory: {df.memory_usage(deep=True).sum() / 1e6:,.0f} MB")

    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "n_missing": df.isna().sum(),
        "pct_missing": (df.isna().mean() * 100).round(2),
        "n_unique": df.nunique(),
    })
    print(summary)

    n_dup = df.duplicated().sum()
    print(f"\nfully duplicated rows: {n_dup:,} ({n_dup / len(df) * 100:.2f}%)")


for name, df in tables.items():
    overview(name, df)

h("TRANSACTIONS: duplicates are NOT necessarily errors")
print("There is no quantity column, so buying 2 units of the same article on the same\n"
      "day appears as 2 identical rows. Do not drop them blindly; count them as quantity.")
dup_mask = tx.duplicated(keep=False)
print(f"rows involved in a duplicate group: {dup_mask.sum():,}")
print("\nprice summary:")
print(tx["price"].describe())
print("\nrows by sales channel (1 = store, 2 = online):")
print(tx["sales_channel_id"].value_counts(normalize=True).round(4))

h("CUSTOMERS: categorical columns")
for col in ["club_member_status", "fashion_news_frequency", "FN", "Active"]:
    print(f"\n{col}:")
    print(customers[col].value_counts(dropna=False))
print("\nage:")
print(customers["age"].describe())

h("ARTICLES: redundancy between *_no and *_name columns")
print("If codes == names and the flag is True, the two columns carry identical information,\n" 
      "so you can drop one (keep the numeric code for models). If there are fewer names than codes,\n"
      "different codes share a label, so the code is finer than the name.\n"
      "If False, the same code has several names, which suggests a data inconsistency.\n")

for name_col in [c for c in articles.columns if c.endswith("_name")]:
    base = name_col[:-5]
    code_col = next((f"{base}{suf}" for suf in ("_no", "_code", "_id")
                     if f"{base}{suf}" in articles.columns), None)
    if code_col is None:
        continue
    one_to_one = articles.groupby(code_col)[name_col].nunique().max() == 1
    print(f"{base:28s} codes={articles[code_col].nunique():4d} "
          f"names={articles[name_col].nunique():4d} 1:1 mapping={one_to_one}")


# --------------------------------------------------------------------------
# 3. Date coverage (transactions)
# --------------------------------------------------------------------------
h("DATE COVERAGE")
d0, d1 = tx["t_dat"].min(), tx["t_dat"].max()
all_days = pd.date_range(d0, d1, freq="D")
days_present = tx["t_dat"].dt.normalize().unique()
missing_days = all_days.difference(pd.DatetimeIndex(days_present))
print(f"first date: {d0.date()} | last date: {d1.date()} | span: {len(all_days)} days")
print(f"days with at least one transaction: {len(days_present)}")
print(f"calendar days with NO transactions: {len(missing_days)}")
if len(missing_days):
    print(missing_days.date[:30])

monthly = (tx.groupby(tx["t_dat"].dt.to_period("M"))
             .agg(n_rows=("price", "size"),
                  n_customers=("customer_id", "nunique"),
                  n_articles=("article_id", "nunique"),
                  revenue=("price", "sum"),
                  online_share=("sales_channel_id", lambda s: (s == 2).mean())))
print("\nmonthly activity (watch the first and last month: they may be partial):")
print(monthly.round(3))


# --------------------------------------------------------------------------
# 4. Relationships between the tables
# --------------------------------------------------------------------------
h("KEYS AND RELATIONSHIPS")
print(f"customers.customer_id unique: {customers['customer_id'].is_unique}")
print(f"articles.article_id unique:   {articles['article_id'].is_unique}")

# referential integrity (foreign keys in transactions)
tx_cust = tx["customer_id"].cat.categories          # only values present in tx
cust_ids = pd.Index(customers["customer_id"].astype(str))
tx_cust_str = pd.Index(tx_cust.astype(str))
orphan_cust = tx_cust_str.difference(cust_ids)
print(f"\ncustomer_ids in transactions but NOT in customers: {len(orphan_cust):,}")

tx_art = pd.Index(tx["article_id"].unique())
orphan_art = tx_art.difference(pd.Index(articles["article_id"]))
print(f"article_ids in transactions but NOT in articles:   {len(orphan_art):,}")

# coverage (how much of each dimension table is actually used)
no_purchase = cust_ids.difference(tx_cust_str)
never_sold = pd.Index(articles["article_id"]).difference(tx_art)
print(f"\ncustomers with zero transactions: {len(no_purchase):,} "
      f"({len(no_purchase) / len(cust_ids) * 100:.1f}% of customers)")
print(f"articles never sold:               {len(never_sold):,} "
      f"({len(never_sold) / len(articles) * 100:.1f}% of articles)")

# cardinalities
per_cust = tx["customer_id"].value_counts()
per_art = tx["article_id"].value_counts()
print("\ntransactions per customer (buyers only):")
print(per_cust.describe(percentiles=[.25, .5, .75, .9, .99]).round(1))
print("\ntransactions per article (sold articles only):")
print(per_art.describe(percentiles=[.25, .5, .75, .9, .99]).round(1))

# join sanity check: a left join must not change the row count
merged_rows = tx.merge(articles[["article_id"]], on="article_id", how="left").shape[0]
print(f"\nrow count after joining articles: {merged_rows:,} (should equal {len(tx):,})")

print("""
Schema:
  customers (1) ---< transactions >--- (1) articles
      customer_id          customer_id | article_id          article_id
""")
