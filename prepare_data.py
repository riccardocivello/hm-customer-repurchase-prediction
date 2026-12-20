"""Step 2 pipeline: raw CSVs -> cleaned, validated, customer-indexed Parquet.

Usage:  python prepare_data.py [RAW_DIR] [OUT_DIR]
Defaults: RAW_DIR=data, OUT_DIR=data/processed
"""
import sys
from pathlib import Path

import pandas as pd

from hm.clean import (clean_customers, collapse_duplicates, encode_customers,
                      sort_for_customer_analysis, validate)


def load_raw(raw_dir: Path):
    tx = pd.read_csv(
        raw_dir / "transactions_train.csv",
        dtype={"customer_id": "category", "article_id": "int32",
               "price": "float32", "sales_channel_id": "int8"},
        parse_dates=["t_dat"],
    )
    customers = pd.read_csv(raw_dir / "customers.csv", dtype={"customer_id": "category"})
    articles = pd.read_csv(raw_dir / "articles.csv")
    return tx, customers, articles


def run(raw_dir: Path, out_dir: Path) -> None:
    tx, customers, articles = load_raw(raw_dir)
    n_raw = len(tx)

    validate(tx, customers, articles)        # fail early on raw data
    tx = collapse_duplicates(tx)
    if tx["quantity"].sum() != n_raw:        # invariant: no purchase lost or invented
        raise RuntimeError("quantity total does not match raw row count")
    customers = clean_customers(customers)
    tx, customers = encode_customers(tx, customers)
    tx = sort_for_customer_analysis(tx)

    out_dir.mkdir(parents=True, exist_ok=True)
    tx.to_parquet(out_dir / "transactions.parquet", index=False)
    customers.to_parquet(out_dir / "customers.parquet", index=False)
    articles.to_parquet(out_dir / "articles.parquet", index=False)
    print(f"raw rows: {n_raw:,} -> collapsed rows: {len(tx):,}")
    print(f"customers: {len(customers):,} | articles: {len(articles):,}")
    print(f"written to {out_dir}")


if __name__ == "__main__":
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else raw / "processed"
    run(raw, out)
