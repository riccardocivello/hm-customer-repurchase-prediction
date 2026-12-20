"""Cleaning, validation and organisation functions for the H&M tables.

Every function takes DataFrames and returns new ones (nothing is modified
in place), which keeps them easy to test.
"""
import numpy as np
import pandas as pd

TX_KEY = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]
AGE_MIN, AGE_MAX = 14, 100


def collapse_duplicates(tx: pd.DataFrame) -> pd.DataFrame:
    """Collapse identical rows into one row with a `quantity` column.

    The raw table has no quantity column: buying 2 units of the same article
    on the same day (same price, same channel) appears as 2 identical rows.
    """
    out = (
        tx.groupby(TX_KEY, observed=True, sort=False, dropna=False)
        .size()
        .rename("quantity")
        .reset_index()
    )
    out["quantity"] = out["quantity"].astype("int16")
    return out


def clean_customers(customers: pd.DataFrame) -> pd.DataFrame:
    """Fill flags, harmonise labels and flag implausible or missing ages."""
    out = customers.copy()

    # Missing flags mean "not flagged", so 0.
    for col in ("FN", "Active"):
        out[col] = out[col].fillna(0).astype("int8")

    # Harmonise labels ("None" vs "NONE") and make missing values explicit.
    out["club_member_status"] = (
        out["club_member_status"].astype("string").str.upper()
        .fillna("UNKNOWN").astype("category")
    )
    out["fashion_news_frequency"] = (
        out["fashion_news_frequency"].astype("string").str.upper()
        .fillna("UNKNOWN").astype("category")
    )

    # Implausible ages become missing; keep a flag so models can use it.
    out["age"] = out["age"].astype("float32")
    out.loc[(out["age"] < AGE_MIN) | (out["age"] > AGE_MAX), "age"] = np.nan
    out["age_missing"] = out["age"].isna().astype("int8")
    return out


def validate(tx: pd.DataFrame, customers: pd.DataFrame, articles: pd.DataFrame) -> None:
    """Raise ValueError listing every problem found; return None if all is well."""
    problems = []

    if tx[["t_dat", "customer_id", "article_id", "price"]].isna().any().any():
        problems.append("transactions contain missing values in key columns")
    if (tx["price"] <= 0).any():
        problems.append("transactions contain non-positive prices")
    if not customers["customer_id"].is_unique:
        problems.append("customers.customer_id is not unique")
    if not articles["article_id"].is_unique:
        problems.append("articles.article_id is not unique")
    if not tx["customer_id"].isin(customers["customer_id"]).all():
        problems.append("transactions reference customers missing from customers table")
    if not tx["article_id"].isin(articles["article_id"]).all():
        problems.append("transactions reference articles missing from articles table")

    if problems:
        raise ValueError("Validation failed:\n- " + "\n- ".join(problems))


def encode_customers(tx: pd.DataFrame, customers: pd.DataFrame):
    """Replace the 64-character customer hash with a compact integer index.

    Returns (tx, customers). `customers` keeps the original `customer_id`
    next to the new `customer_idx`, so the mapping is never lost.
    """
    customers = customers.reset_index(drop=True).copy()
    customers["customer_idx"] = np.arange(len(customers), dtype="int32")

    col = tx["customer_id"].astype("category")
    codes = col.cat.codes.to_numpy()
    if (codes < 0).any():
        raise ValueError("transactions contain missing customer_id values")

    cats = pd.Index(col.cat.categories.astype(str))
    lookup = pd.Index(customers["customer_id"].astype(str)).get_indexer(cats)
    tx_idx = lookup[codes]
    if (tx_idx < 0).any():
        raise ValueError("transactions reference unknown customers")

    out = tx.drop(columns="customer_id").copy()
    out.insert(0, "customer_idx", tx_idx.astype("int32"))
    return out, customers


def sort_for_customer_analysis(tx: pd.DataFrame) -> pd.DataFrame:
    """Sort by customer, then date, so each customer's history is contiguous."""
    return tx.sort_values(["customer_idx", "t_dat"], kind="stable").reset_index(drop=True)
