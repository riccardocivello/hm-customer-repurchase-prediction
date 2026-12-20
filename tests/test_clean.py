import numpy as np
import pandas as pd
import pytest

from hm.clean import (clean_customers, collapse_duplicates, encode_customers,
                      sort_for_customer_analysis, validate)


def make_tx(rows):
    df = pd.DataFrame(rows, columns=["t_dat", "customer_id", "article_id", "price",
                                     "sales_channel_id"])
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    return df


def make_customers(ids):
    return pd.DataFrame({
        "customer_id": ids, "FN": [1.0] + [np.nan] * (len(ids) - 1),
        "Active": [np.nan] * len(ids), "club_member_status": ["ACTIVE"] * len(ids),
        "fashion_news_frequency": ["NONE"] * len(ids), "age": [30] * len(ids),
        "postal_code": ["x"] * len(ids),
    })


def make_articles(ids):
    return pd.DataFrame({"article_id": ids})


# ---- collapse_duplicates ---------------------------------------------------
def test_collapse_duplicates_counts_quantity():
    tx = make_tx([
        ("2020-01-01", "a", 1, 0.5, 1),
        ("2020-01-01", "a", 1, 0.5, 1),   # same purchase twice -> quantity 2
        ("2020-01-02", "a", 1, 0.5, 1),   # different day -> separate row
    ])
    out = collapse_duplicates(tx)
    assert len(out) == 2
    assert out["quantity"].sum() == 3
    assert out.loc[out["t_dat"] == "2020-01-01", "quantity"].item() == 2


def test_collapse_duplicates_keeps_different_channels_separate():
    tx = make_tx([("2020-01-01", "a", 1, 0.5, 1), ("2020-01-01", "a", 1, 0.5, 2)])
    assert len(collapse_duplicates(tx)) == 2


# ---- clean_customers -------------------------------------------------------
def test_clean_customers_harmonises_and_fills():
    c = make_customers(["a", "b"])
    c["fashion_news_frequency"] = ["None", np.nan]
    c["club_member_status"] = ["active", np.nan]
    out = clean_customers(c)
    assert list(out["fashion_news_frequency"]) == ["NONE", "UNKNOWN"]
    assert list(out["club_member_status"]) == ["ACTIVE", "UNKNOWN"]
    assert list(out["FN"]) == [1, 0]
    assert list(out["Active"]) == [0, 0]


def test_clean_customers_flags_missing_and_implausible_age():
    c = make_customers(["a", "b", "c"])
    c["age"] = [np.nan, 5, 40]
    out = clean_customers(c)
    assert list(out["age_missing"]) == [1, 1, 0]
    assert out["age"].isna().tolist() == [True, True, False]


def test_clean_customers_does_not_modify_input():
    c = make_customers(["a", "b"])
    before = c.copy()
    clean_customers(c)
    pd.testing.assert_frame_equal(c, before)


# ---- validate --------------------------------------------------------------
def test_validate_passes_on_good_data():
    tx = make_tx([("2020-01-01", "a", 1, 0.5, 1)])
    validate(tx, make_customers(["a"]), make_articles([1]))


def test_validate_detects_orphan_customer():
    tx = make_tx([("2020-01-01", "zzz", 1, 0.5, 1)])
    with pytest.raises(ValueError, match="customers missing"):
        validate(tx, make_customers(["a"]), make_articles([1]))


def test_validate_detects_orphan_article_and_bad_price():
    tx = make_tx([("2020-01-01", "a", 999, -1.0, 1)])
    with pytest.raises(ValueError) as e:
        validate(tx, make_customers(["a"]), make_articles([1]))
    assert "articles missing" in str(e.value) and "non-positive" in str(e.value)


def test_validate_detects_duplicate_customer_ids():
    tx = make_tx([("2020-01-01", "a", 1, 0.5, 1)])
    with pytest.raises(ValueError, match="not unique"):
        validate(tx, make_customers(["a", "a"]), make_articles([1]))


# ---- encode_customers / sort ----------------------------------------------
def test_encode_customers_maps_ids_consistently():
    tx = make_tx([("2020-01-01", "b", 1, 0.5, 1), ("2020-01-02", "a", 1, 0.5, 1)])
    tx["customer_id"] = tx["customer_id"].astype("category")
    cust = make_customers(["a", "b"])
    out_tx, out_c = encode_customers(tx, cust)
    mapping = dict(zip(out_c["customer_id"], out_c["customer_idx"]))
    assert list(out_tx["customer_idx"]) == [mapping["b"], mapping["a"]]
    assert "customer_id" not in out_tx.columns
    assert len(out_tx) == len(tx)


def test_encode_customers_rejects_unknown_customer():
    tx = make_tx([("2020-01-01", "zzz", 1, 0.5, 1)])
    with pytest.raises(ValueError, match="unknown customers"):
        encode_customers(tx, make_customers(["a"]))


def test_sort_groups_each_customer_chronologically():
    df = pd.DataFrame({
        "customer_idx": [1, 0, 1, 0],
        "t_dat": pd.to_datetime(["2020-01-03", "2020-01-02", "2020-01-01", "2020-01-01"]),
    })
    out = sort_for_customer_analysis(df)
    assert list(out["customer_idx"]) == [0, 0, 1, 1]
    assert out["t_dat"].is_monotonic_increasing is False  # global order is by customer
    for _, g in out.groupby("customer_idx"):
        assert g["t_dat"].is_monotonic_increasing
