"""End-to-end smoke test on a tiny synthetic dataset."""
import pandas as pd

from prepare_data import run


def test_pipeline_end_to_end(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    pd.DataFrame({
        "t_dat": ["2020-01-01", "2020-01-01", "2020-01-05"],
        "customer_id": ["a", "a", "b"],
        "article_id": [1, 1, 2],
        "price": [0.5, 0.5, 0.25],
        "sales_channel_id": [1, 1, 2],
    }).to_csv(raw / "transactions_train.csv", index=False)
    pd.DataFrame({
        "customer_id": ["a", "b", "c"], "FN": [1, None, None], "Active": [None] * 3,
        "club_member_status": ["ACTIVE", None, "ACTIVE"],
        "fashion_news_frequency": ["None", "NONE", None],
        "age": [25, None, 40], "postal_code": ["x", "y", "z"],
    }).to_csv(raw / "customers.csv", index=False)
    pd.DataFrame({"article_id": [1, 2]}).to_csv(raw / "articles.csv", index=False)

    run(raw, out)

    tx = pd.read_parquet(out / "transactions.parquet")
    assert tx["quantity"].sum() == 3          # no purchase lost
    assert len(tx) == 2                        # duplicates collapsed
    assert len(pd.read_parquet(out / "customers.parquet")) == 3
