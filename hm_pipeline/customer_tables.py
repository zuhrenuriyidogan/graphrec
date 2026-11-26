"""Aşama 1 madde 4: cust_static -- yaş + age_missing, üyelik durumu.

`postal_code`, `FN`, `Active` kullanılmaz (bilinçli dışlama, demografik
gürültü/sızıntı riski).
"""

from __future__ import annotations

import polars as pl

from .config import EXCLUDED_CUSTOMER_COLUMNS


def build_cust_static(customers: pl.LazyFrame) -> pl.DataFrame:
    df = (
        customers.select("customer_id", "age", "club_member_status", "fashion_news_frequency")
        .with_columns(pl.col("age").is_null().alias("age_missing"))
        .collect()
    )
    used = set(df.columns)
    leaked = EXCLUDED_CUSTOMER_COLUMNS & used
    if leaked:
        raise AssertionError(f"cust_static'e kullanılmaması gereken sütun sızdı: {leaked}")
    return df.select("customer_id", "age", "age_missing", "club_member_status", "fashion_news_frequency")
