"""Aşama 2 madde 2-3: pencere başına blocks_train, item_dyn (K13), targets (Bölüm 2.3).

Her pencere AYNI events tablosundan, kendi kesimine göre üretilir; bir pencerenin
dosyası başka pencereninkinden türetilmez (Bölüm 2.2). item_dyn yalnızca o
pencerenin eğitim dönemi olaylarından (blocks_train) hesaplanır (K7, K13, K14).
"""

from __future__ import annotations

from datetime import date

import polars as pl

from .config import ITEM_TYPE_COL, LAST_N_DAYS, PRICE_LAST_DAYS


def _d(s: str) -> date:
    return date.fromisoformat(s)


def build_blocks_train(events: pl.DataFrame, cut: str) -> pl.DataFrame:
    """date < cut olaylar; day_idx = (cut - date) gün (>= 1). Şema Bölüm 11."""
    cut_d = _d(cut)
    blocks = (
        events.filter(pl.col("date") < cut_d)
        .with_columns((pl.lit(cut_d) - pl.col("date")).dt.total_days().cast(pl.Int16).alias("day_idx"))
        .select("cust_idx", "item_idx", "date", "day_idx", "ord_key", "price")
    )
    # K26: eğitimde date >= cut olay yok
    max_date = blocks["date"].max()
    if max_date is not None and max_date >= cut_d:
        raise AssertionError(f"blocks_train(cut={cut}): kesimden sonraki olay sızdı (K26)")
    if blocks.height and blocks["day_idx"].min() < 1:
        raise AssertionError("blocks_train: day_idx < 1")
    return blocks


def build_item_dyn(blocks: pl.DataFrame, item_static: pl.DataFrame, cut: str) -> pl.DataFrame:
    """K13: item_idx, n_train, first_seen, age_days, n_last7, n_last14, n_last28,
    price_mean, price_last28, rel_price, is_warm. Tüm 105.542 ürün için bir satır.

    Belgenin pinlemediği seçimler config.py'de (ITEM_TYPE_COL vb.) ve AGENTS.md'de.
    """
    cut_d = _d(cut)
    stats = blocks.group_by("item_idx").agg(
        pl.len().alias("n_train"),
        pl.col("date").min().alias("first_seen"),
        pl.col("price").cast(pl.Float64).mean().alias("price_mean_raw"),
        *[(pl.col("day_idx") <= n).sum().alias(f"n_last{n}") for n in LAST_N_DAYS],
        pl.col("price")
        .cast(pl.Float64)
        .filter(pl.col("day_idx") <= PRICE_LAST_DAYS)
        .mean()
        .alias("price_last_raw"),
    )

    types = item_static.select("item_idx", ITEM_TYPE_COL)
    type_avg = (
        blocks.select("item_idx", pl.col("price").cast(pl.Float64))
        .join(types, on="item_idx", how="left")
        .group_by(ITEM_TYPE_COL)
        .agg(pl.col("price").mean().alias("type_avg_price"))
    )
    global_avg = blocks["price"].cast(pl.Float64).mean()

    count_cols = ["n_train"] + [f"n_last{n}" for n in LAST_N_DAYS]
    df = (
        types.join(stats, on="item_idx", how="left")
        .join(type_avg, on=ITEM_TYPE_COL, how="left")
        .with_columns(
            *[pl.col(c).fill_null(0).cast(pl.Int32) for c in count_cols],
            pl.col("type_avg_price").fill_null(global_avg),
        )
        .with_columns(pl.col("price_mean_raw").fill_null(pl.col("type_avg_price")).alias("price_mean"))
        .with_columns(
            pl.col("price_last_raw").fill_null(pl.col("price_mean")).alias(f"price_last{PRICE_LAST_DAYS}"),
            (pl.col("price_mean") / pl.col("type_avg_price")).alias("rel_price"),
            (pl.lit(cut_d) - pl.col("first_seen")).dt.total_days().cast(pl.Int32).alias("age_days"),
            (pl.col("n_train") > 0).alias("is_warm"),
        )
        .with_columns(
            pl.col("price_mean").cast(pl.Float32),
            pl.col(f"price_last{PRICE_LAST_DAYS}").cast(pl.Float32),
            pl.col("rel_price").cast(pl.Float32),
            pl.col("item_idx").cast(pl.Int32),
        )
        .sort("item_idx")
        .select(
            "item_idx", "n_train", "first_seen", "age_days",
            *[f"n_last{n}" for n in LAST_N_DAYS],
            "price_mean", f"price_last{PRICE_LAST_DAYS}", "rel_price", "is_warm",
        )
    )

    if df.height != item_static.height:
        raise AssertionError("item_dyn satır sayısı item_static ile eşleşmiyor")
    if int(df["n_train"].sum()) != blocks.height:
        raise AssertionError("item_dyn.n_train toplamı blocks_train satır sayısına eşit değil (K13)")
    fs = df["first_seen"].drop_nulls()
    if fs.len() and fs.max() >= cut_d:
        raise AssertionError("item_dyn.first_seen >= cut (K14 sızıntısı)")
    return df


def build_targets(
    events: pl.DataFrame, blocks: pl.DataFrame, item_dyn: pl.DataFrame, cut: str, end: str
) -> tuple[pl.DataFrame, dict]:
    """Bölüm 2.3 hedef tanımı. Döner: (targets, stats).

    targets: cust_idx, item_idx, tdate, is_repeat, is_cold, in_last_basket.
    """
    cut_d, end_d = _d(cut), _d(end)
    fut = events.filter((pl.col("date") >= cut_d) & (pl.col("date") <= end_d)).select(
        "cust_idx", "item_idx", "date"
    )
    tdate = fut.group_by("cust_idx").agg(pl.col("date").min().alias("tdate"))
    first_day = (
        fut.join(tdate, on="cust_idx")
        .filter(pl.col("date") == pl.col("tdate"))
        .select("cust_idx", "item_idx", "tdate")
        .unique()
    )

    hist_customers = blocks.select("cust_idx").unique()
    window_customers = tdate.select("cust_idx")
    n_new_customer = window_customers.join(hist_customers, on="cust_idx", how="anti").height

    targets = first_day.join(hist_customers, on="cust_idx", how="semi")

    hist_pairs = blocks.select("cust_idx", "item_idx").unique().with_columns(pl.lit(True).alias("is_repeat"))
    last_day = blocks.group_by("cust_idx").agg(pl.col("date").max().alias("last_day"))
    last_basket = (
        blocks.join(last_day, on="cust_idx")
        .filter(pl.col("date") == pl.col("last_day"))
        .select("cust_idx", "item_idx")
        .unique()
        .with_columns(pl.lit(True).alias("in_last_basket"))
    )
    cold = item_dyn.select("item_idx", (pl.col("n_train") == 0).alias("is_cold"))

    targets = (
        targets.join(hist_pairs, on=["cust_idx", "item_idx"], how="left")
        .join(last_basket, on=["cust_idx", "item_idx"], how="left")
        .join(cold, on="item_idx", how="left")
        .with_columns(
            pl.col("is_repeat").fill_null(False),
            pl.col("in_last_basket").fill_null(False),
            pl.col("is_cold").fill_null(False),
        )
        .sort("cust_idx", "item_idx")
        .select("cust_idx", "item_idx", "tdate", "is_repeat", "is_cold", "in_last_basket")
    )

    # Kontroller (Aşama 4 grup A/C'nin üretim tarafındaki karşılıkları)
    if targets.height:
        if targets["tdate"].min() < cut_d or targets["tdate"].max() > end_d:
            raise AssertionError("targets: tdate pencere dışında")
        per_cust = targets.group_by("cust_idx").agg(pl.col("tdate").n_unique().alias("k"))
        if per_cust["k"].max() != 1:
            raise AssertionError("targets: müşteri başına birden çok hedef günü")
        chk = targets.join(last_day, on="cust_idx", how="left")
        if chk["last_day"].null_count() or (chk["last_day"] >= chk["tdate"]).any():
            raise AssertionError("targets: hedef günü müşteri geçmişinden sonra değil / geçmiş yok")

    warm_pool = int(item_dyn["is_warm"].sum())
    stats = {
        "cut": cut,
        "end": end,
        "n_blocks_train_rows": blocks.height,
        "n_window_customers": window_customers.height,
        "n_target_customers": targets["cust_idx"].n_unique(),
        "n_new_customer": n_new_customer,
        "n_target_rows": targets.height,
        "is_repeat_rate": float(targets["is_repeat"].mean()) if targets.height else 0.0,
        "is_cold_rate": float(targets["is_cold"].mean()) if targets.height else 0.0,
        "in_last_basket_rate": float(targets["in_last_basket"].mean()) if targets.height else 0.0,
        "n_cold_targets": int(targets["is_cold"].sum()),
        "warm_pool_size": warm_pool,
        "full_pool_size": item_dyn.height,
    }
    return targets, stats
