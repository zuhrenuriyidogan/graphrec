"""Aşama 2 madde 1: olay tablosu (K3, K4) ve events_stats.

Olay = bir müşterinin bir günde bir ürünü satın alması. Aynı (müşteri, ürün, gün)
satırları tek olaya birleştirilir (adet yok sayılır); `price` ortalama, `channel`
en küçük `sales_channel_id`, `n_rows` birleşen ham satır sayısı (bilgi için).
Yalnızca örneklemdeki müşterilerin işlemleri alınır (K2: her paket kendi
örneklemiyle).
"""

from __future__ import annotations

import polars as pl

from .config import DATA_END_DATE, ORD_KEY_MOD, ORD_KEY_MULT


def ord_key_expr() -> pl.Expr:
    """K4: ((article_id * 2654435761) + int(customer_id[:8], 16)) mod 2^32.

    article_id en fazla ~9.6e8, çarpım ~2.5e18 < 2^64: UInt64'te taşma yok.
    """
    prefix = pl.col("customer_id").str.slice(0, 8).str.to_integer(base=16, strict=True).cast(pl.UInt64)
    return (
        ((pl.col("article_id").cast(pl.UInt64) * ORD_KEY_MULT + prefix) % ORD_KEY_MOD)
        .cast(pl.UInt32)
        .alias("ord_key")
    )


def sample_transactions(
    transactions: pl.LazyFrame, sample: pl.DataFrame, item_index: pl.DataFrame
) -> pl.LazyFrame:
    """Örneklem müşterilerinin ham işlem satırları; cust_idx, item_idx ve ord_key eklenmiş."""
    tx = transactions.select(
        "customer_id",
        "article_id",
        pl.col("t_dat").cast(pl.String).str.to_date("%Y-%m-%d").alias("date"),
        "price",
        "sales_channel_id",
    )
    return (
        tx.join(sample.lazy().select("cust_idx", "customer_id"), on="customer_id", how="inner")
        .join(item_index.lazy().select("item_idx", "article_id"), on="article_id", how="left")
        .with_columns(ord_key_expr())
    )


def build_events(
    transactions: pl.LazyFrame, sample: pl.DataFrame, item_index: pl.DataFrame
) -> tuple[pl.DataFrame, int]:
    """(events, n_raw_rows). Şema Bölüm 11: cust_idx int32, item_idx int32, date,
    price float32, channel int8, ord_key uint32, n_rows int16."""
    tx = sample_transactions(transactions, sample, item_index).collect()
    n_raw_rows = tx.height

    n_unmapped = tx["item_idx"].null_count()
    if n_unmapped:
        raise AssertionError(f"{n_unmapped} işlem satırının article_id'si item_index'te yok (K5)")

    events = (
        tx.group_by("cust_idx", "item_idx", "date")
        .agg(
            pl.col("price").mean().cast(pl.Float32).alias("price"),
            pl.col("sales_channel_id").min().cast(pl.Int8).alias("channel"),
            pl.col("ord_key").first().alias("ord_key"),  # aynı (müşteri, ürün) için hep aynı
            pl.len().cast(pl.Int16).alias("n_rows"),
        )
        .with_columns(pl.col("cust_idx").cast(pl.Int32), pl.col("item_idx").cast(pl.Int32))
        .sort("cust_idx", "date", "ord_key")
        .select("cust_idx", "item_idx", "date", "price", "channel", "ord_key", "n_rows")
    )

    if events.select("cust_idx", "item_idx", "date").is_duplicated().any():
        raise AssertionError("events: (cust_idx, item_idx, date) tekil değil (K3)")
    max_date = events["date"].max()
    if max_date is not None and str(max_date) > DATA_END_DATE:
        raise AssertionError(f"events: veri sonundan sonra tarih var ({max_date})")
    if int(events["n_rows"].sum()) != n_raw_rows:
        raise AssertionError("events: n_rows toplamı ham satır sayısına eşit değil")
    return events, n_raw_rows


def events_stats(events: pl.DataFrame, n_raw_rows: int) -> dict:
    """Aşama 2 madde 1: olay sayısı, birleştirmeyle kaybolan satır oranı, gerçek
    tekrar alım oranı, müşteri başına olay medyanı.

    "Gerçek tekrar alım" = aynı (müşteri, ürün) çiftinin FARKLI günlerde tekrar
    görülmesi (aynı gün tekrarları K3 ile zaten birleşti). İki oran verilir:
    - repeat_pair_rate: en az 2 farklı günde görülen çiftlerin tüm çiftlere oranı
    - repeat_event_rate: daha önce aynı müşterice alınmış bir ürünün olaylarının
      tüm olaylara oranı (çift başına ilk olay hariç)
    """
    pairs = events.group_by("cust_idx", "item_idx").len()
    n_pairs = pairs.height
    n_events = events.height
    per_customer = events.group_by("cust_idx").len()
    return {
        "n_raw_rows": n_raw_rows,
        "n_events": n_events,
        "merge_loss_rate": 1 - n_events / n_raw_rows if n_raw_rows else 0.0,
        "n_customers_with_events": per_customer.height,
        "n_items_with_events": events["item_idx"].n_unique(),
        "n_pairs": n_pairs,
        "repeat_pair_rate": float((pairs["len"] >= 2).mean()) if n_pairs else 0.0,
        "repeat_event_rate": (n_events - n_pairs) / n_events if n_events else 0.0,
        "events_per_customer_median": float(per_customer["len"].median()) if per_customer.height else 0.0,
        "date_min": str(events["date"].min()),
        "date_max": str(events["date"].max()),
    }
