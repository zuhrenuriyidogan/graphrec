# rec_eval_hm.py -- metrik fonksiyonlari (K15) ve tie_key (K17)
# Iki uygulama var: metrics_one (saf Python, tek musteri) ve metrics_fast (polars, toplu).
# Kaba kuvvet testi (Asama 3 madde 2) ikisinin 1e-12 icinde ayni oldugunu dogrular.
import math

import numpy as np
import polars as pl

K_TOP = 20
KS = (5, 10, 20)
METRIC_COLS = ["recall@5", "recall@10", "recall@20", "ndcg@5", "ndcg@10", "ndcg@20",
               "hitrate@10", "mrr@10"]
TIE_MULT = 2654435761
TIE_MOD = 2 ** 32


def tie_key(item_idx):
    """K17: (item_idx * 2654435761) mod 2^32; esit skorda kucuk olan once."""
    if isinstance(item_idx, (int, np.integer)):
        return (int(item_idx) * TIE_MULT) % TIE_MOD
    arr = np.asarray(item_idx, dtype=np.uint64)
    return (arr * np.uint64(TIE_MULT)) % np.uint64(TIE_MOD)


def tie_key_expr(col="item_idx"):
    return ((pl.col(col).cast(pl.UInt64) * TIE_MULT) % TIE_MOD).alias("tie_key")


def metrics_one(ranked, relevant):
    """Saf Python. ranked: rank 1..20 sirasinda item_idx listesi; relevant: bos olmayan kume."""
    n_rel = len(relevant)
    if n_rel == 0:
        raise ValueError("ilgili kume bos olamaz (K8: musteri gorevden cikar)")
    hits = [1 if it in relevant else 0 for it in ranked]
    out = {}
    for k in KS:
        out[f"recall@{k}"] = sum(hits[:k]) / n_rel
    for k in KS:
        dcg = sum(hits[i] / math.log2(i + 2) for i in range(min(k, len(hits))))
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(n_rel, k)))
        out[f"ndcg@{k}"] = dcg / idcg
    out["hitrate@10"] = 1.0 if sum(hits[:10]) > 0 else 0.0
    first = next((i for i, h in enumerate(hits[:10]) if h), None)
    out["mrr@10"] = 0.0 if first is None else 1.0 / (first + 1)
    return out


def metrics_fast(preds, relevant):
    """Toplu hesap. preds: cust_idx, rank (1..20), item_idx. relevant: cust_idx, item_idx.
    Donus: musteri basina METRIC_COLS (yalnizca relevant'taki musteriler)."""
    n_rel = relevant.group_by("cust_idx").agg(pl.len().alias("n_rel"))
    hits = (
        preds.select("cust_idx", "rank", "item_idx")
        .join(relevant.select("cust_idx", "item_idx").with_columns(pl.lit(1).alias("hit")),
              on=["cust_idx", "item_idx"], how="left")
        .with_columns(pl.col("hit").fill_null(0))
        .with_columns((pl.col("hit") / (pl.col("rank") + 1).cast(pl.Float64).log(2)).alias("gain"))
    )
    agg = []
    for k in KS:
        agg.append(pl.col("hit").filter(pl.col("rank") <= k).sum().alias(f"h{k}"))
        agg.append(pl.col("gain").filter(pl.col("rank") <= k).sum().alias(f"dcg{k}"))
    agg.append(pl.col("rank").filter((pl.col("hit") == 1) & (pl.col("rank") <= 10)).min().alias("first10"))
    per = hits.group_by("cust_idx").agg(agg)
    per = n_rel.join(per, on="cust_idx", how="left").fill_null(0)

    idcg_table = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(2, K_TOP + 2)))])
    cols = []
    for k in KS:
        cols.append((pl.col(f"h{k}") / pl.col("n_rel")).alias(f"recall@{k}"))
    for k in KS:
        idcg = pl.col("n_rel").clip(upper_bound=k).map_elements(
            lambda m: float(idcg_table[m]), return_dtype=pl.Float64)
        cols.append((pl.col(f"dcg{k}") / idcg).alias(f"ndcg@{k}"))
    cols.append((pl.col("h10") > 0).cast(pl.Float64).alias("hitrate@10"))
    cols.append(pl.when(pl.col("first10") > 0).then(1.0 / pl.col("first10")).otherwise(0.0).alias("mrr@10"))
    return per.select(pl.col("cust_idx"), pl.col("n_rel"), *cols).sort("cust_idx")
