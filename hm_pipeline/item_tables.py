"""K5, K12: item_index ve item_static -- yalnızca articles.csv'den, işlemden bağımsız."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .config import (
    FORBIDDEN_ITEM_STATIC_COLUMNS,
    ITEM_CATEGORICAL_COLUMNS,
    ITEM_DECODE_NAME_COLUMNS,
    UNKNOWN_CODES,
    UNKNOWN_LABELS,
)


def build_item_index(articles: pl.LazyFrame) -> pl.DataFrame:
    """K5: item_idx = article_id artan sırasına göre 0..n-1 (cold ürünler de dahil)."""
    df = (
        articles.select("article_id")
        .unique()
        .sort("article_id")
        .with_row_index("item_idx")
        .select("item_idx", "article_id")
        .collect()
    )
    n = df.height
    expected = set(range(n))
    actual = set(df["item_idx"].to_list())
    if actual != expected:
        raise AssertionError("item_idx 0..n-1 aralığında tekil değil (K5 ihlali)")
    if df["article_id"].n_unique() != n:
        raise AssertionError("article_id tekil değil")
    return df


def _unknown_mask(df: pl.DataFrame, col: str, name_col: str | None) -> pl.Expr:
    """K12 "bilinmiyor": null, kod -1 ya da etiketi Unknown/Undefined olan satırlar."""
    mask = pl.col(col).is_null()
    if df.schema[col].is_numeric():
        mask = mask | pl.col(col).is_in(list(UNKNOWN_CODES))
    label = name_col if name_col and name_col in df.columns else col
    if df.schema[label] == pl.String:
        mask = mask | pl.col(label).str.to_lowercase().is_in(list(UNKNOWN_LABELS))
    return mask


def _categorical_idx(df: pl.DataFrame, col: str, idx_col: str, name_col: str | None = None) -> pl.DataFrame:
    """Kategorik KOD sütununu 0'dan başlayan *_idx'e çevirir (K12):
    0 = bilinmiyor (null, -1, etiketi Unknown/Undefined), 1.. = kalan kodlar artan sırayla."""
    unknown = _unknown_mask(df, col, name_col)
    known_values = df.filter(~unknown).select(col).unique().sort(col)
    mapping = known_values.with_row_index(idx_col).with_columns(
        (pl.col(idx_col) + 1).alias(idx_col)
    )
    out = df.join(mapping, on=col, how="left")
    out = out.with_columns(
        pl.when(unknown).then(0).otherwise(pl.col(idx_col)).fill_null(0).cast(pl.Int32).alias(idx_col)
    )
    return out


def build_item_static(articles: pl.LazyFrame, item_index: pl.DataFrame) -> pl.DataFrame:
    """K12: yalnızca articles.csv sütunları + her kategorik sütun için *_idx (0=bilinmiyor).

    İşlem tablosuna hiç bakmaz; first_seen/fiyat/satış sayısı gibi hiçbir
    zamana-bağlı sütun içermez (bu en sık yapılan sızıntı hatasıdır, K14).
    """
    available = set(articles.collect_schema().names())
    name_of = dict(ITEM_DECODE_NAME_COLUMNS)
    cols_needed = ["article_id", "detail_desc"] + [c for c, _ in ITEM_CATEGORICAL_COLUMNS]
    name_cols = sorted({name_of[c] for c, _ in ITEM_CATEGORICAL_COLUMNS} & available - set(cols_needed))
    df = articles.select(cols_needed + name_cols).collect()

    forbidden_present = FORBIDDEN_ITEM_STATIC_COLUMNS & set(df.columns)
    if forbidden_present:
        raise AssertionError(
            f"item_static'e işlemden türeyen sütun sızdı (K12/K14 ihlali): {forbidden_present}"
        )

    for code_col, idx_col in ITEM_CATEGORICAL_COLUMNS:
        df = _categorical_idx(df, code_col, idx_col, name_of.get(code_col))

    df = item_index.join(df, on="article_id", how="left")

    if df.height != item_index.height:
        raise AssertionError("item_static satır sayısı item_index ile eşleşmiyor")
    if df["item_idx"].n_unique() != df.height:
        raise AssertionError("item_static.item_idx tekil değil")

    ordered_cols = (
        ["item_idx", "article_id"]
        + [c for pair in ITEM_CATEGORICAL_COLUMNS for c in pair]
        + ["detail_desc"]
    )
    return df.select(ordered_cols)


def build_item_decoded_for_hash(articles: pl.LazyFrame, item_index: pl.DataFrame) -> pl.DataFrame:
    """Aşama 4 madde 2 hash karşılaştırması için: *_idx DEĞİL, articles.csv'nin
    kendi orijinal metin etiketleri (*_name). K12 *_idx'in ürün sırasını
    pinlemediği için iki bağımsız implementasyon aynı etikete farklı sayı
    verebilir -- bu gerçek bir hata değildir, dolayısıyla karşılaştırmaya
    girmemelidir. Burada hiçbir *_idx üretilmez/kullanılmaz."""
    name_cols = sorted({name_col for _, name_col in ITEM_DECODE_NAME_COLUMNS})
    cols_needed = ["article_id", "detail_desc"] + name_cols
    df = articles.select(cols_needed).collect()
    df = item_index.join(df, on="article_id", how="left")
    if df.height != item_index.height:
        raise AssertionError("item_decoded satır sayısı item_index ile eşleşmiyor")
    ordered_cols = ["item_idx", "article_id"] + name_cols + ["detail_desc"]
    return df.select(ordered_cols)


def write_item_tables(item_index: pl.DataFrame, item_static: pl.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    item_index.write_parquet(out_dir / "item_index.parquet")
    item_static.write_parquet(out_dir / "item_static.parquet")
