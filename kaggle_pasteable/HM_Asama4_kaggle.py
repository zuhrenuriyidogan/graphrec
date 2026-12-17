"""HM Aşama 4 -- 30 kontrollük sızıntı denetimi + enjeksiyon testi, Kaggle tek dosya kopyası.

Kaynak: hm_pipeline/sizinti_denetimi.py (ve kontrol 23 / enjeksiyonlar için windows.py'deki
üretici fonksiyonları). Mantık birebir aynıdır; paket importu yoktur. Her `# %%` bir hücredir.

Girdi: HM_Asama1_kaggle.py ve HM_Asama2_kaggle.py çıktıları + ham CSV'ler.
Çıktı: {STAGE2_DIR}/{tier}/sizinti_denetimi_cikti.txt
Kontroller 26-29: Aşama 3'ün `top_k` ve `score_frame` fonksiyonları aynı not defterinde
tanımlıysa (ya da import edilebiliyorsa) kullanılır; yoksa BEKLEMEDE.
"""

# %% [Hücre 1: kurulum, yollar]
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import random
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import polars as pl

DATA_DIR = Path("/kaggle/working/data/raw")          # içinde data/raw/*.csv
STAGE1_DIR = Path("/kaggle/working/data/stage1")
STAGE2_DIR = Path("/kaggle/working/data/stage2")
TIERS = ["smoke", "tune", "v1"]
TIERS_2019 = ["smoke", "v1"]  # v1.8: 2019 birincil test paketleri (Aşama 2'nin {tier}-2019 klasörleri)
RUN_INJECTION = True       # kontrol 30 (v1'de birkaç dakika sürer)

LAST_N_DAYS = (7, 14, 28)
PRICE_LAST_DAYS = 28
ITEM_TYPE_COL = "product_type_no"


# %% [Hücre 2: kontrol 23 ve enjeksiyonlar için üretici fonksiyonları (windows.py)]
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


# %% [Hücre 3: sızıntı denetimi -- 30 kontrol ve enjeksiyon testi]
# --- Belgeden bağımsız olarak yazılmış tanımlar (üretici config'inden okunmaz) ---------
RULEBOOK_WINDOWS = {  # Bölüm 2.2
    "cv1": ("2020-08-26", "2020-09-01"),
    "cv2": ("2020-09-02", "2020-09-08"),
    "val": ("2020-09-09", "2020-09-15"),
    "test": ("2020-09-16", "2020-09-22"),
}
# v1.8: 2019 birincil test paketi; dört pencere 364 gün geri (üreticinin config.WINDOWS_2019'undan bağımsız yazıldı)
RULEBOOK_WINDOWS_2019 = {
    "cv1": ("2019-08-28", "2019-09-03"),
    "cv2": ("2019-09-04", "2019-09-10"),
    "val": ("2019-09-11", "2019-09-17"),
    "test": ("2019-09-18", "2019-09-24"),
}
KLASOR_EKI = ""             # 2019: stage2 klasörü {tier}-2019
WINDOW_ORDER = ["cv1", "cv2", "val", "test"]
RULEBOOK_WINDOWS_2020 = dict(RULEBOOK_WINDOWS)
DATA_START, DATA_END = date(2018, 9, 20), date(2020, 9, 22)  # Bölüm 1
BUCKET_THRESHOLDS = {"smoke": 10, "tune": 100, "v1": 200, "full": 1000}  # K2
N_ITEMS = 105_542  # K5
FORBIDDEN_ITEM_COLUMNS = {  # K12/K14
    "price", "first_seen", "n_train", "age_days", "n_last7", "n_last14", "n_last28",
    "price_mean", "price_last28", "rel_price", "is_warm",
}
TARGET_HASH_COLUMNS = ["customer_id", "item_idx", "tdate", "is_repeat", "is_cold", "in_last_basket"]
PRICE_RTOL = 1e-5

PASS, FAIL, PENDING = "GEÇTİ", "BAŞARISIZ", "BEKLEMEDE"


def _d(s: str) -> date:
    return date.fromisoformat(s)


def default_producer(events: pl.DataFrame, item_static: pl.DataFrame, cut: str) -> pl.DataFrame:
    """Kontrol 23 için üreticinin kendisi (bilinçli istisna)."""
    return build_item_dyn(build_blocks_train(events, cut), item_static, cut)


@dataclass
class Package:
    tier: str
    events: pl.DataFrame
    item_static: pl.DataFrame
    samples: dict[str, pl.DataFrame]          # kademe -> cust_idx, customer_id, bucket
    windows: dict[str, dict[str, pl.DataFrame]]  # pencere -> blocks_train/targets/item_dyn
    config: dict                               # {out}/{tier}/config_hm_v1.json["stage2"]
    article_columns: list[str]
    producer: Callable = field(default=default_producer)


@dataclass
class Reference:
    """Ham veriden (paketten bağımsız) bir kez hesaplanan referanslar; enjeksiyonlar bunlara dokunmaz."""
    bucket_sample_ids: set[str]                 # K2 kuralı customers.csv'den yeniden uygulanınca
    raw_n_train: dict[str, pl.DataFrame]        # pencere -> item_idx, n_train (ham işlemlerden)
    raw_keys: pl.DataFrame | None = None        # ham (customer, article, gün) kümesi -> cust_idx, item_idx, date
    stage3: dict = field(default_factory=dict)  # Aşama 3 fonksiyonları: "top_k", "score_frame"


# --------------------------------------------------------------------------------------
# Yükleme
# --------------------------------------------------------------------------------------
def load_package(data_dir: Path, stage1_dir: Path, stage2_dir: Path, tier: str) -> Package:
    out = stage2_dir / f"{tier}{KLASOR_EKI}"
    samples = {
        t: pl.read_parquet(stage1_dir / f"customer_sample_{t}.parquet")
        for t in BUCKET_THRESHOLDS
        if (stage1_dir / f"customer_sample_{t}.parquet").exists()
    }
    windows = {
        w: {
            "blocks_train": pl.read_parquet(out / w / "blocks_train.parquet"),
            "targets": pl.read_parquet(out / w / "targets.parquet"),
            "item_dyn": pl.read_parquet(out / w / "item_dyn.parquet"),
        }
        for w in WINDOW_ORDER
    }
    articles_header = pl.read_csv(data_dir / "data/raw/articles.csv", n_rows=1).columns
    return Package(
        tier=tier,
        events=pl.read_parquet(out / "events.parquet"),
        item_static=pl.read_parquet(stage1_dir / "item_static.parquet"),
        samples=samples,
        windows=windows,
        config=json.loads((out / "config_hm_v1.json").read_text())["stage2"],
        article_columns=articles_header,
    )


def build_reference(data_dir: Path, pkg: Package, item_index: pl.DataFrame) -> Reference:
    customers = pl.read_csv(data_dir / "data/raw/customers.csv", columns=["customer_id"])
    thr = BUCKET_THRESHOLDS[pkg.tier]
    bucket_ids = set(
        customers.filter(
            pl.col("customer_id").str.slice(0, 8).str.to_integer(base=16) % 1000 < thr
        )["customer_id"].to_list()
    )
    tx = (
        pl.scan_csv(data_dir / "data/raw/transactions_train.csv")
        .select("customer_id", "article_id", pl.col("t_dat").cast(pl.String).str.to_date().alias("date"))
        .filter(pl.col("customer_id").is_in(list(bucket_ids)))
        .unique(["customer_id", "article_id", "date"])  # n_train olay sayar (K3)
        .join(item_index.lazy().select("item_idx", "article_id"), on="article_id", how="left")
        .collect()
    )
    raw_n_train = {
        w: tx.filter(pl.col("date") < _d(cut)).group_by("item_idx").len().rename({"len": "n_train"})
        for w, (cut, _) in RULEBOOK_WINDOWS.items()
    }
    raw_keys = tx.join(
        pkg.samples[pkg.tier].select(pl.col("cust_idx").cast(pl.Int32), "customer_id"), on="customer_id", how="left"
    ).select("cust_idx", pl.col("item_idx").cast(pl.Int32), "date")
    return Reference(bucket_sample_ids=bucket_ids, raw_n_train=raw_n_train, raw_keys=raw_keys)


# --------------------------------------------------------------------------------------
# Yardımcılar (bağımsız tanımlar)
# --------------------------------------------------------------------------------------
def _sample(pkg: Package) -> pl.DataFrame:
    return pkg.samples[pkg.tier]


def _keys(df: pl.DataFrame) -> pl.DataFrame:
    return df.select("cust_idx", "item_idx", "date")


def _window_events(pkg: Package, cut: str, end: str) -> pl.DataFrame:
    return pkg.events.filter((pl.col("date") >= _d(cut)) & (pl.col("date") <= _d(end)))


def _expected_targets(pkg: Package, cut: str, end: str) -> pl.DataFrame:
    """Bölüm 2.3, events.parquet'ten doğrudan: geçmişi olan müşterinin penceredeki ilk günü."""
    hist_c = pkg.events.filter(pl.col("date") < _d(cut)).select("cust_idx").unique()
    fut = _window_events(pkg, cut, end).join(hist_c, on="cust_idx", how="semi")
    first = fut.group_by("cust_idx").agg(pl.col("date").min().alias("tdate"))
    return (
        fut.join(first, on="cust_idx")
        .filter(pl.col("date") == pl.col("tdate"))
        .select("cust_idx", "item_idx", "tdate")
        .unique()
    )


def target_content_hash(targets: pl.DataFrame, sample: pl.DataFrame) -> str:
    """Hash tarifi (AGENTS.md): cust_idx yerine customer_id, sabit sütun sırası, write_csv varsayılanı."""
    df = (
        targets.join(sample.select(pl.col("cust_idx").cast(pl.Int32), "customer_id"), on="cust_idx", how="left")
        .select(TARGET_HASH_COLUMNS)
        .sort("customer_id", "item_idx")
    )
    return hashlib.sha256(df.write_csv().encode("utf-8")).hexdigest()


def _n(df: pl.DataFrame) -> int:
    return df.height


def _result(bad: list[str]) -> tuple[str, str]:
    return (FAIL, "; ".join(bad)) if bad else (PASS, "")


# --------------------------------------------------------------------------------------
# A. Pencere ve zaman (1-6)
# --------------------------------------------------------------------------------------
def c01(pkg, ref):
    bad = []
    cfg = {w: (v["cut"], v["end"]) for w, v in pkg.config["windows"].items()}
    if cfg != RULEBOOK_WINDOWS:
        bad.append(f"config pencereleri belgeden farklı: {cfg}")
    cuts = [_d(RULEBOOK_WINDOWS[w][0]) for w in WINDOW_ORDER]
    if not all(a < b for a, b in zip(cuts, cuts[1:])) or not cuts[-1] < DATA_END:
        bad.append("cv1_cut < cv2_cut < val_cut < test_cut < veri_sonu sağlanmıyor")
    return _result(bad)


def c02(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:
        mx = pkg.windows[w]["blocks_train"]["date"].max()
        if mx is not None and mx >= _d(RULEBOOK_WINDOWS[w][0]):
            bad.append(f"{w}: blocks_train en geç olay {mx} >= cut")
    return _result(bad)


def c03(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:  # her pencere = events'in kesim öncesi (başka pencereden türetilmez)
        exp = _keys(pkg.events.filter(pl.col("date") < _d(RULEBOOK_WINDOWS[w][0])))
        got = _keys(pkg.windows[w]["blocks_train"])
        if _n(exp.join(got, on=["cust_idx", "item_idx", "date"], how="anti")) or \
           _n(got.join(exp, on=["cust_idx", "item_idx", "date"], how="anti")):
            bad.append(f"{w}: blocks_train != events(date < cut)")
    for a, b in zip(WINDOW_ORDER, WINDOW_ORDER[1:]):
        missing = _keys(pkg.windows[a]["blocks_train"]).join(
            _keys(pkg.windows[b]["blocks_train"]), on=["cust_idx", "item_idx", "date"], how="anti"
        )
        if _n(missing):
            bad.append(f"blocks_train_{a} ⊄ blocks_train_{b} ({_n(missing)} satır)")
    return _result(bad)


def c04(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:
        cut, end = RULEBOOK_WINDOWS[w]
        t = pkg.windows[w]["targets"]
        out = t.filter((pl.col("tdate") < _d(cut)) | (pl.col("tdate") > _d(end)))
        if _n(out):
            bad.append(f"{w}: {_n(out)} hedef satırı cut ≤ tdate ≤ end dışında")
    return _result(bad)


def c05(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:
        cut, _ = RULEBOOK_WINDOWS[w]
        last = pkg.events.filter(pl.col("date") < _d(cut)).group_by("cust_idx").agg(pl.col("date").max().alias("last"))
        t = pkg.windows[w]["targets"].join(last, on="cust_idx", how="left")
        viol = t.filter(pl.col("last").is_not_null() & (pl.col("last") >= pl.col("tdate")))
        if _n(viol):
            bad.append(f"{w}: {_n(viol)} hedef satırında tdate geçmişten sonra değil")
    return _result(bad)


def c06(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:
        cut, end = RULEBOOK_WINDOWS[w]
        t = pkg.windows[w]["targets"]
        per = t.group_by("cust_idx").agg(pl.col("tdate").n_unique().alias("k"), pl.col("tdate").first())
        if _n(per.filter(pl.col("k") != 1)):
            bad.append(f"{w}: müşteri başına birden çok hedef günü")
        exp = _expected_targets(pkg, cut, end).select("cust_idx", "tdate").unique()
        got = per.select("cust_idx", "tdate")
        if _n(exp.join(got, on=["cust_idx", "tdate"], how="anti")) or \
           _n(got.join(exp, on=["cust_idx", "tdate"], how="anti")):
            bad.append(f"{w}: hedef günü penceredeki en erken alışveriş günü değil / müşteri eksik-fazla")
    return _result(bad)


# --------------------------------------------------------------------------------------
# B. Olay tablosu (7-11)
# --------------------------------------------------------------------------------------
def c07(pkg, ref):
    bad = []
    dup = pkg.events.select("cust_idx", "item_idx", "date").is_duplicated().sum()
    if dup:
        bad.append(f"events: {dup} yinelenen (customer, article, date)")
    if ref.raw_keys is not None:  # olay kümesi = ham işlemlerin (müşteri, ürün, gün) kümesi, tüm tarihler
        k = ["cust_idx", "item_idx", "date"]
        ev = _keys(pkg.events).with_columns(pl.col("cust_idx").cast(pl.Int32), pl.col("item_idx").cast(pl.Int32))
        miss = _n(ref.raw_keys.join(ev, on=k, how="anti"))
        extra = _n(ev.join(ref.raw_keys, on=k, how="anti"))
        if miss or extra:
            bad.append(f"events ham işlemlerle birebir değil (eksik {miss}, fazla {extra})")
    return _result(bad)


def c08(pkg, ref):
    lo, hi = pkg.events["date"].min(), pkg.events["date"].max()
    bad = []
    if lo is not None and (lo < DATA_START or hi > DATA_END):
        bad.append(f"events tarih aralığı {lo}..{hi}, beklenen {DATA_START}..{DATA_END}")
    return _result(bad)


def c09(pkg, ref):
    bad = []
    sample_ids = set(_sample(pkg)["customer_id"].to_list())
    if sample_ids != ref.bucket_sample_ids:
        bad.append(f"örneklem dosyası K2 kuralıyla aynı küme değil "
                   f"(fark {len(sample_ids ^ ref.bucket_sample_ids)})")
    ev_c = pkg.events.select("cust_idx").unique()
    outside = ev_c.join(_sample(pkg).select(pl.col("cust_idx").cast(pl.Int32)), on="cust_idx", how="anti")
    if _n(outside):
        bad.append(f"events'te örneklem dışı {_n(outside)} müşteri")
    return _result(bad)


def c10(pkg, ref):
    order = [t for t in ["smoke", "tune", "v1", "full"] if t in pkg.samples]
    bad = []
    for a, b in zip(order, order[1:]):
        if not set(pkg.samples[a]["customer_id"].to_list()) <= set(pkg.samples[b]["customer_id"].to_list()):
            bad.append(f"{a} ⊄ {b}")
    return _result(bad)


def c11(pkg, ref):
    bad = []
    s = _sample(pkg)
    if s["cust_idx"].n_unique() != s.height or s["customer_id"].n_unique() != s.height:
        bad.append("örneklemde cust_idx <-> customer_id birebir değil")
    allowed = s.select(pl.col("cust_idx").cast(pl.Int32))
    for w in WINDOW_ORDER:
        for name in ("blocks_train", "targets"):
            c = pkg.windows[w][name].select("cust_idx").unique()
            n_out = _n(c.join(allowed, on="cust_idx", how="anti"))
            if n_out:
                bad.append(f"{w}/{name}: örneklem dışı {n_out} müşteri")
    return _result(bad)


# --------------------------------------------------------------------------------------
# C. Hedef ve bayraklar (12-18)
# --------------------------------------------------------------------------------------
def c12(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:
        hist = pkg.windows[w]["blocks_train"].select("cust_idx", "item_idx").unique().with_columns(pl.lit(True).alias("exp"))
        t = pkg.windows[w]["targets"].join(hist, on=["cust_idx", "item_idx"], how="left").with_columns(pl.col("exp").fill_null(False))
        n = _n(t.filter(pl.col("exp") != pl.col("is_repeat")))
        if n:
            bad.append(f"{w}: {n} satırda is_repeat bağımsız hesapla tutarsız")
    return _result(bad)


def c13(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:
        dyn = pkg.windows[w]["item_dyn"].select("item_idx", (pl.col("n_train") == 0).alias("exp"))
        t = pkg.windows[w]["targets"].join(dyn, on="item_idx", how="left")
        n = _n(t.filter(pl.col("exp").is_null() | (pl.col("exp") != pl.col("is_cold"))))
        if n:
            bad.append(f"{w}: {n} satırda is_cold != (item_dyn.n_train == 0)")
    return _result(bad)


def c14(pkg, ref):
    """Kritik: new_item hedef çiftleri (is_repeat=False) blocks_train'de yok."""
    bad = []
    for w in WINDOW_ORDER:
        new_pairs = pkg.windows[w]["targets"].filter(~pl.col("is_repeat")).select("cust_idx", "item_idx")
        leaked = new_pairs.join(pkg.windows[w]["blocks_train"].select("cust_idx", "item_idx").unique(),
                                on=["cust_idx", "item_idx"], how="semi")
        if _n(leaked):
            bad.append(f"{w}: {_n(leaked)} new_item hedef çifti blocks_train'de var")
    return _result(bad)


def c15(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:
        b = pkg.windows[w]["blocks_train"]
        last = b.group_by("cust_idx").agg(pl.col("date").max().alias("last"))
        basket = (b.join(last, on="cust_idx").filter(pl.col("date") == pl.col("last"))
                  .select("cust_idx", "item_idx").unique().with_columns(pl.lit(True).alias("exp")))
        t = pkg.windows[w]["targets"].join(basket, on=["cust_idx", "item_idx"], how="left").with_columns(pl.col("exp").fill_null(False))
        n = _n(t.filter(pl.col("exp") != pl.col("in_last_basket")))
        if n:
            bad.append(f"{w}: {n} satırda in_last_basket yanlış")
    return _result(bad)


def c16(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:
        tc = pkg.windows[w]["targets"].select("cust_idx").unique()
        n = _n(tc.join(pkg.windows[w]["blocks_train"].select("cust_idx").unique(), on="cust_idx", how="anti"))
        if n:
            bad.append(f"{w}: geçmişi olmayan {n} hedef müşteri")
    return _result(bad)


def c17(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:
        cut, end = RULEBOOK_WINDOWS[w]
        exp = _expected_targets(pkg, cut, end)
        got = pkg.windows[w]["targets"].select("cust_idx", "item_idx", "tdate")
        k = ["cust_idx", "item_idx", "tdate"]
        miss, extra = _n(exp.join(got, on=k, how="anti")), _n(got.join(exp, on=k, how="anti"))
        if miss or extra or got.is_duplicated().any():
            bad.append(f"{w}: hedef kümesi ilk gün sepetiyle aynı değil (eksik {miss}, fazla {extra})")
    peer = pkg.config.get("_peer_hashes")
    if peer:
        for w in WINDOW_ORDER:
            p = peer.get(f"target_hash_{w}")
            if p and not target_content_hash(pkg.windows[w]["targets"], _sample(pkg)).startswith(p):
                bad.append(f"{w}: target_hash ikinci uygulamayla aynı değil")
    return _result(bad)


def c18(pkg, ref):
    bad = []
    fps = pkg.config.get("target_fingerprints", {})
    hashes = pkg.config.get("content_hashes", {})
    for w in WINDOW_ORDER:
        h = target_content_hash(pkg.windows[w]["targets"], _sample(pkg))
        if hashes.get(f"target_hash_{w}") != h or fps.get(f"target_hash_{w}") != h[:12]:
            bad.append(f"{w}: hedef parmak izi config'tekiyle aynı değil")
    return _result(bad)


# --------------------------------------------------------------------------------------
# D. Ürün tablosu (19-25)
# --------------------------------------------------------------------------------------
def c19(pkg, ref):
    cols = set(pkg.item_static.columns)
    allowed = set(pkg.article_columns) | {"item_idx"} | {c for c in cols if c.endswith("_idx")}
    bad = []
    if cols - allowed:
        bad.append(f"articles.csv'de olmayan sütunlar: {sorted(cols - allowed)}")
    if cols & FORBIDDEN_ITEM_COLUMNS:
        bad.append(f"işlemden türeyen sütun: {sorted(cols & FORBIDDEN_ITEM_COLUMNS)}")
    return _result(bad)


def c20(pkg, ref):
    s = pkg.item_static
    bad = []
    if s.height != N_ITEMS:
        bad.append(f"item_static {s.height} satır, {N_ITEMS} bekleniyor")
    if s["item_idx"].n_unique() != s.height or set(s["item_idx"].to_list()) != set(range(s.height)):
        bad.append("item_idx tekil ve 0..n-1 değil")
    return _result(bad)


def expected_item_dyn(blocks: pl.DataFrame, item_static: pl.DataFrame, cut: str) -> pl.DataFrame:
    """K13'ün (ve AGENTS.md'deki son kararların) üreticiden bağımsız yazımı.
    Gün farkı paketteki day_idx'ten değil, tarihten hesaplanır."""
    c = _d(cut)
    b = blocks.select(
        pl.col("item_idx").cast(pl.Int32), "date", pl.col("price").cast(pl.Float64),
        (pl.lit(c) - pl.col("date")).dt.total_days().alias("days"),
    )
    types = item_static.select(pl.col("item_idx").cast(pl.Int32), "product_type_no")
    ta = b.join(types, on="item_idx").group_by("product_type_no").agg(pl.col("price").mean().alias("ta"))
    g = b["price"].mean()
    st = b.group_by("item_idx").agg(
        pl.len().alias("e_n_train"), pl.col("date").min().alias("e_first_seen"),
        pl.col("price").mean().alias("pm"),
        *[(pl.col("days") <= n).sum().alias(f"e_n_last{n}") for n in (7, 14, 28)],
        pl.col("price").filter(pl.col("days") <= 28).mean().alias("p28"),
    )
    return (
        types.join(st, on="item_idx", how="left").join(ta, on="product_type_no", how="left")
        .with_columns(pl.col("ta").fill_null(g),
                      *[pl.col(x).fill_null(0) for x in ["e_n_train", "e_n_last7", "e_n_last14", "e_n_last28"]])
        .with_columns(pl.col("pm").fill_null(pl.col("ta")).alias("e_price_mean"))
        .with_columns(pl.col("p28").fill_null(pl.col("e_price_mean")).alias("e_price_last28"),
                      (pl.col("e_price_mean") / pl.col("ta")).alias("e_rel_price"),
                      (pl.lit(c) - pl.col("e_first_seen")).dt.total_days().alias("e_age_days"),
                      (pl.col("e_n_train") > 0).alias("e_is_warm"))
        .select("item_idx", *[f"e_{x}" for x in ["n_train", "first_seen", "age_days", "n_last7", "n_last14",
                                                 "n_last28", "price_mean", "price_last28", "rel_price", "is_warm"]])
    )


def c21(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:
        dyn = pkg.windows[w]["item_dyn"].with_columns(pl.col("item_idx").cast(pl.Int32))
        cmp = dyn.select("item_idx", "n_train").join(
            ref.raw_n_train[w].rename({"n_train": "raw"}).with_columns(pl.col("item_idx").cast(pl.Int32)),
            on="item_idx", how="left").with_columns(pl.col("raw").fill_null(0))
        n = _n(cmp.filter(pl.col("raw") != pl.col("n_train")))
        if n:
            bad.append(f"{w}: {n} üründe n_train ham veriden yeniden sayımla aynı değil")
        exp = expected_item_dyn(pkg.windows[w]["blocks_train"], pkg.item_static, RULEBOOK_WINDOWS[w][0])
        j = dyn.join(exp, on="item_idx", how="full", coalesce=True)
        if j.height != dyn.height:
            bad.append(f"{w}: item_dyn ürün kümesi item_static ile aynı değil")
            continue
        for col in ["n_train", "n_last7", "n_last14", "n_last28", "first_seen", "age_days", "is_warm"]:
            k = _n(j.filter(~pl.col(col).eq_missing(pl.col(f"e_{col}").cast(j[col].dtype))))
            if k:
                bad.append(f"{w}: {k} üründe {col} bağımsız hesapla aynı değil")
        for col in ["price_mean", "price_last28", "rel_price"]:
            diff = (pl.col(col).cast(pl.Float64) - pl.col(f"e_{col}")).abs()
            k = _n(j.filter(pl.col(col).is_null() | pl.col(f"e_{col}").is_null()
                            | (diff > PRICE_RTOL * pl.col(f"e_{col}").abs() + 1e-9)))
            if k:
                bad.append(f"{w}: {k} üründe {col} bağımsız hesapla aynı değil")
    peer = pkg.config.get("_peer_hashes")
    if peer:
        for w in WINDOW_ORDER:
            p, mine = peer.get(f"item_dyn_hash_{w}"), pkg.config["content_hashes"].get(f"item_dyn_hash_{w}", "")
            if p and not mine.startswith(p):
                bad.append(f"{w}: item_dyn_hash ikinci uygulamayla aynı değil")
    return _result(bad)


def c22(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:
        fs = pkg.windows[w]["item_dyn"]["first_seen"].drop_nulls()
        if fs.len() and fs.max() >= _d(RULEBOOK_WINDOWS[w][0]):
            bad.append(f"{w}: first_seen >= cut")
    return _result(bad)


def c23(pkg, ref, seed: int = 0):
    """Pertürbasyon: hedef penceresi ve sonrasının ürünlerini rastgele değiştir, item_dyn aynı kalmalı."""
    bad = []
    rng = random.Random(seed)
    n_items = pkg.item_static.height
    for w in WINDOW_ORDER:
        cut, _ = RULEBOOK_WINDOWS[w]
        after = pkg.events["date"] >= _d(cut)
        rand_items = pl.Series("r", [rng.randrange(n_items) for _ in range(int(after.sum()))], dtype=pl.Int32)
        perturbed = pkg.events.with_columns(
            pl.when(after).then(pl.lit(0)).otherwise(pl.col("item_idx")).alias("item_idx")
        )
        idx = after.arg_true()
        perturbed = perturbed.with_columns(perturbed["item_idx"].scatter(idx, rand_items))
        try:
            got = pkg.producer(perturbed, pkg.item_static, cut)
        except Exception as e:  # noqa: BLE001 -- üretici hatası da başarısızlıktır
            bad.append(f"{w}: üretici pertürbe veride hata verdi ({e})")
            continue
        if not got.equals(pkg.windows[w]["item_dyn"]):
            bad.append(f"{w}: hedef penceresi değişince item_dyn değişti (sızıntı)")
    return _result(bad)


def c24(pkg, ref):
    bad = []
    types = pkg.item_static.select(pl.col("item_idx").cast(pl.Int32), "product_type_no")
    for w in WINDOW_ORDER:
        b = pkg.windows[w]["blocks_train"].select(pl.col("item_idx").cast(pl.Int32), pl.col("price").cast(pl.Float64))
        type_avg = b.join(types, on="item_idx").group_by("product_type_no").agg(pl.col("price").mean().alias("ta"))
        g = b["price"].mean()
        cold = (pkg.windows[w]["item_dyn"].filter(pl.col("n_train") == 0)
                .select(pl.col("item_idx").cast(pl.Int32), "price_mean")
                .join(types, on="item_idx", how="left").join(type_avg, on="product_type_no", how="left")
                .with_columns(pl.col("ta").fill_null(g)))
        off = cold.filter(((pl.col("price_mean").cast(pl.Float64) - pl.col("ta")).abs() > PRICE_RTOL * pl.col("ta").abs())
                          | pl.col("price_mean").is_null())
        if _n(off):
            bad.append(f"{w}: {_n(off)} satılmamış üründe fiyat ≠ ürün tipinin eğitim ortalaması")
    return _result(bad)


def c25(pkg, ref):
    bad = []
    for w in WINDOW_ORDER:
        d = pkg.windows[w]["item_dyn"]
        if _n(d.filter(pl.col("is_warm") != (pl.col("n_train") > 0))):
            bad.append(f"{w}: is_warm != (n_train > 0)")
        if d.height != N_ITEMS:
            bad.append(f"{w}: tam havuz {d.height}, {N_ITEMS} bekleniyor")
        st = pkg.config.get("window_stats", {}).get(w, {})
        if st and st.get("warm_pool_size") != int(d["is_warm"].sum()):
            bad.append(f"{w}: sıcak havuz boyutu istatistikle tutarsız")
    return _result(bad)


# --------------------------------------------------------------------------------------
# E. Puanlama ve enjeksiyon (26-30)
# --------------------------------------------------------------------------------------
# Aşama 3'ten yalnızca iki saf fonksiyon beklenir (önerilen sözleşme, AGENTS.md):
#   top_k(scores[cust_idx, item_idx, score], k=20) -> [cust_idx, rank 1..k, item_idx, score]
#       yüksek skor önce; eşitlikte tie_key(item_idx) küçük olan önce (K17)
#   score_frame(predictions[cust_idx, rank, item_idx], relevant[cust_idx, item_idx])
#       -> müşteri başına [cust_idx, recall@5/10/20, ndcg@5/10/20, hitrate@10, mrr@10] (K15)
# Test mantığı (kaba kuvvet, rastgele/kâhin model) bu denetimde; Aşama 3 kendini denetlemez.
STAGE3_FUNCS = {"top_k": "topk_helper_hm", "score_frame": "score_predictions_hm"}
METRICS = ["recall@5", "recall@10", "recall@20", "ndcg@5", "ndcg@10", "ndcg@20", "hitrate@10", "mrr@10"]
BRUTE_FORCE_N, BRUTE_FORCE_TOL = 5_000, 1e-12
ORACLE_ALARM_NDCG10 = 0.5  # bu düzeyin üstü gerçekçi değil: gelecek bilgisi alarmı


def _stage3_fn(ref: Reference, name: str):
    if name in ref.stage3:
        return ref.stage3[name]
    if callable(globals().get(name)):  # Kaggle: Aşama 3 hücresi aynı not defterinde
        return globals()[name]
    try:
        return getattr(importlib.import_module(STAGE3_FUNCS[name]), name, None)
    except ImportError:
        return None


def tie_key(item_idx: int) -> int:
    return (item_idx * 2654435761) % 2**32  # K17


def brute_force_metrics(ranked: list[int], relevant: set[int]) -> dict[str, float]:
    """K15 tanımları, saf Python (çok hedefli, R = ilgili küme, |R| >= 1)."""
    import math

    out = {}
    for k in (5, 10, 20):
        hits = [i for i, it in enumerate(ranked[:k]) if it in relevant]
        out[f"recall@{k}"] = len(hits) / len(relevant)
        dcg = sum(1 / math.log2(i + 2) for i in hits)
        idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
        out[f"ndcg@{k}"] = dcg / idcg
    top10 = ranked[:10]
    out["hitrate@10"] = float(any(it in relevant for it in top10))
    first = next((i for i, it in enumerate(top10) if it in relevant), None)
    out["mrr@10"] = 0.0 if first is None else 1 / (first + 1)
    return out


def _val_relevant(pkg: Package) -> pl.DataFrame:
    return pkg.windows["val"]["targets"].select("cust_idx", "item_idx")


def _predictions(rel: pl.DataFrame, pool: list[int], rng: random.Random, mode: str) -> pl.DataFrame:
    rows = []
    for c, items in rel.group_by("cust_idx").agg(pl.col("item_idx")).sort("cust_idx").iter_rows():
        items = list(items)
        if mode == "oracle":
            ranked = items[:20]
        elif mode == "mixed":
            ranked = rng.sample(items, k=rng.randint(0, min(len(items), 5)))
        else:
            ranked = []
        seen = set(ranked)
        length = min(20, len(set(pool) | set(items) | seen))  # küçük havuzda sonsuz döngü olmasın
        while len(ranked) < length:
            it = rng.choice(pool)
            if it not in seen:
                seen.add(it)
                ranked.append(it)
        if mode == "mixed":
            rng.shuffle(ranked)
        rows += [(c, r + 1, it) for r, it in enumerate(ranked)]
    return pl.DataFrame(rows, schema={"cust_idx": pl.Int32, "rank": pl.Int32, "item_idx": pl.Int32}, orient="row")


def c26(pkg, ref):
    top_k = _stage3_fn(ref, "top_k")
    if top_k is None:
        return PENDING, "top_k (topk_helper_hm) yok (Aşama 3)"
    rng = random.Random(26)
    rows = []
    for c in range(3):
        for it in rng.sample(range(pkg.item_static.height), min(60, pkg.item_static.height)):
            score = 1.0 if c == 0 else (round(rng.random(), 1) if c == 1 else (0.5 if it % 3 else rng.random()))
            rows.append((c, it, score))
    scores = pl.DataFrame(rows, schema={"cust_idx": pl.Int32, "item_idx": pl.Int32, "score": pl.Float64}, orient="row")
    exp = (scores.with_columns(((pl.col("item_idx").cast(pl.Int64) * 2654435761) % 2**32).alias("tk"))  # K17
           .sort(["cust_idx", "score", "tk"], descending=[False, True, False])
           .with_columns((pl.int_range(pl.len()).over("cust_idx") + 1).alias("rank"))
           .filter(pl.col("rank") <= 20).select("cust_idx", "rank", "item_idx"))
    got = top_k(scores, 20).select(pl.col("cust_idx").cast(pl.Int32), pl.col("rank").cast(pl.UInt32),
                                   pl.col("item_idx").cast(pl.Int32))
    exp = exp.with_columns(pl.col("rank").cast(pl.UInt32))
    k = ["cust_idx", "rank", "item_idx"]
    n = _n(exp.join(got, on=k, how="anti")) + _n(got.join(exp, on=k, how="anti"))
    return (PASS, "") if n == 0 else (FAIL, f"tie_key/20. sıra: {n} uyuşmaz satır")


def c27(pkg, ref):
    score = _stage3_fn(ref, "score_frame")
    if score is None:
        return PENDING, "score_frame (score_predictions_hm) yok (Aşama 3)"
    rng = random.Random(27)
    rel = _val_relevant(pkg)
    custs = rel["cust_idx"].unique().sort().to_list()
    rel = rel.filter(pl.col("cust_idx").is_in(rng.sample(custs, min(BRUTE_FORCE_N, len(custs)))))
    pool = pkg.windows["val"]["item_dyn"].filter(pl.col("is_warm"))["item_idx"].to_list()
    preds = _predictions(rel, pool, rng, "mixed")
    got = score(preds, rel).sort("cust_idx")
    relsets = {c: set(i) for c, i in rel.group_by("cust_idx").agg(pl.col("item_idx")).iter_rows()}
    ranked = {c: i for c, i in preds.sort("cust_idx", "rank").group_by("cust_idx", maintain_order=True).agg(pl.col("item_idx")).iter_rows()}
    worst = 0.0
    for row in got.iter_rows(named=True):
        bf = brute_force_metrics(ranked[row["cust_idx"]], relsets[row["cust_idx"]])
        worst = max(worst, *(abs(bf[m] - row[m]) for m in METRICS))
    if got.height != len(relsets):
        return FAIL, f"score_frame {got.height} müşteri döndürdü, {len(relsets)} bekleniyor"
    return (PASS, f"{got.height} müşteri, en büyük fark {worst:.1e}") if worst <= BRUTE_FORCE_TOL else \
        (FAIL, f"kaba kuvvetten en büyük fark {worst:.3e} > {BRUTE_FORCE_TOL}")


def _model_metrics(pkg, ref, mode: str, seed: int) -> dict[str, float] | None:
    score = _stage3_fn(ref, "score_frame")
    if score is None:
        return None
    rel = _val_relevant(pkg)
    pool = pkg.windows["val"]["item_dyn"].filter(pl.col("is_warm"))["item_idx"].to_list()
    got = score(_predictions(rel, pool, random.Random(seed), mode), rel)
    return {m: float(got[m].mean()) for m in METRICS} | {"pool": len(pool)}


def c28(pkg, ref):
    m = _model_metrics(pkg, ref, "random", 28)
    if m is None:
        return PENDING, "score_frame (score_predictions_hm) yok (Aşama 3)"
    level = min(1.0, 20 / m["pool"])  # tek ilgili ürün için beklenen recall@20
    small_pool = m["pool"] <= 20      # havuz 20'den küçükse rastgele model de her şeyi bulur
    ok = m["recall@20"] <= 3 * level + 1e-3 and (small_pool or m["ndcg@10"] < ORACLE_ALARM_NDCG10)
    return (PASS if ok else FAIL), f"rastgele recall@20={m['recall@20']:.5f} (rastgele düzey ≈{level:.5f})"


def c29(pkg, ref):
    m = _model_metrics(pkg, ref, "oracle", 29)
    if m is None:
        return PENDING, "score_frame (score_predictions_hm) yok (Aşama 3)"
    alarm = m["ndcg@10"] > ORACLE_ALARM_NDCG10
    return (PASS if alarm else FAIL), f"kâhin ndcg@10={m['ndcg@10']:.3f}, alarm={'var' if alarm else 'YOK'}"


CHECKS: dict[int, tuple[str, Callable]] = {
    1: ("A1 cv1_cut < cv2_cut < val_cut < test_cut < veri_sonu", c01),
    2: ("A2 blocks_train en geç olay < cut", c02),
    3: ("A3 blocks_train cv1 ⊂ cv2 ⊂ val ⊂ test", c03),
    4: ("A4 cut ≤ tdate ≤ end", c04),
    5: ("A5 hedef günü geçmişin tüm günlerinden sonra", c05),
    6: ("A6 müşteri başına tek hedef günü = penceredeki en erken gün", c06),
    7: ("B7 (customer, article, date) tekil ve ham işlemlerle birebir", c07),
    8: ("B8 veri aralığı dışında tarih yok", c08),
    9: ("B9 örneklem kuralı yeniden hesaplanınca aynı küme", c09),
    10: ("B10 %1 ⊂ %10 ⊂ %20", c10),
    11: ("B11 aynı müşteri kümesi tüm pencerelerde", c11),
    12: ("C12 is_repeat bağımsız hesapla tutarlı", c12),
    13: ("C13 is_cold = item_dyn.n_train == 0", c13),
    14: ("C14 new_item hedef çiftleri blocks_train'de yok (kritik)", c14),
    15: ("C15 in_last_basket doğru", c15),
    16: ("C16 hedef müşterinin geçmişi var", c16),
    17: ("C17 hedef kümesi = ilk gün sepeti", c17),
    18: ("C18 parmak izleri config ile aynı", c18),
    19: ("D19 item_static yalnızca articles.csv sütunları", c19),
    20: ("D20 105.542 satır, item_idx tekil", c20),
    21: ("D21 item_dyn bağımsız yeniden hesapla aynı (n_train ham veriden)", c21),
    22: ("D22 first_seen < cut", c22),
    23: ("D23 pertürbasyon testi (item_dyn değişmez)", c23),
    24: ("D24 satılmamış ürün fiyatı = ürün tipinin eğitim ortalaması", c24),
    25: ("D25 sıcak havuz = n_train > 0, tam havuz = 105.542", c25),
    26: ("E26 tie_key, 20. sıradaki eşitlikler", c26),
    27: ("E27 puanlayıcı kaba kuvvet eşitliği (5.000 müşteri)", c27),
    28: ("E28 rastgele model rastgele düzeyinde", c28),
    29: ("E29 geleceği bilen sahte model fark ediliyor", c29),
}


def run_checks(pkg: Package, ref: Reference, ids: list[int] | None = None,
               progress: bool = False) -> dict[int, tuple[str, str]]:
    import time

    out = {}
    for i, (_, fn) in CHECKS.items():
        if ids is not None and i not in ids:
            continue
        t0 = time.time()
        if progress and i == 30:
            print(f"  ... kontrol 30 (enjeksiyon testi, {len(INJECTIONS)} enjeksiyon) başladı", flush=True)
        try:
            out[i] = fn(pkg, ref)
        except Exception as e:  # noqa: BLE001 -- kontrolün kendisi patlarsa başarısız
            out[i] = (FAIL, f"kontrol hata verdi: {type(e).__name__}: {e}")
        if progress:
            print(f"  [{out[i][0]}] kontrol {i:2} ({time.time() - t0:.0f} sn)", flush=True)
    return out


# --------------------------------------------------------------------------------------
# Enjeksiyon testi (kontrol 30)
# --------------------------------------------------------------------------------------
def _clone(pkg: Package) -> Package:
    p = copy.copy(pkg)
    p.windows = {w: dict(v) for w, v in pkg.windows.items()}
    p.samples = dict(pkg.samples)
    p.config = copy.deepcopy(pkg.config)
    return p


def resync_config(pkg: Package) -> None:
    """Enjeksiyon sonrası config hash'lerini bozuk dosyalara göre yeniden yazar: kendi içinde
    tutarlı ama hatalı bir üreticiyi taklit eder (kontrol 18 her enjeksiyonu bedavaya yakalamasın)."""
    for w in WINDOW_ORDER:
        h = target_content_hash(pkg.windows[w]["targets"], _sample(pkg))
        pkg.config.setdefault("content_hashes", {})[f"target_hash_{w}"] = h
        pkg.config.setdefault("target_fingerprints", {})[f"target_hash_{w}"] = h[:12]
        pkg.config.setdefault("window_stats", {}).setdefault(w, {})["warm_pool_size"] = int(
            pkg.windows[w]["item_dyn"]["is_warm"].sum())


def _set_row(df: pl.DataFrame, i: int, col: str, value) -> pl.DataFrame:
    return df.with_columns(df[col].scatter([i], [value]))


def _first_row(df: pl.DataFrame, cond: pl.Expr) -> int:
    idx = df.with_row_index("_i").filter(cond)["_i"]
    if idx.len() == 0:
        raise LookupError("enjeksiyon için uygun satır yok")
    return int(idx[0])


def _inj_tdate_shift(p):
    t = p.windows["test"]["targets"]
    c = t["cust_idx"][0]
    p.windows["test"]["targets"] = t.with_columns(
        pl.when(pl.col("cust_idx") == c).then(pl.col("tdate") + timedelta(days=1)).otherwise(pl.col("tdate")).alias("tdate"))


def _inj_block_at_cut(p):
    b = p.windows["val"]["blocks_train"]
    row = b.head(1).with_columns(pl.lit(_d(RULEBOOK_WINDOWS["val"][0])).alias("date"), pl.lit(0, pl.Int16).alias("day_idx"))
    p.windows["val"]["blocks_train"] = pl.concat([b, row])


def _inj_drop_nested(p):
    b = p.windows["val"]["blocks_train"]
    i = _first_row(b, pl.col("date") < _d(RULEBOOK_WINDOWS["cv2"][0]))
    p.windows["val"]["blocks_train"] = b.with_row_index("_i").filter(pl.col("_i") != i).drop("_i")


def _inj_dup_event(p):
    p.events = pl.concat([p.events, p.events.head(1)])


def _inj_late_event(p):
    p.events = pl.concat([p.events, p.events.head(1).with_columns(pl.lit(date(2020, 9, 23)).alias("date"))])


def _inj_outside_customer(p):
    new_c = int(_sample(p)["cust_idx"].max()) + 1
    row = p.events.head(1).with_columns(pl.lit(new_c, pl.Int32).alias("cust_idx"), pl.lit(date(2019, 1, 1)).alias("date"))
    p.events = pl.concat([p.events, row])
    for w in WINDOW_ORDER:  # tutarlı üretici: blocks da aynı olayı içerir
        b = p.windows[w]["blocks_train"]
        cut = _d(RULEBOOK_WINDOWS[w][0])
        p.windows[w]["blocks_train"] = pl.concat([b, row.with_columns(
            pl.lit((cut - date(2019, 1, 1)).days, pl.Int16).alias("day_idx")).select(b.columns)])


def _inj_nested_sample(p):
    smoke_c = p.samples["smoke"]["customer_id"][0]
    p.samples["tune"] = p.samples["tune"].filter(pl.col("customer_id") != smoke_c)


def _flip(window: str, col: str, cond: pl.Expr | None = None):
    def f(p):
        t = p.windows[window]["targets"]
        i = _first_row(t, cond if cond is not None else pl.lit(True))
        p.windows[window]["targets"] = _set_row(t, i, col, not t[col][i])
    return f


def _inj_new_customer_target(p):
    w = "test"
    cut, end = RULEBOOK_WINDOWS[w]
    hist = p.events.filter(pl.col("date") < _d(cut)).select("cust_idx").unique()
    newc = _window_events(p, cut, end).join(hist, on="cust_idx", how="anti")
    if newc.height:
        r = newc.head(1)
    else:  # sentetik pakette yeni müşteri olmayabilir: örneklemdeki olaysız bir müşteri
        free = _sample(p).select(pl.col("cust_idx").cast(pl.Int32)).join(p.events.select("cust_idx").unique(), on="cust_idx", how="anti")
        r = pl.DataFrame({"cust_idx": [int(free["cust_idx"][0])], "item_idx": [0], "date": [_d(cut)]},
                         schema={"cust_idx": pl.Int32, "item_idx": pl.Int32, "date": pl.Date})
    t = p.windows[w]["targets"]
    row = pl.DataFrame({"cust_idx": r["cust_idx"].cast(pl.Int32), "item_idx": r["item_idx"].cast(pl.Int32),
                        "tdate": r["date"], "is_repeat": [False], "is_cold": [False], "in_last_basket": [False]})
    p.windows[w]["targets"] = pl.concat([t, row.select(t.columns).cast(t.schema)])


def _inj_price_col(p):
    p.item_static = p.item_static.with_columns(pl.lit(0.1).alias("price"))


def _inj_dup_item(p):
    p.item_static = pl.concat([p.item_static, p.item_static.head(1)])


def _inj_ntrain_plus(p):
    d = p.windows["test"]["item_dyn"]
    i = _first_row(d, pl.col("n_train") > 0)
    p.windows["test"]["item_dyn"] = _set_row(d, i, "n_train", int(d["n_train"][i]) + 1)


def _inj_first_seen_cut(p):
    d = p.windows["val"]["item_dyn"]
    i = _first_row(d, pl.col("first_seen").is_not_null())
    p.windows["val"]["item_dyn"] = _set_row(d, i, "first_seen", _d(RULEBOOK_WINDOWS["val"][0]))


def _inj_cold_price(p):
    d = p.windows["test"]["item_dyn"]
    i = _first_row(d, pl.col("n_train") == 0)
    p.windows["test"]["item_dyn"] = _set_row(d, i, "price_mean", float(d["price_mean"][i]) * 2 + 0.01)


def _inj_is_warm(p):
    d = p.windows["cv1"]["item_dyn"]
    i = _first_row(d, pl.col("n_train") == 0)
    p.windows["cv1"]["item_dyn"] = _set_row(d, i, "is_warm", True)


def _inj_fingerprint(p):
    p.config["target_fingerprints"]["target_hash_val"] = "000000000000"


def leaky_producer(events, item_static, cut):
    """Hedef haftasının satışlarını da sayan, hata vermeyen tutarlı bir hatalı üretici (K14 sızıntısı)."""
    end = {c: e for c, e in RULEBOOK_WINDOWS.values()}[cut]
    dyn = default_producer(events, item_static, cut)
    week = (events.filter((pl.col("date") >= _d(cut)) & (pl.col("date") <= _d(end)))
            .group_by("item_idx").len().rename({"len": "wk"}))
    cols = ["n_train", "n_last7", "n_last14", "n_last28"]
    return (dyn.join(week.with_columns(pl.col("item_idx").cast(dyn["item_idx"].dtype)), on="item_idx", how="left")
            .with_columns(pl.col("wk").fill_null(0))
            .with_columns(*[(pl.col(c) + pl.col("wk")).cast(dyn[c].dtype).alias(c) for c in cols])
            .with_columns((pl.col("n_train") > 0).alias("is_warm"))
            .select(dyn.columns))


def _inj_leaky_producer(p):
    p.producer = leaky_producer
    for w in WINDOW_ORDER:  # yayınlanan item_dyn de bu üreticiden
        p.windows[w]["item_dyn"] = leaky_producer(p.events, p.item_static, RULEBOOK_WINDOWS[w][0])
        cold = p.windows[w]["item_dyn"].select("item_idx", (pl.col("n_train") == 0).alias("c"))
        t = p.windows[w]["targets"]
        p.windows[w]["targets"] = t.drop("is_cold").join(cold, on="item_idx", how="left") \
            .rename({"c": "is_cold"}).select(t.columns)


def _inj_nlast7_off_by_one(p):
    """Tutarlı üretici, `day_idx < 7` (son 6 gün) hatasıyla."""
    w = "test"
    b = p.windows[w]["blocks_train"]
    wrong = b.group_by("item_idx").agg((pl.col("day_idx") < 7).sum().alias("w7"))
    d = p.windows[w]["item_dyn"]
    p.windows[w]["item_dyn"] = (d.join(wrong.with_columns(pl.col("item_idx").cast(d["item_idx"].dtype)), on="item_idx", how="left")
                                .with_columns(pl.col("w7").fill_null(0).cast(d["n_last7"].dtype).alias("n_last7"))
                                .select(d.columns))


def _inj_drop_test_week_event(p):
    """Test haftasından bir olay düşer; hedefler bozuk olaylardan tutarlı biçimde yeniden üretilir."""
    w = "test"
    cut, end = RULEBOOK_WINDOWS[w]
    i = _first_row(p.events, pl.col("date") >= _d(cut))
    p.events = p.events.with_row_index("_i").filter(pl.col("_i") != i).drop("_i")
    t, _ = build_targets(p.events, p.windows[w]["blocks_train"], p.windows[w]["item_dyn"], cut, end)
    p.windows[w]["targets"] = t


# (ad, hedef kontroller, mutasyon, config'i yeniden senkronla?)
INJECTIONS: list[tuple[str, set[int], Callable, bool]] = [
    ("hedef günü 1 gün kaydırıldı", {4, 6, 17}, _inj_tdate_shift, True),
    ("blocks_train'e date = cut satırı eklendi", {2}, _inj_block_at_cut, True),
    ("val blocks_train'den cv2'deki bir satır silindi", {3}, _inj_drop_nested, True),
    ("yinelenen olay satırı", {7}, _inj_dup_event, True),
    ("veri sonundan sonra (2020-09-23) olay", {8}, _inj_late_event, True),
    ("örneklem dışı müşteri", {9, 11}, _inj_outside_customer, True),
    ("smoke müşterisi tune'dan çıkarıldı", {10}, _inj_nested_sample, True),
    ("is_repeat True->False çevrildi", {12, 14}, _flip("val", "is_repeat", pl.col("is_repeat")), True),
    ("is_cold çevrildi", {13}, _flip("cv2", "is_cold"), True),
    ("in_last_basket çevrildi", {15}, _flip("cv1", "in_last_basket"), True),
    ("geçmişi olmayan müşteri hedefe eklendi", {16}, _inj_new_customer_target, True),
    ("item_static'e price sütunu eklendi", {19}, _inj_price_col, True),
    ("item_static'te yinelenen item_idx", {20}, _inj_dup_item, True),
    ("item_dyn n_train + 1 (test haftası sızıntısı)", {21}, _inj_ntrain_plus, True),
    ("first_seen = cut", {22}, _inj_first_seen_cut, True),
    ("satılmamış ürün fiyatı bozuldu", {24}, _inj_cold_price, True),
    ("is_warm bozuldu", {25}, _inj_is_warm, True),
    ("config hedef parmak izi değiştirildi", {18}, _inj_fingerprint, False),
    ("üretici hedef haftasını eğitime katıyor", {23}, _inj_leaky_producer, True),
    ("n_last7 `day_idx < 7` ile (son 6 gün)", {21}, _inj_nlast7_off_by_one, True),
    ("test haftasından bir olay düştü, hedefler tutarlı yeniden üretildi", {7}, _inj_drop_test_week_event, True),
]


def injection_test(pkg: Package, ref: Reference) -> tuple[list[dict], bool]:
    rows = []
    check_ids = list(range(1, 26))
    for name, targets, mutate, resync in INJECTIONS:
        p = _clone(pkg)
        mutate(p)
        if resync:
            resync_config(p)
        res = run_checks(p, ref, check_ids)
        failed = sorted(i for i, (s, _) in res.items() if s == FAIL)
        rows.append({"injection": name, "designated": sorted(targets), "failed": failed,
                     "caught": bool(set(failed) & targets)})
        print(f"      enjeksiyon {len(rows)}/{len(INJECTIONS)}: {name} -> "
              f"{'yakalandı' if rows[-1]['caught'] else 'YAKALANMADI'}", flush=True)
    return rows, all(r["caught"] for r in rows)


def c30(pkg, ref):
    rows, ok = injection_test(pkg, ref)
    c30.rows = rows  # rapora yazmak için
    missed = [r["injection"] for r in rows if not r["caught"]]
    if len(rows) < 10:
        return FAIL, f"yalnızca {len(rows)} enjeksiyon (en az 10)"
    return (PASS, f"{len(rows)} enjeksiyonun hepsi hedef kontrolünce yakalandı") if ok else \
        (FAIL, f"yakalanmayan: {missed}")


CHECKS[30] = ("E30 enjeksiyon testi (≥10 hata, hepsi yakalandı)", c30)


# --------------------------------------------------------------------------------------
# Rapor
# --------------------------------------------------------------------------------------
def format_report(tier: str, res: dict[int, tuple[str, str]]) -> str:
    lines = [f"Sızıntı denetimi -- paket: {tier}", ""]
    for i in sorted(res):
        status, detail = res[i]
        lines.append(f"[{status:9}] {i:2}. {CHECKS[i][0]}" + (f" -- {detail}" if detail else ""))
    rows = getattr(c30, "rows", None)
    if rows and 30 in res:
        lines += ["", "Enjeksiyon testi (hedef kontrol -> yakalayan kontroller):"]
        for r in rows:
            mark = "yakalandı" if r["caught"] else "YAKALANMADI"
            lines.append(f"  - {r['injection']}: hedef {r['designated']} -> başarısız {r['failed']} [{mark}]")
    n_pass = sum(s == PASS for s, _ in res.values())
    n_fail = sum(s == FAIL for s, _ in res.values())
    n_pend = sum(s == PENDING for s, _ in res.values())
    verdict = "paket yayınlanabilir" if n_pass == 30 else "paket YAYINLANAMAZ"
    lines += ["", f"SONUÇ: {n_pass} geçti, {n_fail} başarısız, {n_pend} beklemede -> {verdict}"]
    return "\n".join(lines) + "\n"


def run(data_dir: Path, stage1_dir: Path, stage2_dir: Path, tier: str,
        peer_hashes: Path | None = None, injection: bool = True, stage3: dict | None = None) -> int:
    pkg = load_package(data_dir, stage1_dir, stage2_dir, tier)
    if peer_hashes:
        pkg.config["_peer_hashes"] = json.loads(peer_hashes.read_text())
    print(f"  paket yüklendi ({tier}); ham veriden referanslar hesaplanıyor...", flush=True)
    ref = build_reference(data_dir, pkg, pl.read_parquet(stage1_dir / "item_index.parquet"))
    ref.stage3 = dict(stage3 or {})
    ids = list(range(1, 31)) if injection else list(range(1, 30))
    res = run_checks(pkg, ref, ids, progress=True)
    report = format_report(tier, res)
    if not peer_hashes:
        report += "Not: ikinci uygulamanın hash'leri verilmedi (--peer-hashes); 17/21'in o kısmı bu çalıştırmada doğrulanmadı.\n"
    (stage2_dir / f"{tier}{KLASOR_EKI}" / "sizinti_denetimi_cikti.txt").write_text(report)
    print(report)
    return 1 if any(s == FAIL for s, _ in res.values()) else 0


def donem_sec(donem: str) -> None:
    """Denetlenen dönemin pencereleri (yerinde değiştirilir: kontroller modül sözlüğünü okur)."""
    global KLASOR_EKI
    yeni = RULEBOOK_WINDOWS_2019 if donem == "2019" else RULEBOOK_WINDOWS_2020
    RULEBOOK_WINDOWS.clear()
    RULEBOOK_WINDOWS.update(yeni)
    KLASOR_EKI = "-2019" if donem == "2019" else ""


# %% [Hücre 4: çalıştır]
donem_sec("2020")
for _tier in TIERS:
    print(f"\n===== {_tier} =====")
    run(DATA_DIR, STAGE1_DIR, STAGE2_DIR, _tier, None, RUN_INJECTION)
donem_sec("2019")
for _tier in TIERS_2019:
    print(f"\n===== {_tier} (2019) =====")
    run(DATA_DIR, STAGE1_DIR, STAGE2_DIR, _tier, None, RUN_INJECTION)
donem_sec("2020")
