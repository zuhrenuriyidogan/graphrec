"""HM Aşama 2 -- Kaggle not defterine hücre hücre yapıştırılabilir tek dosya kopyası.

Kaynak: hm_pipeline/ (config.py Aşama 2 sabitleri, events.py, windows.py, run_stage2.py,
fingerprint.py). Mantık birebir aynıdır; paket importu yoktur. Her `# %%` bir hücredir.

Girdi: HM_Asama1_kaggle.py'nin çıktıları (OUT_DIR altında item_index.parquet,
item_static.parquet, customer_sample_{tier}.parquet, config_hm_v1.json) ve Aşama 1'de
indirilip sha256'sı doğrulanmış data/raw/transactions_train.csv.
"""

# %% [Hücre 1: kurulum, yollar, sabitler]
from __future__ import annotations

import subprocess
import sys

try:
    import polars  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "polars"], check=True)

import hashlib
import json
from datetime import date
from pathlib import Path

import polars as pl

# Aşama 1 Kaggle dosyasındaki DATA_DIR / OUT_DIR ile aynı olmalı.
DATA_DIR = Path("/kaggle/working/data/raw")          # içinde data/raw/transactions_train.csv
STAGE1_DIR = Path("/kaggle/working/data/stage1")     # Aşama 1 çıktıları
STAGE2_DIR = Path("/kaggle/working/data/stage2")     # Aşama 2 çıktıları buraya
# Sırayla çalıştırılacak paketler: önce smoke (R10, hızlı deneme), sonra tune (%10) ve ana paket v1.
TIERS = ["smoke", "tune", "v1"]
# v1 sıcak havuzu (≈92.8 bin) Bölüm 7.2 tahmininden (≈100 bin) -%7,2 sapıyor; açıklaması
# özet.md madde 13'te (örneklemde hiç satılmış ürün zaten 93.384). Bu yüzden True.
ACCEPT_DEVIATION = True

TRANSACTIONS_FILE = "data/raw/transactions_train.csv"

# K4: ord_key = ((article_id * 2654435761) + int(customer_id[:8], 16)) mod 2^32
ORD_KEY_MULT = 2_654_435_761
ORD_KEY_MOD = 2**32

DATA_END_DATE = "2020-09-22"  # Bölüm 1: verinin son günü

# Bölüm 2.2: (cut, end). Eğitim = date < cut; hedef = cut <= date <= end.
# test için eğitim = train + val, yani zaten 2020-09-16 öncesi her şey.
WINDOWS = {
    "cv1": ("2020-08-26", "2020-09-01"),
    "cv2": ("2020-09-02", "2020-09-08"),
    "val": ("2020-09-09", "2020-09-15"),
    "test": ("2020-09-16", "2020-09-22"),
}


def _kaydir(pencereler: dict, gun: int) -> dict:
    from datetime import date, timedelta
    k = lambda s: (date.fromisoformat(s) - timedelta(days=gun)).isoformat()  # noqa: E731
    return {w: (k(c), k(e)) for w, (c, e) in pencereler.items()}


# v1.8: birincil test haftası 2019 (hiç görülmemiş). Dört pencere 364 gün (52 hafta) geri kaydırılır: haftanın günü
# aynı kalır. Ayar ve `ana` yalnızca 2020 paketleriyle; 2019 paketinden yalnızca test penceresi kullanılır.
WINDOWS_2019 = _kaydir(WINDOWS, 364)
DONEMLER = {"2020": WINDOWS, "2019": WINDOWS_2019}
DONEM_EKI = {"2020": "", "2019": "-2019"}          # stage2 klasörü {tier}{ek}, paket {sample_id}{ek}
TIERS_2019 = ["smoke", "v1"]                       # 2019 paketleri (tune gerekmez: ayar yalnızca 2020'de)

# K13 "son N gün": day_idx = (cut - date) gün, eğitimde day_idx >= 1.
# "son 7 gün" = cut-7 .. cut-1 = day_idx 1..7 (<= 7).
LAST_N_DAYS = (7, 14, 28)
PRICE_LAST_DAYS = 28

# K13 belirsizlikleri -- belge pinlemiyor, burada bilinçli seçim (bkz. AGENTS.md):
# "ürün tipi" = K12'deki kod sütunu product_type_no (132 kod; product_type_name 131
# benzersiz değer, bir isim iki koda karşılık geliyor).
ITEM_TYPE_COL = "product_type_no"
# Tip ortalaması: tipin eğitim dönemindeki OLAY fiyatlarının ortalaması (olay ağırlıklı).
# Tipin hiç eğitim satışı yoksa: tüm eğitim olaylarının fiyat ortalaması.
# rel_price = price_mean / tip ortalaması.
# price_last28: son 28 günde satışı yoksa price_mean (yedekli) kullanılır.

# Bölüm 7.2 beklenen büyüklükler (%20 paketi, "tahmin, ölçülmemiştir").
# %5'ten fazla sapma açıklanmadan ilerlenmez.
EXPECTED_V1 = {
    "n_raw_rows": 6_400_000,           # örneklem müşterilerinin ham işlem satırı
    "n_events": 5_800_000,             # K3 birleştirmeden sonra
    "test_target_plus_new": 13_800,    # test haftası alışveriş yapan müşteri (yeni müşteriler DAHİL)
    "test_warm_pool": 100_000,         # test penceresi sıcak havuzu
}
EXPECTED_DEVIATION = 0.05

# Aşama 4 hash'lerinde float sütunlar bu kadar ondalığa yuvarlanır (float32/64 ve
# toplama sırası farkları hash'i bozmasın diye).
HASH_FLOAT_DECIMALS = 4


def write_config_fragment(config_path: Path, fragment: dict) -> None:
    """`config_hm_v1.json`'a mevcut içeriği bozmadan alanları ekler/günceller."""
    existing = {}
    if config_path.exists():
        existing = json.loads(config_path.read_text())
    existing.update(fragment)
    config_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False, sort_keys=True))


# %% [Hücre 2: içerik hash'i (Aşama 4 madde 2)]
def content_hash(
    df: pl.DataFrame,
    sort_by: list[str],
    columns: list[str] | None = None,
    null_value: str = "",
) -> str:
    """Satır sırası `sort_by`'a göre sabitlenmiş, sütun sırası `columns`'a göre
    sabitlenmiş içeriğin sha256'sı. `columns` verilmezse mevcut sütun sırası
    (zaten üretici fonksiyon tarafından sabit tutulmalı) kullanılır.

    `null_value`: CSV serileştirmede null hücrelerin yerine yazılacak metin.
    Varsayılan `""` (polars `write_csv` varsayılanı). Karşı tarafla null
    temsilinde anlaşmak için (örn. `"UNKNOWN"`) değiştirilebilir -- iki taraf
    farklı `null_value` kullanırsa içerik aynı olsa bile hash farklı çıkar.
    """
    ordered = df.sort(sort_by)
    if columns is not None:
        ordered = ordered.select(columns)
    csv_bytes = ordered.write_csv(null_value=null_value).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def short_hash(full_hash: str, length: int = 12) -> str:
    """Aşama 2 madde 4 kuralı: parmak izi 12 karaktere kısaltılır."""
    return full_hash[:length]

# %% [Hücre 3: K3/K4 -- olay tablosu ve events_stats]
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

# %% [Hücre 4: pencereler -- blocks_train, item_dyn (K13), targets (Bölüm 2.3)]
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

# %% [Hücre 5: orkestrasyon, Bölüm 7.2 kontrolü, hash'ler, config]
def _decoded(df: pl.DataFrame, sample: pl.DataFrame) -> pl.DataFrame:
    """Hash için cust_idx -> customer_id (cust_idx atanma sırası K5'te pinli değil);
    float sütunlar HASH_FLOAT_DECIMALS ondalığa yuvarlanır ve Float64 yazılır."""
    out = df
    if "cust_idx" in df.columns:
        out = (
            df.join(sample.select(pl.col("cust_idx").cast(pl.Int32), "customer_id"), on="cust_idx", how="left")
            .drop("cust_idx")
        )
    floats = [c for c, t in out.schema.items() if t in (pl.Float32, pl.Float64)]
    return out.with_columns([pl.col(c).cast(pl.Float64).round(HASH_FLOAT_DECIMALS) for c in floats])


def stage2_hashes(
    events: pl.DataFrame, per_window: dict[str, dict[str, pl.DataFrame]], sample: pl.DataFrame
) -> dict[str, str]:
    h = {
        "events_hash": content_hash(
            _decoded(events, sample),
            sort_by=["customer_id", "item_idx", "date"],
            columns=["customer_id", "item_idx", "date", "price", "channel", "ord_key", "n_rows"],
        )
    }
    for w, t in per_window.items():
        h[f"blocks_hash_{w}"] = content_hash(
            _decoded(t["blocks_train"], sample),
            sort_by=["customer_id", "item_idx", "date"],
            columns=["customer_id", "item_idx", "date", "day_idx", "ord_key", "price"],
        )
        h[f"target_hash_{w}"] = content_hash(
            _decoded(t["targets"], sample),
            sort_by=["customer_id", "item_idx"],
            columns=["customer_id", "item_idx", "tdate", "is_repeat", "is_cold", "in_last_basket"],
        )
        h[f"item_dyn_hash_{w}"] = content_hash(_decoded(t["item_dyn"], sample), sort_by=["item_idx"])
        h[f"pool_hash_{w}"] = content_hash(
            t["item_dyn"].filter(pl.col("is_warm")).select("item_idx"), sort_by=["item_idx"]
        )
    return h


def check_expected(ev_stats: dict, win_stats: dict, accept_deviation: bool) -> dict:
    """Bölüm 7.2: %20 paketi için %5'ten fazla sapma açıklanmadan ilerlenmez.
    `test_target_plus_new`: belgedeki ≈13.800 yeni müşterileri DAHİL sayar
    (targets yeni müşterileri dışarıda bırakır, ≈12.700)."""
    t = win_stats["test"]
    observed = {
        "n_raw_rows": ev_stats["n_raw_rows"],
        "n_events": ev_stats["n_events"],
        "test_target_plus_new": t["n_target_customers"] + t["n_new_customer"],
        "test_warm_pool": t["warm_pool_size"],
    }
    report = {}
    bad = []
    for k, exp in EXPECTED_V1.items():
        dev = (observed[k] - exp) / exp
        report[k] = {"expected": exp, "observed": observed[k], "deviation": round(dev, 4)}
        if abs(dev) > EXPECTED_DEVIATION:
            bad.append(f"{k}: beklenen≈{exp}, gerçek={observed[k]}, sapma={dev:+.1%}")
    for k, v in report.items():
        print(f"[Bölüm 7.2] {k}: beklenen≈{v['expected']}, gerçek={v['observed']}, sapma={v['deviation']:+.1%}")
    if bad and not accept_deviation:
        sys.exit(
            "Bölüm 7.2: %5'ten fazla sapma, nedeni açıklanmadan ilerlenmez:\n  " + "\n  ".join(bad)
            + "\nNeden açıklandıysa --accept-deviation ile yeniden çalıştırın (özet.md'ye yazın)."
        )
    return report


def run(data_dir: Path, stage1_dir: Path, out_root: Path, tier: str, accept_deviation: bool,
        donem: str = "2020") -> None:
    """donem "2019" (v1.8): pencereler 364 gün geri kaydırılır, çıktı {tier}-2019 klasörüne. Olaylar aynıdır."""
    WINDOWS = DONEMLER[donem]
    out_dir = out_root / f"{tier}{DONEM_EKI[donem]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    item_index = pl.read_parquet(stage1_dir / "item_index.parquet")
    item_static = pl.read_parquet(stage1_dir / "item_static.parquet")
    sample = pl.read_parquet(stage1_dir / f"customer_sample_{tier}.parquet")
    transactions = pl.scan_csv(data_dir / TRANSACTIONS_FILE)

    events, n_raw = build_events(transactions, sample, item_index)
    events.write_parquet(out_dir / "events.parquet")
    ev_stats = events_stats(events, n_raw)
    (out_dir / "events_stats.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in ev_stats.items()) + "\n"
    )
    print(f"[K3/K4] events: {ev_stats['n_events']} olay ({n_raw} ham satır, "
          f"kayıp %{ev_stats['merge_loss_rate'] * 100:.2f}), "
          f"tekrar çifti oranı %{ev_stats['repeat_pair_rate'] * 100:.2f}, "
          f"müşteri başına medyan {ev_stats['events_per_customer_median']}")

    per_window: dict[str, dict[str, pl.DataFrame]] = {}
    win_stats: dict[str, dict] = {}
    prev_rows = -1
    for w, (cut, end) in WINDOWS.items():
        blocks = build_blocks_train(events, cut)
        if blocks.height < prev_rows:
            raise AssertionError("blocks_train pencereler arasında iç içe değil (cv1 ⊂ cv2 ⊂ val ⊂ test)")
        prev_rows = blocks.height
        item_dyn = build_item_dyn(blocks, item_static, cut)
        targets, st = build_targets(events, blocks, item_dyn, cut, end)

        wdir = out_dir / w
        wdir.mkdir(exist_ok=True)
        blocks.write_parquet(wdir / "blocks_train.parquet")
        item_dyn.write_parquet(wdir / "item_dyn.parquet")
        targets.write_parquet(wdir / "targets.parquet")
        per_window[w] = {"blocks_train": blocks, "item_dyn": item_dyn, "targets": targets}
        win_stats[w] = st
        flag = "  <-- n_cold_targets < 300 (R5: T2 için pencere havuzlama)" if st["n_cold_targets"] < 300 else ""
        print(f"[{w}] cut={cut} blocks={st['n_blocks_train_rows']} hedef müşteri={st['n_target_customers']} "
              f"yeni müşteri={st['n_new_customer']} hedef satır={st['n_target_rows']} "
              f"is_repeat=%{st['is_repeat_rate'] * 100:.2f} is_cold=%{st['is_cold_rate'] * 100:.2f} "
              f"n_cold_targets={st['n_cold_targets']} sıcak havuz={st['warm_pool_size']}{flag}")

    (out_dir / "window_stats.json").write_text(json.dumps(win_stats, indent=2, ensure_ascii=False))

    # §7.2 beklenen büyüklükler yalnızca 2020 pencereleri için yazılmıştır; 2019'da gerçek boyutlar raporlanır
    expected_report = check_expected(ev_stats, win_stats, accept_deviation) if tier == "v1" and donem == "2020" else None

    hashes = stage2_hashes(events, per_window, sample)
    fingerprints = {k: short_hash(v) for k, v in hashes.items() if k.startswith("target_hash_")}
    for k, v in hashes.items():
        print(f"[Aşama 4 madde 2] {k} = {v} (kısa: {short_hash(v)})")

    stage1_cfg = stage1_dir / "config_hm_v1.json"
    data_version = json.loads(stage1_cfg.read_text()).get("data_version") if stage1_cfg.exists() else None
    write_config_fragment(
        out_dir / "config_hm_v1.json",
        {
            "stage2": {
                "tier": tier,
                "donem": donem,
                "data_version": data_version,
                "windows": {w: {"cut": c, "end": e} for w, (c, e) in WINDOWS.items()},
                "events_stats": ev_stats,
                "window_stats": win_stats,
                "expected_check": expected_report,
                "target_fingerprints": fingerprints,
                "content_hashes": hashes,
            }
        },
    )
    print(f"[Aşama 2] Bitti: {out_dir}")

# %% [Hücre 6: çalıştır]
for _tier in TIERS:
    print(f"\n===== {_tier} =====")
    run(DATA_DIR, STAGE1_DIR, STAGE2_DIR, _tier, ACCEPT_DEVIATION)
for _tier in TIERS_2019:
    print(f"\n===== {_tier} (2019) =====")
    run(DATA_DIR, STAGE1_DIR, STAGE2_DIR, _tier, ACCEPT_DEVIATION, "2019")
