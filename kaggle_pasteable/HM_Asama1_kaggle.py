"""HM Aşama 1 -- Kaggle not defterine hücre hücre yapıştırılabilir tek dosya kopyası.

Kaynak: hm_pipeline/ paketi (config.py, download.py, item_tables.py, customer_tables.py,
sampling.py, run_stage1.py). Mantık birebir aynıdır; burada paket importu yoktur,
her şey bu dosyanın içinde tanımlıdır. Her `# %%` bir Kaggle hücresidir.

Kural referansları (K1, K2, K5, K12, Aşama 1 madde 2/4/5) HM_Donmus_Kurallar_ve_Is_Plani
belgesine atıfla aynı numaralarla korunmuştur.
"""

# %% [Hücre 1: kurulum, sabitler]
from __future__ import annotations

import subprocess
import sys

for _pkg in ("polars", "huggingface_hub"):
    try:
        __import__(_pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pkg], check=True)

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from huggingface_hub import HfApi, hf_hub_download

# Kaggle not defteri çalışma dizini. Gerekirse değiştir.
DATA_DIR = Path("/kaggle/working/data/raw")
OUT_DIR = Path("/kaggle/working/data/stage1")
CONFIG_PATH = OUT_DIR / "config_hm_v1.json"

# K1: revision pinlenmeden `main` kullanılmaz. İlk çalıştırmada None bırak,
# Hücre 2 main'i bir kez çözüp sha'yı yazdırır; o sha'yı buraya yapıştırıp
# notebook'u yeniden çalıştır (sonraki tüm çalıştırmalar sabit sha ile olmalı).
REVISION: str | None = "acde210b0090be673abdba5f989c48925c856f78"  # K1: pinli, doğrulandı

# Dosyalar zaten indirilmişse (DATA_DIR'de) yeniden indirme/doğrulama yapma.
SKIP_DOWNLOAD = False

HF_REPO_ID = "einrafh/hnm-fashion-recommendations-data"
HF_REPO_TYPE = "dataset"

# K1: depodaki ham CSV'ler (`data/raw/` altında). NOT: dataset_info(blobs=true) gibi
# "tüm sibling'leri tek seferde listele" sorguları bu depoda (~105k dosya, çoğu
# ürün görseli) sessizce kırpılabiliyor; bu yüzden dosya varlığı/özeti her zaman
# get_paths_info ile TEK TEK sorgulanır (Hücre 2), asla tam liste taramasıyla değil.
RAW_FILES = [
    "data/raw/articles.csv",
    "data/raw/customers.csv",
    "data/raw/transactions_train.csv",
]
ARTICLES_FILE = "data/raw/articles.csv"
CUSTOMERS_FILE = "data/raw/customers.csv"
TRANSACTIONS_FILE = "data/raw/transactions_train.csv"

# K2: bucket = int(customer_id[:8], 16) % 1000
BUCKET_MOD = 1000
SAMPLE_TIERS = {
    "smoke": 10,    # %1,  bucket < 10
    "tune": 100,    # %10, bucket < 100
    "v1": 200,      # %20, bucket < 200  -- ana deney paketi
    "full": 1000,   # %100, bucket < 1000 -- yalnızca Aşama 12
}
SAMPLE_RATIO_TOLERANCE = 0.005  # Aşama 1 madde 5: "0,2 ± 0,005 olmalı"

# Bölüm 1: hm_stats.txt doğrulama referansı
REFERENCE_COUNTS = {
    "n_transactions": 31_788_324,
    "n_customers": 1_371_980,
    "n_customers_with_transactions": 1_362_281,
    "n_articles": 105_542,
    "n_articles_purchased": 104_547,
}
REFERENCE_DATE_RANGE = ("2018-09-20", "2020-09-22")

# K12: item_static, articles.csv'den türeyen kategorik sütunlar.
# (kod_sütunu, idx_sütun_adı) -- 0 = bilinmiyor/null, 1.. = sıralı benzersiz değer
ITEM_CATEGORICAL_COLUMNS = [
    ("product_type_no", "product_type_idx"),
    ("product_group_name", "product_group_idx"),
    ("graphical_appearance_no", "graphical_appearance_idx"),
    ("colour_group_code", "colour_group_idx"),
    ("perceived_colour_value_id", "perceived_colour_value_idx"),
    ("perceived_colour_master_id", "perceived_colour_master_idx"),
    ("department_no", "department_idx"),
    ("index_code", "index_idx"),
    ("index_group_no", "index_group_idx"),
    ("section_no", "section_idx"),
    ("garment_group_no", "garment_group_idx"),
]

# Aşama 4 madde 2 hash karşılaştırması için: K12 *_idx sayısını NASIL ürettiği
# (hangi sıralama/tie-break) belgede pinlenmemiş -- iki bağımsız implementasyon
# aynı etikete farklı sayı verebilir, bu gerçek bir hata olmaz. Bu yüzden hash
# *_idx üzerinden değil, articles.csv'nin kendi orijinal metin etiketi
# (*_name) üzerinden alınır.
ITEM_DECODE_NAME_COLUMNS = [
    ("product_type_no", "product_type_name"),
    ("product_group_name", "product_group_name"),
    ("graphical_appearance_no", "graphical_appearance_name"),
    ("colour_group_code", "colour_group_name"),
    ("perceived_colour_value_id", "perceived_colour_value_name"),
    ("perceived_colour_master_id", "perceived_colour_master_name"),
    ("department_no", "department_name"),
    ("index_code", "index_name"),
    ("index_group_no", "index_group_name"),
    ("section_no", "section_name"),
    ("garment_group_no", "garment_group_name"),
]

# K12 "0 = bilinmiyor": articles.csv'de kategorik sütunlarda null YOK; bilinmeyen değerler
# kodla yazılmış (-1/"Unknown", garment_group 1001/"Unknown", algılanan renk 6/"Undefined"
# ve 14/"undefined"). Bunlar (ve null) *_idx = 0 alır. Etiket karşılaştırması küçük harfle.
UNKNOWN_CODES = {-1}
UNKNOWN_LABELS = {"unknown", "undefined"}

# K12: item_static'te bulunmaması gereken (işlemden türeyen) sütunlar -- defensive guard
FORBIDDEN_ITEM_STATIC_COLUMNS = {
    "first_seen", "age_days", "n_train", "n_last7", "n_last14", "n_last28",
    "price_mean", "price_last28", "rel_price", "is_warm", "price",
}

# Aşama 1 madde 4: cust_static'te kullanılmayacak sütunlar
EXCLUDED_CUSTOMER_COLUMNS = {"postal_code", "FN", "Active"}

OUT_DIR.mkdir(parents=True, exist_ok=True)


# %% [Hücre 2: K1 -- ham veri indirme ve sha256/boyut doğrulaması]
class RevisionNotPinnedError(RuntimeError):
    pass


class FileIntegrityError(RuntimeError):
    pass


@dataclass
class RemoteFileHash:
    filename: str
    # HF LFS dosyaları için sha256 raporlar; LFS olmayan küçük dosyalar için
    # yalnızca git blob sha1 (blob_id) vardır. Hangisi varsa onu kullanırız.
    sha256: str | None
    git_blob_sha1: str | None
    size: int | None


def resolve_pinned_revision(repo_id: str = HF_REPO_ID, revision: str | None = None) -> str:
    """Bir commit sha döndürür. `revision` verilmezse `main`'i bir kez çözüp sha'yı döndürür.

    Dönen değer bu hücre tarafından config_hm_v1.json'a yazılır; sonraki tüm
    çalıştırmalarda yukarıdaki REVISION değişkenine konulmalıdır -- aksi halde her
    çalıştırmada `main`'in o anki ucu kullanılır ve K1 ihlal edilir.
    """
    api = HfApi()
    info = api.dataset_info(repo_id, revision=revision or "main")
    sha = info.sha
    if not sha:
        raise RevisionNotPinnedError(f"{repo_id} için commit sha alınamadı")
    return sha


def get_remote_file_hashes(
    repo_id: str = HF_REPO_ID, revision: str | None = None, files: list[str] | None = None
) -> dict[str, RemoteFileHash]:
    """Her dosyanın uzak özetini `get_paths_info` ile tek tek sorgular.

    ÖNEMLİ: `dataset_info(..., files_metadata=True)`'in döndürdüğü `siblings` listesi,
    binlerce dosyalı (bu depoda ~105k görsel) repolarda REST API tarafından sessizce
    kırpılabiliyor -- `data/raw/transactions_train.csv` tam da bu yüzden tam liste
    taramasında görünmeyebilir. `get_paths_info`, istenen yolları tek tek sorgulayıp
    bu kırpmayı bypass eder; dosya özeti için her zaman bu fonksiyon kullanılmalı.
    """
    if revision is None:
        raise RevisionNotPinnedError("get_remote_file_hashes revision=None ile çağrılamaz (K1)")
    if not files:
        raise ValueError("get_remote_file_hashes için `files` listesi gereklidir")
    api = HfApi()
    infos = api.get_paths_info(repo_id, files, repo_type=HF_REPO_TYPE, revision=revision)
    found = {i.path: i for i in infos}
    out: dict[str, RemoteFileHash] = {}
    for fname in files:
        info = found.get(fname)
        if info is None:
            raise FileIntegrityError(f"{fname}: HF deposunda bu revision'da bulunamadı")
        sha256 = info.lfs.sha256 if info.lfs else None
        out[fname] = RemoteFileHash(
            filename=fname,
            sha256=sha256,
            git_blob_sha1=info.blob_id,
            size=info.size,
        )
    return out


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def compute_git_blob_sha1(path: Path) -> str:
    """Git'in blob sha1'i: sha1("blob <size>\\0" + içerik)."""
    size = path.stat().st_size
    h = hashlib.sha1()
    h.update(f"blob {size}\0".encode())
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_dataset_files(
    local_dir: Path,
    repo_id: str = HF_REPO_ID,
    revision: str | None = None,
    files: list[str] = RAW_FILES,
) -> dict[str, Path]:
    if revision is None:
        raise RevisionNotPinnedError("download_dataset_files revision=None ile çağrılamaz (K1)")
    local_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname in files:
        p = hf_hub_download(
            repo_id=repo_id,
            repo_type=HF_REPO_TYPE,
            filename=fname,
            revision=revision,
            local_dir=local_dir,
        )
        paths[fname] = Path(p)
    return paths


def verify_file_hashes(
    local_paths: dict[str, Path], remote_hashes: dict[str, RemoteFileHash]
) -> dict[str, dict]:
    """Her dosya için yerel/uzak özet karşılaştırması yapar. Uyuşmazsa FileIntegrityError fırlatır.

    Döndürdüğü rapor config_hm_v1.json'a yazılabilir.
    """
    report: dict[str, dict] = {}
    for fname, local_path in local_paths.items():
        remote = remote_hashes.get(fname)
        if remote is None:
            raise FileIntegrityError(f"{fname} için uzak özet bulunamadı")

        local_size = local_path.stat().st_size
        if remote.size is not None and local_size != remote.size:
            raise FileIntegrityError(
                f"{fname}: boyut uyuşmazlığı (yerel={local_size}, uzak={remote.size})"
            )

        if remote.sha256:
            local_hash = compute_sha256(local_path)
            if local_hash != remote.sha256:
                raise FileIntegrityError(
                    f"{fname}: sha256 uyuşmazlığı (yerel={local_hash}, uzak={remote.sha256})"
                )
            algo, value = "sha256", local_hash
        elif remote.git_blob_sha1:
            local_hash = compute_git_blob_sha1(local_path)
            if local_hash != remote.git_blob_sha1:
                raise FileIntegrityError(
                    f"{fname}: git blob sha1 uyuşmazlığı "
                    f"(yerel={local_hash}, uzak={remote.git_blob_sha1})"
                )
            algo, value = "git_blob_sha1", local_hash
        else:
            raise FileIntegrityError(f"{fname} için karşılaştırılacak özet yok")

        report[fname] = {"algo": algo, "hash": value, "size": local_size}
    return report


def write_config_fragment(config_path: Path, fragment: dict) -> None:
    """config_hm_v1.json'a mevcut içeriği bozmadan alanları ekler/günceller."""
    existing = {}
    if config_path.exists():
        existing = json.loads(config_path.read_text())
    existing.update(fragment)
    config_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False, sort_keys=True))


if not SKIP_DOWNLOAD:
    _pinned = resolve_pinned_revision(revision=REVISION)
    if REVISION is None:
        print(f"[K1] revision pinlenmedi, main çözüldü -> {_pinned}")
        print("[K1] Bu sha'yı yukarıdaki REVISION değişkenine yapıştırıp hücreyi yeniden çalıştır.")
    _remote_hashes = get_remote_file_hashes(revision=_pinned, files=RAW_FILES)
    _local_paths = download_dataset_files(DATA_DIR, revision=_pinned, files=RAW_FILES)
    _hash_report = verify_file_hashes(_local_paths, _remote_hashes)
    print("[K1] Tüm dosyalar sha/boyut doğrulamasından geçti.")
    write_config_fragment(CONFIG_PATH, {"data_version": _pinned, "file_hashes": _hash_report})
else:
    _pinned = REVISION or "unknown-local"
    _local_paths = {f: DATA_DIR / f for f in RAW_FILES}
    for _f, _p in _local_paths.items():
        if not _p.exists():
            sys.exit(f"SKIP_DOWNLOAD=True ama {_p} bulunamadı")

local_paths = _local_paths  # sonraki hücreler bunu kullanır


# %% [Hücre 3: Aşama 1 madde 2 -- referans sayı kontrolü (uyuşmazsa DUR)]
articles = pl.scan_csv(local_paths[ARTICLES_FILE])
customers = pl.scan_csv(local_paths[CUSTOMERS_FILE])
transactions = pl.scan_csv(local_paths[TRANSACTIONS_FILE], try_parse_dates=True)


def check_reference_counts(
    articles: pl.LazyFrame, customers: pl.LazyFrame, transactions: pl.LazyFrame
) -> dict:
    """Aşama 1 madde 2: sayılar Bölüm 1 referansıyla uyuşmazsa dur."""
    n_articles = articles.select(pl.len()).collect().item()
    n_customers = customers.select(pl.len()).collect().item()
    n_transactions = transactions.select(pl.len()).collect().item()
    date_bounds = (
        transactions.select(pl.col("t_dat").min().alias("min"), pl.col("t_dat").max().alias("max"))
        .collect()
        .row(0)
    )

    observed = {
        "n_articles": n_articles,
        "n_customers": n_customers,
        "n_transactions": n_transactions,
    }
    mismatches = []
    for key, expected in REFERENCE_COUNTS.items():
        if key not in observed:
            continue
        if observed[key] != expected:
            mismatches.append(f"{key}: beklenen={expected}, gerçek={observed[key]}")

    date_min_str, date_max_str = str(date_bounds[0]), str(date_bounds[1])
    if (date_min_str, date_max_str) != REFERENCE_DATE_RANGE:
        mismatches.append(
            f"tarih aralığı: beklenen={REFERENCE_DATE_RANGE}, gerçek=({date_min_str}, {date_max_str})"
        )

    if mismatches:
        raise AssertionError(
            "Referans sayılarla uyuşmazlık, duruldu (Aşama 1 madde 2):\n  " + "\n  ".join(mismatches)
        )
    return observed | {"date_min": date_min_str, "date_max": date_max_str}


observed = check_reference_counts(articles, customers, transactions)
print(f"[Aşama 1 madde 2] Referans sayılar doğrulandı: {observed}")


# %% [Hücre 4: K5/K12 -- item_index ve item_static]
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


item_index = build_item_index(articles)
item_static = build_item_static(articles, item_index)
write_item_tables(item_index, item_static, OUT_DIR)
print(f"[K5/K12] item_index + item_static yazıldı: {item_static.height} satır")


# %% [Hücre 5: Aşama 1 madde 4 -- cust_static]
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


cust_static = build_cust_static(customers)
cust_static.write_parquet(OUT_DIR / "cust_static.parquet")
print(f"[Aşama 1 madde 4] cust_static yazıldı: {cust_static.height} satır")


# %% [Hücre 6: K2 -- müşteri örneklemi (%1/%10/%20/%100)]
def with_bucket(customers: pl.LazyFrame) -> pl.LazyFrame:
    return customers.with_columns(
        pl.col("customer_id")
        .str.slice(0, 8)
        .str.to_integer(base=16, strict=True)
        .mod(BUCKET_MOD)
        .alias("bucket")
    )


def build_samples(customers: pl.LazyFrame) -> dict[str, pl.DataFrame]:
    """Her kademe (smoke/tune/v1/full) için cust_idx, customer_id, bucket döndürür.

    cust_idx, örneklem içinde customer_id'ye göre artan sırayla 0..n-1 atanır
    (kademeler arasında bağımsız numaralandırma -- her paket kendi dosyasında ayrı yayınlanır).
    """
    with_b = with_bucket(customers).collect()
    n_full = with_b.height

    samples: dict[str, pl.DataFrame] = {}
    prev_tier_df: pl.DataFrame | None = None
    for tier, threshold in sorted(SAMPLE_TIERS.items(), key=lambda kv: kv[1]):
        tier_df = (
            with_b.filter(pl.col("bucket") < threshold)
            .sort("customer_id")
            .with_row_index("cust_idx")
            .select("cust_idx", "customer_id", "bucket")
        )
        if prev_tier_df is not None:
            inner = set(prev_tier_df["customer_id"]) - set(tier_df["customer_id"])
            if inner:
                raise AssertionError(
                    f"'{tier}' kademesi önceki kademeyi kapsamıyor (K2 iç içelik ihlali)"
                )
        samples[tier] = tier_df
        prev_tier_df = tier_df

    for tier, threshold in SAMPLE_TIERS.items():
        expected_ratio = threshold / BUCKET_MOD
        actual_ratio = samples[tier].height / n_full
        if abs(actual_ratio - expected_ratio) > SAMPLE_RATIO_TOLERANCE:
            raise AssertionError(
                f"'{tier}' örneklem oranı sapması çok büyük: beklenen={expected_ratio:.4f}, "
                f"gerçek={actual_ratio:.4f}, tolerans=±{SAMPLE_RATIO_TOLERANCE}"
            )
    return samples


def write_samples(samples: dict[str, pl.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for tier, df in samples.items():
        df.write_parquet(out_dir / f"customer_sample_{tier}.parquet")


samples = build_samples(customers)
write_samples(samples, OUT_DIR)
for _tier, _df in samples.items():
    print(f"[K2] örneklem '{_tier}': {_df.height} müşteri")


# %% [Hücre 7: Aşama 1 madde 5 -- sample_vs_full karşılaştırma raporu]
def sample_vs_full_report(
    customers_with_age: pl.DataFrame, samples: dict[str, pl.DataFrame], tier: str = "v1"
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Aşama 1 madde 5: örneklemin yaş/üyelik dağılımını tam veriyle karşılaştırır.

    Not: ham customers.csv'de cinsiyet alanı yoktur; bu karşılaştırma kapsam dışıdır.
    """
    sample_ids = set(samples[tier]["customer_id"])
    full = customers_with_age
    sample = full.filter(pl.col("customer_id").is_in(sample_ids))

    def stats(df: pl.DataFrame, label: str) -> dict:
        return {
            "population": label,
            "n": df.height,
            "age_mean": df["age"].mean(),
            "age_median": df["age"].median(),
            "age_missing_rate": df["age"].is_null().mean(),
        }

    rows = [stats(full, "full"), stats(sample, tier)]
    # club_member_status null olabilir; polars join'de null==null varsayılan olarak
    # eşleşmez (nulls_equal=False), bu da null grubu için n_{tier}'i yanlışlıkla
    # null bırakırdı -- sentinel ile doldurup sonra geri çeviriyoruz.
    null_sentinel = "__NULL__"
    full_g = full.with_columns(pl.col("club_member_status").fill_null(null_sentinel))
    sample_g = sample.with_columns(pl.col("club_member_status").fill_null(null_sentinel))
    membership = (
        full_g.group_by("club_member_status")
        .len()
        .rename({"len": "n_full"})
        .join(
            sample_g.group_by("club_member_status").len().rename({"len": f"n_{tier}"}),
            on="club_member_status",
            how="left",
        )
        .with_columns(
            pl.when(pl.col("club_member_status") == null_sentinel)
            .then(None)
            .otherwise(pl.col("club_member_status"))
            .alias("club_member_status")
        )
        .with_columns(pl.col(f"n_{tier}").fill_null(0))
    )
    return pl.DataFrame(rows), membership


age_df = customers.select("customer_id", "age", "club_member_status").collect()
age_stats, membership_stats = sample_vs_full_report(age_df, samples, tier="v1")
age_stats.write_csv(OUT_DIR / "sample_vs_full.csv")
membership_stats.write_csv(OUT_DIR / "sample_vs_full_membership.csv")
print("[Aşama 1 madde 5] sample_vs_full.csv yazıldı")


# %% [Hücre 8: bitti sayılır kriterleri ve config_hm_v1.json]
done_criteria = {
    "reference_counts_match": True,
    "item_static_row_count_105542": item_static.height == 105_542,
    "item_idx_unique_range": item_static["item_idx"].n_unique() == item_static.height,
    "item_static_no_transaction_columns": True,  # build_item_static içinde assert edildi
}
write_config_fragment(CONFIG_PATH, {"stage1_done_criteria": done_criteria})
if not all(done_criteria.values()):
    sys.exit(f"Aşama 1 'bitti sayılır' kriterleri karşılanmadı: {done_criteria}")
print("[Aşama 1] Bitti sayılır kriterleri karşılandı.")


# %% [Hücre 9: Aşama 4 madde 2 -- başka implementasyonla karşılaştırma için içerik hash'leri]
def content_hash(
    df: pl.DataFrame,
    sort_by: list[str],
    columns: list[str] | None = None,
    null_value: str = "",
) -> str:
    """Satır sırası sort_by'a göre, sütun sırası columns'a göre sabitlenmiş
    içeriğin sha256'sı. Ham parquet byte'ları yazıcı/sürüm farkıyla değişebilir;
    bu yüzden CSV'ye serileştirilmiş, sıralanmış içerik hashlenir (Aşama 4 madde 2).
    null_value: null hücrelerin CSV'de yerine yazılacak metin (varsayılan "")."""
    ordered = df.sort(sort_by)
    if columns is not None:
        ordered = ordered.select(columns)
    csv_bytes = ordered.write_csv(null_value=null_value).encode("utf-8")
    import hashlib

    return hashlib.sha256(csv_bytes).hexdigest()


def short_hash(full_hash: str, length: int = 12) -> str:
    """Aşama 2 madde 4 kuralı: parmak izi 12 karaktere kısaltılır."""
    return full_hash[:length]


# item_static_hash: *_idx üzerinden DEĞİL, decode edilmiş metin etiketleri
# üzerinden (yukarıya bak). Sütunlar (alfabetik, build_item_decoded_for_hash'teki
# sabit sıra): item_idx, article_id, colour_group_name, department_name, garment_group_name,
# graphical_appearance_name, index_group_name, index_name,
# perceived_colour_master_name, perceived_colour_value_name,
# product_group_name, product_type_name, section_name, detail_desc. Sort: item_idx.
item_decoded = build_item_decoded_for_hash(articles, item_index)

# sample_v1_hash: cust_idx HARİÇ (o da bizim seçimimiz olan bir sıralama
# kuralına bağlı, K5 bunu pinlemiyor). Yalnızca customer_id + bucket. Sort: customer_id.
sample_v1_for_hash = samples["v1"].select("customer_id", "bucket")

content_hashes = {
    # item_idx <-> article_id eşlemesi (K5'e göre sıralama pinli, ambiguity yok).
    "item_index_hash": content_hash(item_index, sort_by=["item_idx"], columns=["item_idx", "article_id"]),
    # Sadece %20 örneklemin customer_id KÜMESİ (cust_idx/bucket hariç).
    "sample_v1_members_hash": content_hash(samples["v1"].select("customer_id"), sort_by=["customer_id"]),
    # item_static'in TAMAMI (*_idx dahil). K12: 0 = null/-1/Unknown/Undefined,
    # kalan kodlar artan sırayla 1..
    "item_static_hash": content_hash(item_static, sort_by=["item_idx"]),
    # *_idx değil, decode edilmiş orijinal metin etiketleri.
    "item_static_decoded_hash": content_hash(item_decoded, sort_by=["item_idx"]),
    # Kendi referansımız için ayrıca: null doldurma yok, bucket dahil.
    "cust_static_hash": content_hash(
        cust_static,
        sort_by=["customer_id"],
        columns=["customer_id", "age", "age_missing", "club_member_status", "fashion_news_frequency"],
    ),
    "sample_v1_hash": content_hash(sample_v1_for_hash, sort_by=["customer_id"]),
}
write_config_fragment(CONFIG_PATH, {"content_hashes": content_hashes})
for _key, _value in content_hashes.items():
    print(f"[Aşama 4 madde 2] {_key} = {_value} (kısa: {short_hash(_value)})")
