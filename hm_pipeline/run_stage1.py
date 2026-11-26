"""Aşama 1 orkestratörü: ham veri, örneklem, ürün ve müşteri tabloları.

Kullanım (Colab'da ilk çalıştırma -- revision henüz pinlenmemiş):
    python -m hm_pipeline.run_stage1 --data-dir data/raw --out-dir data/stage1

Revision'ı pinledikten sonra (çıktıda yazdırılır / config_hm_v1.json'da saklanır),
sonraki tüm çalıştırmalarda:
    python -m hm_pipeline.run_stage1 --data-dir data/raw --out-dir data/stage1 \\
        --revision <ilk_calistirmada_alinan_sha>

`--skip-download` ile yerel olarak zaten indirilmiş dosyalar üzerinde yeniden
çalıştırılabilir (örn. yalnızca tabloları/örneklemi yeniden üretmek için).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

from .config import (
    ARTICLES_FILE,
    CUSTOMERS_FILE,
    RAW_FILES,
    REFERENCE_COUNTS,
    REFERENCE_DATE_RANGE,
    TRANSACTIONS_FILE,
)
from .customer_tables import build_cust_static
from .download import (
    download_dataset_files,
    get_remote_file_hashes,
    resolve_pinned_revision,
    verify_file_hashes,
    write_config_fragment,
)
from .fingerprint import content_hash, short_hash
from .item_tables import (
    build_item_decoded_for_hash,
    build_item_static,
    build_item_index,
    write_item_tables,
)
from .sampling import build_samples, sample_vs_full_report, write_samples


def check_reference_counts(articles: pl.LazyFrame, customers: pl.LazyFrame, transactions: pl.LazyFrame) -> dict:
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


def run(data_dir: Path, out_dir: Path, revision: str | None, skip_download: bool) -> None:
    config_path = out_dir / "config_hm_v1.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not skip_download:
        pinned = resolve_pinned_revision(revision=revision)
        if revision is None:
            print(f"[K1] revision pinlenmedi, main çözüldü -> {pinned}")
            print("[K1] Bu sha'yı kaydedin ve sonraki çalıştırmalarda --revision olarak geçin.")
        else:
            pinned = revision
        remote_hashes = get_remote_file_hashes(revision=pinned, files=RAW_FILES)
        local_paths = download_dataset_files(data_dir, revision=pinned, files=RAW_FILES)
        hash_report = verify_file_hashes(local_paths, remote_hashes)
        print("[K1] Tüm dosyalar sha/boyut doğrulamasından geçti.")
        write_config_fragment(
            config_path, {"data_version": pinned, "file_hashes": hash_report}
        )
    else:
        pinned = revision or "unknown-local"
        local_paths = {f: data_dir / f for f in RAW_FILES}
        for f, p in local_paths.items():
            if not p.exists():
                sys.exit(f"--skip-download verildi ama {p} bulunamadı")

    articles = pl.scan_csv(local_paths[ARTICLES_FILE])
    customers = pl.scan_csv(local_paths[CUSTOMERS_FILE])
    transactions = pl.scan_csv(local_paths[TRANSACTIONS_FILE], try_parse_dates=True)

    observed = check_reference_counts(articles, customers, transactions)
    print(f"[Aşama 1 madde 2] Referans sayılar doğrulandı: {observed}")

    item_index = build_item_index(articles)
    item_static = build_item_static(articles, item_index)
    write_item_tables(item_index, item_static, out_dir)
    print(f"[K5/K12] item_index + item_static yazıldı: {item_static.height} satır")

    cust_static = build_cust_static(customers)
    cust_static.write_parquet(out_dir / "cust_static.parquet")
    print(f"[Aşama 1 madde 4] cust_static yazıldı: {cust_static.height} satır")

    samples = build_samples(customers)
    write_samples(samples, out_dir)
    for tier, df in samples.items():
        print(f"[K2] örneklem '{tier}': {df.height} müşteri")

    age_df = customers.select("customer_id", "age", "club_member_status").collect()
    age_stats, membership_stats = sample_vs_full_report(age_df, samples, tier="v1")
    age_stats.write_csv(out_dir / "sample_vs_full.csv")
    membership_stats.write_csv(out_dir / "sample_vs_full_membership.csv")
    print("[Aşama 1 madde 5] sample_vs_full.csv yazıldı")

    done_criteria = {
        "reference_counts_match": True,
        "item_static_row_count_105542": item_static.height == 105_542,
        "item_idx_unique_range": item_static["item_idx"].n_unique() == item_static.height,
        "item_static_no_transaction_columns": True,  # build_item_static içinde assert edildi
    }
    write_config_fragment(config_path, {"stage1_done_criteria": done_criteria})
    if not all(done_criteria.values()):
        sys.exit(f"Aşama 1 'bitti sayılır' kriterleri karşılanmadı: {done_criteria}")
    print("[Aşama 1] Bitti sayılır kriterleri karşılandı.")

    # Aşama 4 madde 2: başka bir bağımsız implementasyonla karşılaştırmak için
    # içerik hash'leri (ham dosya sha256'sından farklı -- bkz. fingerprint.py).
    #
    # item_static_hash: *_idx ÜZERİNDEN DEĞİL. K12, *_idx'in hangi sırayla
    # (hangi tie-break'le) atanacağını pinlemiyor; iki bağımsız implementasyon
    # aynı etikete farklı sayı verebilir, bu hata sayılmaz. Bu yüzden
    # articles.csv'nin kendi orijinal metin etiketleri (*_name) üzerinden
    # decode edilip hashlenir (build_item_decoded_for_hash). Sütunlar:
    # item_idx, article_id, colour_group_name, department_name, garment_group_name,
    # graphical_appearance_name, index_group_name, index_name,
    # perceived_colour_master_name, perceived_colour_value_name,
    # product_group_name, product_type_name, section_name, detail_desc
    # (alfabetik, build_item_decoded_for_hash'teki sabit sıra). Sort: item_idx.
    item_decoded = build_item_decoded_for_hash(articles, item_index)

    # sample_v1_hash: cust_idx HARİÇ. cust_idx'in atanma sırası da (K5
    # "örneklem içi sıra numarası" der ama hangi sort/tie-break'le atanacağını
    # pinlemez) bizim kendi seçimimiz (customer_id'ye artan sırayla) -- aynı
    # idx-ambiguity sınıfı. Bu yüzden hash yalnızca customer_id + bucket
    # üzerinden alınır (K2'nin asıl doğrulanması gereken içeriği budur).
    # Sort: customer_id.
    sample_v1_for_hash = samples["v1"].select("customer_id", "bucket")

    content_hashes = {
        # item_idx <-> article_id eşlemesi (K5'e göre sıralama pinli, ambiguity yok).
        "item_index_hash": content_hash(item_index, sort_by=["item_idx"], columns=["item_idx", "article_id"]),
        # Sadece %20 örneklemin customer_id KÜMESİ (cust_idx/bucket hariç).
        "sample_v1_members_hash": content_hash(
            samples["v1"].select("customer_id"), sort_by=["customer_id"]
        ),
        # item_static'in TAMAMI (*_idx dahil). K12: 0 = null/-1/Unknown/Undefined,
        # kalan kodlar artan sırayla 1..
        "item_static_hash": content_hash(item_static, sort_by=["item_idx"]),
        # *_idx değil, decode edilmiş orijinal metin etiketleri (yukarıya bak).
        "item_static_decoded_hash": content_hash(item_decoded, sort_by=["item_idx"]),
        # Kendi referansımız için ayrıca: null doldurma yok, bucket dahil.
        "cust_static_hash": content_hash(
            cust_static,
            sort_by=["customer_id"],
            columns=["customer_id", "age", "age_missing", "club_member_status", "fashion_news_frequency"],
        ),
        "sample_v1_hash": content_hash(sample_v1_for_hash, sort_by=["customer_id"]),
    }
    write_config_fragment(config_path, {"content_hashes": content_hashes})
    for key, value in content_hashes.items():
        print(f"[Aşama 4 madde 2] {key} = {value} (kısa: {short_hash(value)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="HM Aşama 1: ham veri, örneklem, statik tablolar")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/stage1"))
    parser.add_argument("--revision", type=str, default=None, help="Pinlenmiş HF commit sha (K1)")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="data-dir'de zaten indirilmiş dosyaları kullan, yeniden indirme/doğrulama yapma",
    )
    args = parser.parse_args()
    run(args.data_dir, args.out_dir, args.revision, args.skip_download)


if __name__ == "__main__":
    main()
