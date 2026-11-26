"""Aşama 4 madde 2: iki bağımsız implementasyonun çıktılarını karşılaştırmak için
içerik hash'leri.

Ham dosya sha256'sı (K1, `download.py`) ile burası farklı şeyleri hashler: K1
HF'den indirilen CSV/parquet'in değişmediğini doğrular; burası ise bizim
türettiğimiz tabloların (`item_static`, `cust_static`, örneklem dosyaları)
İÇERİĞİNİN başka bir implementasyonla aynı olup olmadığını doğrular.

Parquet dosyasının ham byte'ları yazıcı kütüphanesi/sürümü, sıkıştırma ayarı
veya satır grubu düzenine göre değişebilir -- aynı içerik farklı byte dizisi
üretebilir. Bu yüzden Aşama 4 madde 2 satır ve sütun sırasını sabitleyip
("cust_idx, item_idx, date") öyle karşılaştırmayı öngörür. `content_hash` bunu
yapar: verilen anahtara göre sort eder, sütun sırasını sabitler, CSV'ye
serileştirip sha256 alır.
"""

from __future__ import annotations

import hashlib

import polars as pl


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
