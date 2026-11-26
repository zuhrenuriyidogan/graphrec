"""Ön işleme raporu: verinin öncesi (ham, tam veri) ve sonrası (örneklem, olay tablosu, pencereler) +
örneklemin tam veriyle dengesi + sızıntı denetimi özeti. Bütün sayılar dosyalardan okunur/hesaplanır (K46).

Kullanım (repo kökünden):
  python -m hm_pipeline.onisleme_raporu --data-dir ~/hm_data/raw --stage1-dir ~/hm_data/stage1 \
      --stage2-dir ~/hm_data/stage2 --tier v1 --out ONISLEME_RAPORU.md
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import polars as pl

from hm_pipeline.config import REFERENCE_COUNTS, REFERENCE_DATE_RANGE

TIER_ORAN = {"smoke": "%1", "tune": "%10", "v1": "%20", "full": "%100"}


def _raw(data_dir: Path, name: str) -> Path:
    for p in (data_dir / "data" / "raw" / name, data_dir / name):
        if p.exists():
            return p
    raise FileNotFoundError(name)


def _fmt(x, nd=4):
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x)


def _tablo(df: pl.DataFrame, nd=4) -> str:
    satirlar = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for r in df.iter_rows():
        satirlar.append("| " + " | ".join(_fmt(v, nd) for v in r) + " |")
    return "\n".join(satirlar)


def denge(tx: pl.LazyFrame, arts: pl.DataFrame, sample_ids: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Tam veri ile örneklemi (ham işlem satırları üzerinden) karşılaştırır."""
    tx = tx.with_columns(pl.col("customer_id").is_in(sample_ids["customer_id"].implode()).alias("ornek"))
    out = {}
    # müşteri başına işlem dağılımı
    per = tx.group_by("customer_id", "ornek").agg(pl.len().alias("n"))
    q = []
    for etiket, f in (("tam veri", pl.lit(True)), ("örneklem", pl.col("ornek"))):
        d = per.filter(f).select(
            pl.len().alias("işlemli müşteri"), pl.col("n").sum().alias("işlem"),
            pl.col("n").mean().alias("ort."), pl.col("n").quantile(0.25).alias("%25"),
            pl.col("n").median().alias("medyan"), pl.col("n").quantile(0.75).alias("%75"),
            pl.col("n").quantile(0.95).alias("%95")).collect()
        q.append(d.with_columns(pl.lit(etiket).alias("küme")))
    out["musteri_basina"] = pl.concat(q).select("küme", pl.exclude("küme"))
    # satış payları: ürün grubu (index_group_name), satış kanalı, ay
    tx2 = tx.join(arts.lazy().select("article_id", "index_group_name"), on="article_id", how="left")

    def pay(kolon):
        full = tx2.group_by(kolon).agg(pl.len().alias("n")).with_columns((pl.col("n") / pl.col("n").sum()).alias("tam veri payı"))
        smp = tx2.filter(pl.col("ornek")).group_by(kolon).agg(pl.len().alias("n")) \
            .with_columns((pl.col("n") / pl.col("n").sum()).alias("örneklem payı"))
        return full.join(smp.select(kolon, "örneklem payı"), on=kolon, how="left").select(
            kolon, "tam veri payı", "örneklem payı",
            (pl.col("örneklem payı") - pl.col("tam veri payı")).abs().alias("mutlak fark")).sort(kolon).collect()
    out["urun_grubu"] = pay("index_group_name")
    out["kanal"] = pay("sales_channel_id")
    out["ay"] = pay_ay(tx2)
    return out


def pay_ay(tx2: pl.LazyFrame) -> pl.DataFrame:
    t = tx2.with_columns(pl.col("t_dat").str.slice(0, 7).alias("ay"))
    full = t.group_by("ay").agg(pl.len().alias("n")).with_columns((pl.col("n") / pl.col("n").sum()).alias("tam veri payı"))
    smp = t.filter(pl.col("ornek")).group_by("ay").agg(pl.len().alias("n")) \
        .with_columns((pl.col("n") / pl.col("n").sum()).alias("örneklem payı"))
    return full.join(smp.select("ay", "örneklem payı"), on="ay", how="left").select(
        "ay", "tam veri payı", "örneklem payı",
        (pl.col("örneklem payı") - pl.col("tam veri payı")).abs().alias("mutlak fark")).sort("ay").collect()


def rapor(data_dir: Path, stage1: Path, stage2: Path, tier: str) -> str:
    tx = pl.scan_csv(_raw(data_dir, "transactions_train.csv"), schema_overrides={"article_id": pl.Int64})
    arts = pl.read_csv(_raw(data_dir, "articles.csv"), schema_overrides={"article_id": pl.Int64},
                       infer_schema_length=0).with_columns(pl.col("article_id").cast(pl.Int64))
    ham = tx.select(pl.len().alias("n"), pl.col("customer_id").n_unique().alias("c"),
                    pl.col("article_id").n_unique().alias("a"), pl.col("t_dat").min().alias("d0"),
                    pl.col("t_dat").max().alias("d1")).collect().row(0, named=True)
    n_cust = pl.scan_csv(_raw(data_dir, "customers.csv")).select(pl.len()).collect().item()
    sample = pl.read_parquet(stage1 / f"customer_sample_{tier}.parquet")
    es = {}
    for line in (stage2 / tier / "events_stats.txt").read_text().splitlines():
        k, _, v = line.partition(":")
        es[k.strip()] = v.strip()
    ws = json.loads((stage2 / tier / "window_stats.json").read_text())
    svf = pl.read_csv(stage1 / "sample_vs_full.csv")
    mem = pl.read_csv(stage1 / "sample_vs_full_membership.csv")
    den = denge(tx, arts, sample.select("customer_id"))
    audit = (stage2 / tier / "sizinti_denetimi_cikti.txt").read_text()
    sonuc = next((ln for ln in audit.splitlines() if ln.startswith("SONUÇ")), "SONUÇ satırı yok")
    enj = re.findall(r"^\s+- .*hedef \[[\d, ]+\] -> başarısız .*$", audit, flags=re.M)
    n_enj, n_yak = len(enj), sum(ln.rstrip().endswith("[yakalandı]") for ln in enj)
    notlar = [ln for ln in audit.splitlines() if ln.startswith("Not:")]

    L = [f"# Ön işleme raporu: öncesi ve sonrası ({TIER_ORAN.get(tier, tier)} paketi, `{tier}`)", "",
         "Bu dosya `python -m hm_pipeline.onisleme_raporu` ile üretilir; bütün sayılar veri dosyalarından okunur.", "",
         "## 1. Öncesi: ham veri (tam veri, %100)", "",
         "| Büyüklük | Ham veri | Belgedeki referans |", "|---|---|---|",
         f"| İşlem satırı | {ham['n']:,} | {REFERENCE_COUNTS['n_transactions']:,} |",
         f"| Müşteri (customers.csv) | {n_cust:,} | {REFERENCE_COUNTS['n_customers']:,} |",
         f"| İşlemi olan müşteri | {ham['c']:,} | {REFERENCE_COUNTS['n_customers_with_transactions']:,} |",
         f"| Ürün (articles.csv) | {arts.height:,} | {REFERENCE_COUNTS['n_articles']:,} |",
         f"| Satılmış ürün | {ham['a']:,} | {REFERENCE_COUNTS['n_articles_purchased']:,} |",
         f"| Tarih aralığı | {ham['d0']} → {ham['d1']} | {REFERENCE_DATE_RANGE[0]} → {REFERENCE_DATE_RANGE[1]} |", "",
         "## 2. Ön işleme adımları", "",
         "1. **Ham veri** sabit revizyondan indirilir, sha256 ile doğrulanır, sayılar referansla birebir karşılaştırılır (K1).",
         "2. **Örneklem (K2):** `bucket = int(customer_id[:8], 16) % 1000`; müşteri bazında, kimliğe göre, etkinlikten "
         "bağımsız. %1 ⊂ %10 ⊂ %20 iç içe.",
         "3. **Aynı gün birleştirme (K3):** aynı müşteri + aynı gün + aynı ürün tek olay olur (sahte tekrar alımı önler).",
         "4. **Gün içi sıra (K4):** `ord_key` (dosyadaki satır sırası), `article_id` sırası kullanılmaz.",
         "5. **Ürün tabloları (K12-K14):** `item_static` yalnızca articles.csv'den (fiyat/popülerlik yok); "
         "`item_dyn` her pencerede yalnızca o pencerenin eğitim döneminden.",
         "6. **Pencereler (K7):** cv1, cv2, val, test; her biri bir haftalık hedef, eğitim yalnızca kesimden önce.",
         "7. **Hedefler:** pencere içindeki ilk alışveriş günü; geçmişi olmayan (yeni) müşteri ana kapsamdan çıkar.", "",
         f"## 3. Sonrası: örneklem ve olay tablosu ({TIER_ORAN.get(tier, tier)})", "",
         "| Büyüklük | Değer |", "|---|---|",
         f"| Örneklem müşterisi | {sample.height:,} (tam verinin %{100 * sample.height / n_cust:.2f}'si) |",
         f"| İşlemi olan örneklem müşterisi | {int(es['n_customers_with_events']):,} |",
         f"| Ham işlem satırı (örneklem) | {int(es['n_raw_rows']):,} |",
         f"| Birleştirmeden sonra olay | {int(es['n_events']):,} |",
         f"| Birleştirmeyle azalan satır oranı | %{100 * float(es['merge_loss_rate']):.2f} |",
         f"| Olayı olan ürün | {int(es['n_items_with_events']):,} |",
         f"| Tekil (müşteri, ürün) çifti | {int(es['n_pairs']):,} |",
         f"| Tekrar alınan çift oranı | %{100 * float(es['repeat_pair_rate']):.2f} |",
         f"| Müşteri başına olay (medyan) | {float(es['events_per_customer_median']):.0f} |",
         f"| Tarih aralığı | {es['date_min']} → {es['date_max']} |", "",
         "## 4. Örneklem tam veriyle dengeli mi?", "",
         "Ham işlem satırları üzerinden, tam veri ile örneklemin karşılaştırması.", "",
         "**Müşteri özellikleri:**", "", _tablo(svf), "", _tablo(mem), "",
         "**Müşteri başına işlem sayısı:**", "", _tablo(den["musteri_basina"], 2), "",
         "**Ürün grubuna göre satış payı:**", "", _tablo(den["urun_grubu"]), "",
         "**Satış kanalına göre pay:**", "", _tablo(den["kanal"]), "",
         "**Aylara göre satış payı:**", "", _tablo(den["ay"]), "",
         "## 5. Pencereler", "",
         _tablo(pl.DataFrame([{"pencere": k, "kesim": v["cut"], "bitiş": v["end"],
                               "eğitim olayı": v["n_blocks_train_rows"], "hedef müşteri": v["n_target_customers"],
                               "yeni müşteri (çıkarıldı)": v["n_new_customer"], "hedef satırı": v["n_target_rows"],
                               "tekrar oranı": v["is_repeat_rate"], "cold hedef": v["n_cold_targets"],
                               "sıcak havuz": v["warm_pool_size"]} for k, v in ws.items()])), "",
         "## 6. Sızıntı denetimi (Aşama 4)", "",
         f"- {sonuc}",
         f"- Enjeksiyon testi: {n_enj} kasıtlı hata eklendi, {n_yak} tanesi hedef kontrolünce yakalandı.",
         "- Model tarafında ek olarak: her koşuda kesim kontrolü (K26: `date < cut` assert + 3.000 örneğin bağımsız "
         "doğrulanması) ve her model ailesi için sorgu anı değişmezliği testi (K27).",
         *[f"- {n}" for n in notlar], ""]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--stage1-dir", required=True)
    ap.add_argument("--stage2-dir", required=True)
    ap.add_argument("--tier", default="v1")
    ap.add_argument("--out", default="ONISLEME_RAPORU.md")
    a = ap.parse_args()
    md = rapor(Path(a.data_dir).expanduser(), Path(a.stage1_dir).expanduser(), Path(a.stage2_dir).expanduser(), a.tier)
    Path(a.out).write_text(md)
    print(md)
