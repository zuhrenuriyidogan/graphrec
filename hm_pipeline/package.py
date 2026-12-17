"""Aşama 5: paket hazırlığı (hm-v1-smoke, hm-v1-tune, hm-v1) -- Bölüm 7.2 düzeni.

Ön koşul (Aşama 5 "bitti sayılır"): o kademenin sızıntı denetimi 30/30 geçmiş olmalı
(`{stage2}/{tier}/sizinti_denetimi_cikti.txt`); değilse DUR. R1-R4 referansları da üretilmiş olmalı.

Paket düzeni:
    {out}/{sample_id}/
      config_hm_v1.json  README.md  SHA256SUMS
      rec_eval_hm.py  score_predictions_hm.py  topk_helper_hm.py
      sizinti_denetimi_hm.py  sizinti_denetimi_cikti.txt  unit_tests/  hm_pipeline/
      item_index.parquet  item_static.parquet  cust_static.parquet  customer_index.parquet
      events.parquet  events_stats.txt  window_stats.json
      cv1/ cv2/ val/ test/   (blocks_train.parquet, targets.parquet, item_dyn.parquet)
      refs/                  (refs_{cv1,cv2,val,test}.csv, refs_new_customer.csv)

`cust_static.parquet` paket başınadır: örnekleme süzülür, `customer_id` yerine `cust_idx`
(Bölüm 11); eşleme `customer_index.parquet`'te. Yayından sonra `shasum -a 256 -c SHA256SUMS`.

Kullanım (repo kökünden):
    python -m hm_pipeline.package --stage1-dir ~/hm_data/stage1 --stage2-dir ~/hm_data/stage2 \\
        --out-dir ~/hm_data/packages --tier v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IDS = {"smoke": "hm-v1-smoke", "tune": "hm-v1-tune", "v1": "hm-v1", "full": "hm-full"}
# v1.8: 2019 birincil test paketi (`--donem 2019`): sample_id'ye "-2019" eklenir (hm-v1-2019, hm-v1-smoke-2019), sonuçlar
# results/{sample_id}/ altında 2020 testinden ayrı klasöre yazılır.
WINDOWS = ["cv1", "cv2", "val", "test"]
STAGE3_FILES = ["rec_eval_hm.py", "score_predictions_hm.py", "topk_helper_hm.py"]
STAGE2_FILES = ["events.parquet", "events_stats.txt", "window_stats.json", "customer_index.parquet",
                "sizinti_denetimi_cikti.txt"]
WINDOW_FILES = ["blocks_train.parquet", "targets.parquet", "item_dyn.parquet"]
AUDIT_WRAPPER = '''"""Sızıntı denetimi (Aşama 4): paket kökünden çalıştırın.
    python sizinti_denetimi_hm.py --data-dir <ham CSV kökü> --stage1-dir . --stage2-dir .. --tier <kademe>
Asıl kod: hm_pipeline/sizinti_denetimi.py."""
from hm_pipeline.sizinti_denetimi import main

if __name__ == "__main__":
    main()
'''


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def puanlayici_kopyasi(metin: str, pencereler: dict) -> str:
    """Kökteki puanlayıcının, yalnızca `WINDOWS = {...}` ataması değiştirilmiş kopyası (2019 paketi)."""
    import ast
    agac = ast.parse(metin)
    hedef = [n for n in agac.body if isinstance(n, ast.Assign) and [getattr(x, "id", None) for x in n.targets] == ["WINDOWS"]]
    if len(hedef) != 1:
        sys.exit("DUR: puanlayıcıda tek bir `WINDOWS = ...` ataması bulunamadı")
    satirlar = metin.splitlines(keepends=True)
    n = hedef[0]
    yeni = "WINDOWS = {" + ", ".join(f'"{w}": ("{c}", "{e}")' for w, (c, e) in pencereler.items()) + "}\n"
    return "".join(satirlar[:n.lineno - 1]) + yeni + "".join(satirlar[n.end_lineno:])


def _modul_yukle(yol: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"_puanlayici_{yol.parent.name}", yol)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def check_ready(pkg_src: Path, refs: bool = True) -> None:
    report = pkg_src / "sizinti_denetimi_cikti.txt"
    if not report.exists():
        sys.exit(f"DUR: {report} yok -- önce sızıntı denetimi (Aşama 4)")
    verdict = [l for l in report.read_text().splitlines() if l.startswith("SONUÇ:")]
    if not verdict or "30 geçti, 0 başarısız, 0 beklemede" not in verdict[-1]:
        sys.exit(f"DUR: denetim 30/30 değil, paket yayınlanmaz: {verdict[-1] if verdict else '?'}")
    if refs and not all((pkg_src / "refs" / f"refs_{w}.csv").exists() for w in WINDOWS):
        sys.exit("DUR: refs/refs_*.csv eksik -- önce `python -m hm_pipeline.refs`")


def build_cust_static(stage1_dir: Path, customer_index: pl.DataFrame) -> pl.DataFrame:
    cs = pl.read_parquet(stage1_dir / "cust_static.parquet")
    out = (customer_index.join(cs, on="customer_id", how="left")
           .select("cust_idx", "age", "age_missing", "club_member_status", "fashion_news_frequency")
           .sort("cust_idx"))
    if out.height != customer_index.height:
        sys.exit("DUR: cust_static örneklemle eşleşmiyor")
    return out


def readme(sample_id: str, tier: str, cfg: dict) -> str:
    st = cfg["stage2"]["window_stats"]
    rows = "\n".join(
        f"| {w} | {st[w]['cut']} – {st[w]['end']} | {st[w]['n_target_customers']:,} | "
        f"{st[w]['n_new_customer']:,} | {st[w]['n_cold_targets']:,} | {st[w]['warm_pool_size']:,} |".replace(",", ".")
        for w in WINDOWS)
    ev = cfg["stage2"]["events_stats"]
    return _dots(f"""# {sample_id}

H&M kişiselleştirilmiş moda önerileri, GraphRec veri paketi. Kurallar: "H&M Projesi: Donmuş Kurallar
ve İş Planı" (K1–K54). Bu paket dışında veri kopyası üretilmez (K48); düzeltme olursa `hm-v1.1` olarak
yayınlanır ve sonuçlar karıştırılmaz (K49).

- Kademe: `{tier}` (K2: `bucket = int(customer_id[:8], 16) % 1000`), müşteri sayısı {cfg['package']['n_customers']:,}
- Ham veri: HF `einrafh/hnm-fashion-recommendations-data`, revision `{cfg.get('data_version')}`
- Olay: {ev['n_events']:,} (ham satır {ev['n_raw_rows']:,}); tarih {ev['date_min']} → {ev['date_max']}
- Sızıntı denetimi: 30/30 (`sizinti_denetimi_cikti.txt`)
- Puanlayıcı sha256 (K18): `{cfg['package']['scorer_sha256']}`
- R2 penceresi (K38, val'de seçildi): W = {cfg['refs']['R2_W']}

| Pencere | Hedef dönemi | Hedef müşteri | Yeni müşteri (ana kapsam dışı) | Soğuk hedef | Sıcak havuz |
|---|---|---|---|---|---|
{rows}

## Dosyalar

| Dosya | İçerik |
|---|---|
| `item_index.parquet` | `item_idx` ↔ `article_id` (K5, 0..105.541) |
| `item_static.parquet` | ürün özellikleri, yalnızca `articles.csv`'den (K12); her kategorik için `*_idx`, 0 = bilinmiyor |
| `cust_static.parquet` | `cust_idx, age, age_missing, club_member_status, fashion_news_frequency` |
| `customer_index.parquet` | `cust_idx` ↔ `customer_id` (bu kademenin kendi numaralaması) |
| `events.parquet` | `cust_idx, item_idx, date, price, channel, ord_key, n_rows` (K3, K4) |
| `{{pencere}}/blocks_train.parquet` | eğitim olayları (`date < cut`), `day_idx = cut − date` |
| `{{pencere}}/targets.parquet` | `cust_idx, item_idx, tdate, is_repeat, is_cold, in_last_basket` (Bölüm 2.3) |
| `{{pencere}}/item_dyn.parquet` | yalnızca o pencerenin eğitim döneminden ürün istatistikleri (K13) |
| `refs/refs_{{pencere}}.csv` | R1–R4 referansları, görev × kapsam (K38) |
| `refs/refs_new_customer.csv` | yeni müşteriler için R1/R2 (K11, ayrı tablo) |
| `rec_eval_hm.py`, `topk_helper_hm.py`, `score_predictions_hm.py` | metrikler, top-20, tek puanlayıcı (K15–K19) |
| `sizinti_denetimi_hm.py`, `hm_pipeline/`, `unit_tests/` | denetim ve testlerin kodu |
| `config_hm_v1.json` | sürümler, hash'ler, parmak izleri, istatistikler, seçilen W |

## Belgenin açık bıraktığı noktalarda verilen kararlar

- `item_dyn` ve sıcak havuz bu kademenin örnekleminden hesaplanır.
- K12: null, kod −1 ya da etiketi Unknown/Undefined olan değerler `*_idx = 0`.
- K13: `n_train` = olay sayısı; son N gün = `day_idx ≤ N`; ürün tipi = `product_type_no`; tip ortalaması
  satış ağırlıklı (tipte satış yoksa genel ortalama); satılmamış ürün fiyatı = tip ortalaması;
  `price_last28` boşsa `price_mean`; `first_seen`/`age_days` satılmamış üründe boş.

## Kullanım

Modeller metrik hesaplamaz (K16). Top-20'yi `topk_helper_hm` ile üretin, `score_predictions_hm.score_file`
ile puanlayın; manifest alanları (K19) `WindowData.expected_manifest` ile aynı olmalı.

İndirdikten sonra: `shasum -a 256 -c SHA256SUMS`
""")


def _dots(text: str) -> str:
    """Binlik ayırıcı: 274,008 -> 274.008 (yalnızca rakam,rakam kalıbı)."""
    import re
    return re.sub(r"(?<=\d),(?=\d{3}\b)", ".", text)


def build(stage1_dir: Path, stage2_dir: Path, out_root: Path, tier: str, donem: str = "2020") -> Path:
    from .config import DONEM_EKI, DONEMLER, R2_W_2019
    ek = DONEM_EKI[donem]
    src = stage2_dir / f"{tier}{ek}"
    check_ready(src, refs=donem == "2020")      # 2019: R1–R4 paket üretiminde hesaplanmaz (test sonucu görülmez)
    sample_id = SAMPLE_IDS[tier] + ek
    dst = out_root / sample_id
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    for f in ["item_index.parquet", "item_static.parquet"]:
        shutil.copy2(stage1_dir / f, dst / f)
    if donem != "2020":                          # 2020'de refs yazar; 2019'da refs yok, eşleme stage1 örnekleminden
        from .refs import ensure_customer_index
        ensure_customer_index(src, stage1_dir, tier)
    for f in STAGE2_FILES:
        shutil.copy2(src / f, dst / f)
    for w in WINDOWS:
        (dst / w).mkdir()
        for f in WINDOW_FILES:
            shutil.copy2(src / w / f, dst / w / f)
    if donem == "2020":
        shutil.copytree(src / "refs", dst / "refs")
    cidx = pl.read_parquet(src / "customer_index.parquet")
    build_cust_static(stage1_dir, cidx).write_parquet(dst / "cust_static.parquet")

    for f in STAGE3_FILES:
        shutil.copy2(REPO_ROOT / f, dst / f)
    if donem != "2020":                          # puanlayıcının kendi kopyası: yalnızca pencere tarihleri farklı
        (dst / "score_predictions_hm.py").write_text(
            puanlayici_kopyasi((REPO_ROOT / "score_predictions_hm.py").read_text(encoding="utf-8"), DONEMLER[donem]),
            encoding="utf-8")
    shutil.copytree(REPO_ROOT / "hm_pipeline", dst / "hm_pipeline",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(REPO_ROOT / "unit_tests", dst / "unit_tests", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (dst / "sizinti_denetimi_hm.py").write_text(AUDIT_WRAPPER)

    s1 = json.loads((stage1_dir / "config_hm_v1.json").read_text())
    s2 = json.loads((src / "config_hm_v1.json").read_text())
    sp = _modul_yukle(dst / "score_predictions_hm.py")   # paketteki puanlayıcı (2019'da kendi kopyası)
    if {w: tuple(v) for w, v in sp.WINDOWS.items()} != DONEMLER[donem]:
        sys.exit("DUR: paketteki puanlayıcının pencereleri dönemle aynı değil")

    cfg = {**s1, **s2,
           "package": {"sample_id": sample_id, "tier": tier, "rules_version": sp.RULES_VERSION,
                       "n_customers": cidx.height, "scorer_sha256": sha256_file(dst / "score_predictions_hm.py"),
                       "protocol_hash": sp.protocol_hash(),
                       "stage3_sha256": {f: sha256_file(dst / f) for f in STAGE3_FILES}}}
    if donem == "2020" and cfg["package"]["scorer_sha256"] != sha256_file(REPO_ROOT / "score_predictions_hm.py"):
        sys.exit("DUR: paketteki puanlayıcı sha256'sı kökteki dosyayla aynı değil")
    if donem != "2020":
        cfg["package"]["donem"] = donem
        cfg["refs"] = {"R2_W": R2_W_2019, "not": "2019 paketinde W yeniden seçilmez (2020 val'in seçimi, v1.8); "
                       "R1-R4 skorları HM_Tablolar'da testle birlikte hesaplanır"}
    (dst / "config_hm_v1.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False, sort_keys=True))
    (dst / "README.md").write_text(readme(sample_id, tier, cfg))

    for c in list(dst.rglob("__pycache__")):       # puanlayıcı yukarıda içe aktarıldı; bayt kodu pakete girmez
        shutil.rmtree(c, ignore_errors=True)
    files = sorted(p for p in dst.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (dst / "SHA256SUMS").write_text("".join(f"{sha256_file(p)}  {p.relative_to(dst)}\n" for p in files))
    print(f"[Aşama 5] {sample_id}: {len(files)} dosya, "
          f"{sum(p.stat().st_size for p in files) / 1e6:.0f} MB -> {dst}", flush=True)
    return dst


def main() -> None:
    p = argparse.ArgumentParser(description="HM Aşama 5: paket hazırlığı")
    p.add_argument("--stage1-dir", type=Path, required=True)
    p.add_argument("--stage2-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tier", choices=list(SAMPLE_IDS), default="smoke")
    p.add_argument("--donem", choices=["2020", "2019"], default="2020",
                   help="2019: birincil test paketi (stage2 klasörü {tier}-2019, paket {sample_id}-2019)")
    a = p.parse_args()
    build(a.stage1_dir, a.stage2_dir, a.out_dir, a.tier, a.donem)


if __name__ == "__main__":
    main()
