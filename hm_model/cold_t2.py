"""T2 cold analizi (K10, K42; ek analiz, puanlayıcı DEĞİŞMEZ): modellerin yalnızca cold hedeflerdeki başarısı.

Kural belgesi T2'yi "cold hedefler; alt sınır = tam havuz" diye tanımlar. Puanlayıcı (`score_predictions_hm.py`) T2'yi
hesaplamaz ve K18 gereği değiştirilmez. Bu betik yeni bir puanlayıcı DEĞİLDİR:
- Model koşturmaz, tahmin üretmez. Koşuların zaten yazdığı `predictions_top20_full_seed*.parquet` dosyalarını okur.
- Hedefleri, maskeleri ve cold bayrağını paketin kendi puanlayıcısının `WindowData`'sından, metrikleri paketin kendi
  `rec_eval_hm.metrics_fast`'inden alır. İkisi de `sablon.puanlayici_yukle` ile sha256'sı denetlenerek yüklenir (K18).
- Tek fark ilgili kümedir: T3'ün ilgili kümesi (`relevant(görev, "full")`) yalnızca `is_cold` hedeflerle sınırlanır.
  Sorgu = en az bir cold hedefi olan müşteri. Tahmin listesi T3'ünkiyle aynıdır (tam havuz, aynı maske).

Çıktı satırı (model × görev; pencere ya da R5 havuzu): sorgu sayısı, cold hedef sayısı (`n_cold_targets`), K42 üçlüsü
(`coverage_served`, `served_only`, `all_queries`; cold desteği "none" olan model cold ürünü puanlayamaz, skoru 0 sayılır)
ve önerilerin cold payı (`cold_pay_top10`, `cold_pay_top20`: bütün T3 sorgularının listelerinde cold ürün oranı).
Değer seed ortalamasıdır (müşteri başına seed'lerin ortalaması, `tablolar.py` ile aynı).

Sınırlar (raporda yazılır):
- Yalnızca ALT sınır hesaplanır. K10'un üst sınırı (sıcak havuz + pencerede satılan cold ürünler) ayrı bir havuzla yeni
  tahmin ister ve o havuz hedef penceresinin bilgisini kullanır; top-20 dosyalarından çıkarılamaz.
- `n_cold_targets` < 300 ise (R5) satır `az_hedef` diye işaretlenir; `--pencere cv1 cv2 val test` verilirse pencereler
  ayrıca havuzlanır (aynı müşteri farklı pencerelerde ayrı sorgudur).
- 2019 paketi DUR: `item_static` 2020 ürün listesini içerir, 2019'un cold sonuçları raporlanmaz (DEGISIKLIKLER_v1.8 §2).

Kullanım (repo kökünden; test penceresi yalnızca test koşuları bittikten sonra okunur, eğitim yapılmaz):
    python3 -m hm_model.cold_t2 --paket ~/hm_data/packages/hm-v1-ana --sonuclar ~/hm_data/results_optuna \\
        --pencere test --modeller als lightgcn_dikkat graphsage_dikkat
Çıktı: {sonuclar}/cold/t2_{sample_id}_{pencereler}.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

R5_ESIK = 300                    # Bölüm 9, R5
METRIKLER = ("ndcg@10", "recall@10", "recall@20")


def _kosu_dosyalari(kok: Path, sample_id: str, model: str, pencere: str, varyant: str) -> dict[int, dict]:
    """seed -> {"preds": yol, "params": yol}. Aynı dosya birden çok girdide olabilir (Kaggle Input'ları)."""
    out: dict[int, dict] = {}
    for f in sorted(kok.glob(f"**/{sample_id}/{model}/{pencere}/{varyant}/predictions_top20_full_seed*.parquet")):
        s = int(f.name.split("seed")[1].split(".")[0])
        out.setdefault(s, {"preds": f, "params": f.with_name(f"params_seed{s}.json")})
    return out


def cold_ilgili(wd, gorev: str) -> pl.DataFrame:
    """T3 ilgili kümesinin cold hedefleri: (cust_idx, item_idx)."""
    rel = wd.relevant(gorev, "full")
    return (rel.join(wd.targets.select("cust_idx", "item_idx", "is_cold"), on=["cust_idx", "item_idx"], how="left")
            .filter(pl.col("is_cold")).select("cust_idx", "item_idx"))


def model_satirlari(re, wd, preds_seed: dict[int, pl.DataFrame], cold_support: str, gorevler) -> list[dict]:
    """Bir modelin bir penceresi: görev başına müşteri tablosu (seed ortalaması) ve öneri cold payı."""
    cold_ur = set(wd.item_dyn.filter(~pl.col("is_warm"))["item_idx"].to_list())
    cold_seri = pl.Series(sorted(cold_ur), dtype=pl.Int32)
    out = []
    for g in gorevler:
        rel = cold_ilgili(wd, g)
        sorgu = rel["cust_idx"].unique().sort()
        tablolar, paylar = [], []
        for s, p in sorted(preds_seed.items()):
            p = p.filter(pl.col("task") == g).with_columns(pl.col("cust_idx").cast(pl.Int32),
                                                           pl.col("item_idx").cast(pl.Int32))
            eksik = sorgu.len() - p.filter(pl.col("cust_idx").is_in(sorgu.implode()))["cust_idx"].n_unique()
            if eksik:
                raise SystemExit(f"DUR: seed {s} tahmin dosyasında {eksik} cold sorgu müşterisi yok (T3 eksik)")
            per = (re.metrics_fast(p.filter(pl.col("cust_idx").is_in(sorgu.implode())), rel)
                   if rel.height else pl.DataFrame({"cust_idx": [], **{m: [] for m in METRIKLER}}))
            tablolar.append(per.select(pl.col("cust_idx").cast(pl.Int64), *[pl.col(m).alias(f"{m}_s{s}") for m in METRIKLER]))
            soncu = p.with_columns(pl.col("item_idx").is_in(cold_seri.implode()).alias("c"))
            paylar.append((float(soncu.filter(pl.col("rank") <= 10)["c"].mean() or 0.0),
                           float(soncu["c"].mean() or 0.0)))
        df = tablolar[0]
        for t in tablolar[1:]:
            n = df.height
            df = df.join(t, on="cust_idx", how="inner")
            if not df.height == n == t.height:
                raise SystemExit("DUR: seed'lerin cold sorgu kümeleri farklı")
        df = df.select("cust_idx", *[pl.mean_horizontal([f"{m}_s{s}" for s in sorted(preds_seed)]).alias(m)
                                     for m in METRIKLER])
        out.append({"gorev": g, "musteri": df, "n_cold_targets": rel.height,
                    "cold_pay_top10": float(np.mean([a for a, _ in paylar])),
                    "cold_pay_top20": float(np.mean([b for _, b in paylar])),
                    "cold_support": cold_support})
    return out


def _satir(model, pencere, varyant, seedler, r) -> dict:
    df, n_q = r["musteri"], r["musteri"].height
    hizmet = r["cold_support"] not in ("none", None)
    row = {"model": model, "pencere": pencere, "varyant": varyant, "seedler": ",".join(map(str, seedler)),
           "gorev": r["gorev"], "kapsam": "T2-alt", "cold_support": r["cold_support"], "n_sorgu": n_q,
           "n_cold_targets": r["n_cold_targets"], "az_hedef": r["n_cold_targets"] < R5_ESIK,
           "coverage_served": 1.0 if hizmet else 0.0,
           "cold_pay_top10": r["cold_pay_top10"], "cold_pay_top20": r["cold_pay_top20"]}
    for m in METRIKLER:
        ort = float(df[m].mean()) if n_q else None
        row[f"{m}_all_queries"] = ort                                 # K42: ana tabloda bu (puanlanamayan = 0)
        row[f"{m}_served_only"] = ort if hizmet else None
    return row


def t2_tablosu(paket: str, sonuclar: str, pencereler: list[str], modeller: list[str],
               varyant: str | None = None, gorevler=None) -> pl.DataFrame:
    from hm_model import sablon as S
    pkg = S.paket_bul(paket)
    re, _tk, sp, cfg = S.puanlayici_yukle(pkg)
    sample_id = cfg["package"]["sample_id"]
    if "2019" in sample_id or "2019" in pkg.name:
        raise SystemExit("DUR (v1.8 §2): 2019 paketinin cold ve tam havuz sonuçları raporlanmaz "
                         "(item_static 2020 ürün listesini içerir)")
    gorevler = tuple(gorevler or sp.TASKS)
    kok = Path(sonuclar)
    satirlar, havuz = [], {}
    for pencere in pencereler:
        wd = sp.WindowData(str(pkg), pencere)
        for model in modeller:
            v = varyant
            if v is None:
                from hm_model.tablolar import secilen_varyant
                v = secilen_varyant(kok, model)
            dos = _kosu_dosyalari(kok, sample_id, model, pencere, v)
            if not dos:
                raise SystemExit(f"DUR: {sample_id}/{model}/{pencere}/{v} için predictions_top20_full yok")
            preds = {s: pl.read_parquet(d["preds"]) for s, d in dos.items()}
            destek = {json.loads(d["params"].read_text()).get("cold_support", "none") if d["params"].exists() else None
                      for d in dos.values()}
            if len(destek) != 1 or None in destek:
                raise SystemExit(f"DUR: {model}/{pencere}: params_seed*.json eksik ya da seed'lerin cold_support'u farklı")
            for r in model_satirlari(re, wd, preds, destek.pop(), gorevler):
                satirlar.append(_satir(model, pencere, v, sorted(dos), r))
                h = havuz.setdefault((model, r["gorev"]), {"parca": [], "n": 0, "p10": [], "p20": [], "v": set(),
                                                           "cs": r["cold_support"], "seed": set()})
                h["parca"].append(r["musteri"].with_columns(pl.lit(pencere).alias("pencere")))
                h["n"] += r["n_cold_targets"]
                h["p10"].append(r["cold_pay_top10"])
                h["p20"].append(r["cold_pay_top20"])
                h["v"].add(v)
                h["seed"].update(dos)
    if len(pencereler) > 1:                                          # R5: pencereler havuzlanır
        for (model, g), h in havuz.items():
            r = {"gorev": g, "musteri": pl.concat(h["parca"]), "n_cold_targets": h["n"], "cold_support": h["cs"],
                 "cold_pay_top10": float(np.mean(h["p10"])), "cold_pay_top20": float(np.mean(h["p20"]))}
            satirlar.append(_satir(model, "+".join(pencereler), ",".join(sorted(h["v"])), sorted(h["seed"]), r))
    return pl.DataFrame(satirlar, infer_schema_length=None)


def main(argv=None):
    ap = argparse.ArgumentParser(description="T2 cold analizi (ek analiz; puanlayıcı değişmez)")
    ap.add_argument("--paket", required=True, help="paket klasörü (hm-v1-ana / hm-v1-tune / hm-v1-smoke)")
    ap.add_argument("--sonuclar", required=True, help="sonuç kökü (Kaggle çıktıları / results_optuna)")
    ap.add_argument("--pencere", nargs="+", default=["val"], help="bir ya da birden çok pencere (birden çoksa R5 havuzu)")
    ap.add_argument("--modeller", nargs="+", required=True)
    ap.add_argument("--varyant", default=None, help="verilmezse tuning/{model}_optuna.csv'deki seçilen varyant")
    a = ap.parse_args(argv)
    t = t2_tablosu(a.paket, a.sonuclar, a.pencere, a.modeller, a.varyant)
    from hm_model import sablon as S
    sid = S.puanlayici_yukle(S.paket_bul(a.paket))[3]["package"]["sample_id"]
    out = Path(a.sonuclar) / "cold" / f"t2_{sid}_{'+'.join(a.pencere)}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write_csv(out)
    pl.Config.set_tbl_rows(200)
    pl.Config.set_tbl_cols(20)
    print(t.select("model", "pencere", "gorev", "cold_support", "n_sorgu", "n_cold_targets", "az_hedef",
                   "ndcg@10_all_queries", "recall@20_all_queries", "cold_pay_top20"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
