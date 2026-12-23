"""Sonuç tablosu: model başına ham, karışım, Karışım-modelsiz, R4; müşteri eşli bootstrap %95 aralığı; §21 ölçütleri.
next_distinct / T1, NDCG@10. Müşteri değeri seed'lerin ortalamasıdır. Yalnız `karisim_kos` çıktısını okur.

    python -m hm_model.karisim_tablo --sonuc <karisim_sonuc> [--sonuc ...] --paket hm-v1-ana [--paket ...] \\
        [--tuning <results/tuning>] --cikti karisim_tablo.csv

R4 her pencere için paketten yeniden hesaplanır (hm_pipeline/refs.py tanımı); pakette refs tablosu varsa birebir
tutmalıdır, tutmazsa DUR. Test penceresi yalnız zaten hesaplanmış karışım sonucu varsa okunur.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

ESIK = 0.001                                    # §21 (K32 tabanı)
ESIK_MODEL = {"graphsage_dikkat": 0.0015}
N_BOOT, BOOT_SEED = 10_000, 0


def bootstrap(fark: np.ndarray) -> tuple[float, float, float]:
    """Müşteri eşli yüzdelik bootstrap."""
    rng = np.random.default_rng(BOOT_SEED)
    n = fark.size
    ort = np.concatenate([fark[rng.integers(0, n, (500, n))].mean(1) for _ in range(N_BOOT // 500)])
    lo, hi = np.percentile(ort, [2.5, 97.5])
    return float(fark.mean()), float(lo), float(hi)


def musteri_ndcg(dosyalar: list[Path]) -> pl.DataFrame:
    t = pl.concat([pl.read_parquet(f).filter((pl.col("task") == "next_distinct") & (pl.col("scope") == "T1"))
                   .select("cust_idx", "ndcg@10") for f in dosyalar])
    return t.group_by("cust_idx").agg(pl.col("ndcg@10").mean().alias("v"), pl.len().alias("k")).sort("cust_idx")


def r4_musteri(pkg: Path, pencere: str) -> pl.DataFrame:
    from hm_model import sablon as S

    re, _tk, sp, cfg = S.puanlayici_yukle(pkg)
    from topk_helper_hm import topk_shared          # paketteki yardımcı (puanlayici_yukle yolu ekledi)

    wd = sp.WindowData(str(pkg), pencere)
    w = (cfg.get("refs") or {}).get("R2_W", 14)
    skor = wd.item_dyn.select("item_idx", pl.col(f"n_last{w}").cast(pl.Float64).alias("s"))
    ps = pl.DataFrame({"item_idx": wd.pools["warm"]}).join(skor, on="item_idx", how="left").fill_null(0.0)
    rel = wd.relevant("next_distinct", "warm")
    cu = rel["cust_idx"].unique().sort().to_list()
    masked = wd.masked_dict("next_distinct", cu)
    h = (wd.hist.filter(pl.col("cust_idx").is_in(cu)).join(skor, on="item_idx", how="left")
         .with_columns(pl.col("s").fill_null(0.0), re.tie_key_expr())
         .sort(["cust_idx", "s", "tie_key"], descending=[False, True, False])
         .group_by("cust_idx", maintain_order=True).agg(pl.col("item_idx")))
    on = {int(c): [int(i) for i in it if int(i) not in masked.get(int(c), set())][:2] for c, it in h.iter_rows()}
    preds = topk_shared(cu, ps["item_idx"].to_numpy(), ps["s"].to_numpy(), "next_distinct", masked=masked, front=on)
    per = re.metrics_fast(preds, rel).select(pl.col("cust_idx").cast(pl.Int32), pl.col("ndcg@10").alias("v"))
    ref = pkg / "refs" / f"refs_{pencere}.csv"
    if ref.is_file():
        x = pl.read_csv(ref).filter((pl.col("ref") == "R4") & (pl.col("task") == "next_distinct")
                                    & (pl.col("scope") == "T1"))["ndcg@10"][0]
        if abs(float(per["v"].mean()) - float(x)) > 1e-9:
            raise SystemExit(f"DUR: yeniden hesaplanan R4 ({per['v'].mean():.6f}) paketteki değerle ({x:.6f}) aynı değil")
    return per.sort("cust_idx")


def esle(a: pl.DataFrame, b: pl.DataFrame) -> np.ndarray:
    j = a.select("cust_idx", "v").join(b.select("cust_idx", pl.col("v").alias("w")), on="cust_idx")
    if j.height != a.height or j.height != b.height:
        raise SystemExit(f"DUR: müşteri kümeleri aynı değil ({a.height}, {b.height}, ortak {j.height})")
    j = j.sort("cust_idx")
    return (j["v"] - j["w"]).to_numpy()


def k32_esigi(model: str, tuning: list[Path]) -> float:
    e = ESIK_MODEL.get(model.removesuffix("_hibrit").removesuffix("_id"), ESIK)
    for d in tuning:
        f = Path(d) / f"{model}_optuna.csv"
        if f.is_file():
            t = pl.read_csv(f)
            if "threshold" in t.columns and t.height:
                e = max(e, float(t["threshold"].max()))
    return e


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sonuc", type=Path, action="append", required=True)
    p.add_argument("--paket", action="append", required=True, help="ad ya da yol; her sample_id için bir paket")
    p.add_argument("--tuning", type=Path, action="append", default=[])
    p.add_argument("--cikti", type=Path, default=Path("karisim_tablo.csv"))
    a = p.parse_args(argv)
    from hm_model import sablon as S

    paketler = {}
    for ad in a.paket:
        pkg = S.paket_bul(ad)
        paketler[json.loads((pkg / "config_hm_v1.json").read_text())["package"]["sample_id"]] = pkg

    kosular: dict[tuple, dict] = {}          # (sample_id, model, pencere) -> {dosya adı: yol}
    for kok in a.sonuc:
        for f in Path(kok).glob("*/*/*/per_user_metrics*.parquet"):
            sid, model, pencere = f.parts[-4], f.parts[-3], f.parts[-2]
            if pencere.endswith(".yarim"):
                continue
            eski = kosular.setdefault((sid, model, pencere), {}).setdefault(f.name, f)
            if eski != f and eski.read_bytes() != f.read_bytes():
                raise SystemExit(f"DUR: aynı sonucun iki farklı dosyası var: {eski} ve {f}")

    r4, rows = {}, []
    for (sid, model, pencere), ds in sorted(kosular.items()):
        if model == "modelsiz":
            continue
        if sid not in paketler:
            raise SystemExit(f"DUR: {sid} için --paket verilmedi")
        kar_f = [f for n, f in sorted(ds.items()) if not n.startswith("per_user_metrics_ham")]
        ham_f = [f for n, f in sorted(ds.items()) if n.startswith("per_user_metrics_ham")]
        if len(kar_f) != len(ham_f) or not kar_f:
            raise SystemExit(f"DUR: {sid}/{model}/{pencere}: ham ve karışım dosya sayıları uymuyor")
        kar, ham = musteri_ndcg(kar_f), musteri_ndcg(ham_f)
        ms_ds = kosular.get((sid, "modelsiz", pencere))
        ms = musteri_ndcg([sorted(ms_ds.items())[0][1]]) if ms_ds else None
        if (sid, pencere) not in r4:
            r4[(sid, pencere)] = r4_musteri(paketler[sid], pencere)
        ref = r4[(sid, pencere)]
        row = {"paket": sid, "model": model, "pencere": pencere, "n_seed": len(kar_f), "n_musteri": kar.height,
               "ham": float(ham["v"].mean()), "karisim": float(kar["v"].mean()),
               "modelsiz": None if ms is None else float(ms["v"].mean()), "R4": float(ref["v"].mean())}
        for isim, diger in (("ham", ham), ("R4", ref), ("modelsiz", ms)):
            o, lo, hi = (None, None, None) if diger is None else bootstrap(esle(kar, diger))
            row |= {f"fark_{isim}": o, f"fark_{isim}_alt": lo, f"fark_{isim}_ust": hi}
        esik = k32_esigi(model, a.tuning)
        gec = row["fark_ham"] > esik
        row |= {"esik": esik,
                "kabul_i_tune_val": ("GEÇTİ" if gec else "KALDI") if (sid, pencere) == ("hm-v1-tune", "val") else "",
                "kabul_ii_hm_v1_val": ("GEÇTİ" if gec else "KALDI") if (sid, pencere, len(kar_f)) == ("hm-v1", "val", 3) else "",
                "R4_olcutu": "GEÇTİ" if row["fark_R4_alt"] > 0 else "KALDI",
                "modelsiz_olcutu": "veri yok" if ms is None else ("GEÇTİ" if row["fark_modelsiz_alt"] > 0 else "KALDI")}
        rows.append(row)
    if not rows:
        raise SystemExit("DUR: --sonuc altında per_user_metrics dosyası yok")
    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(a.cikti)
    with pl.Config(tbl_rows=100, tbl_cols=30, tbl_width_chars=250):
        print(t.select("paket", "model", "pencere", "n_seed", "ham", "karisim", "modelsiz", "R4", "kabul_i_tune_val",
                       "kabul_ii_hm_v1_val", "R4_olcutu", "modelsiz_olcutu"))
    print(f"-> {a.cikti}")


if __name__ == "__main__":
    main()
