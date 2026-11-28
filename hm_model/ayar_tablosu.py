"""1. bulgu (ilk tur) Aşama 7: `tuning/{model}_tuning.csv` üretici (K31-K33, Bölüm 11 sütunları).
İkinci turda ayar `hm_model/optuna_ayar.py` ile yapılır (Ekip kararları madde 10); bu betik ilk turun kaydıdır.

Girdi: şablonun yazdığı klasörler
  {sonuclar}/hm-v1-tune/{model}/val/{varyant}/summary_seed42.csv, params_seed42.json   (ayar, K31)
  {sonuclar}/hm-v1/{model}/val/{varyant}/summary_seed{42,43,44}.csv                     (K33 doğrulaması)
Ölçüt: `next_distinct`, T1, NDCG@10 (val).
Eşik (K32): |baz − baz_tekrar|, en az 0,001. Varyant "aşar": NDCG@10(varyant) − NDCG@10(baz) > eşik.
K33: aşan varyant hm-v1'de 3 seed ortalamasıyla baza karşı yine eşiği aşmalı; aşmazsa baz seçilir. Birden çok
varyant doğrulanırsa seçim yargı kararıdır (en ucuzu): `secim=` ile verilir, gerekçe rapora yazılır.

Kullanım:  python -m hm_model.ayar_tablosu --sonuclar results --model lightgcn [--secim d128] [--cikti tuning]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

ESIK_ALT = 0.001
N_KOSU = 6          # K31: baz + 4 varyant + baz tekrarı
TUNE, ANA = "hm-v1-tune", "hm-v1"
SEEDLER = (42, 43, 44)
SUTUNLAR = ["variant", "seed", "best_epoch", "ndcg10_val", "recall10_val", "delta_vs_base", "threshold",
            "exceeded", "validated_3seed", "selected"]


def _ozet(d: Path, seed: int) -> dict | None:
    f = d / f"summary_seed{seed}.csv"
    if not f.exists():
        return None
    r = pl.read_csv(f).filter((pl.col("task") == "next_distinct") & (pl.col("scope") == "T1"))
    if r.height != 1:
        raise ValueError(f"DUR: {f} içinde tek next_distinct/T1 satırı yok")
    p = d / f"params_seed{seed}.json"
    best = json.loads(p.read_text()).get("best_epoch") if p.exists() else None
    return {"ndcg": float(r["ndcg@10"][0]), "recall": float(r["recall@10"][0]), "best_epoch": best}


def _ort3(kok: Path, model: str, varyant: str) -> float | None:
    vals = [_ozet(kok / ANA / model / "val" / varyant, s) for s in SEEDLER]
    return None if any(v is None for v in vals) else sum(v["ndcg"] for v in vals) / len(vals)


def ayar_tablosu(sonuclar: str | Path, model: str, secim: str | None = None) -> tuple[pl.DataFrame, str | None]:
    kok = Path(sonuclar)
    tdir = kok / TUNE / model / "val"
    if not tdir.is_dir():
        raise FileNotFoundError(f"DUR: {tdir} yok (önce hm-v1-tune / val / seed 42 koşuları)")
    runs = {d.name: _ozet(d, 42) for d in sorted(tdir.iterdir()) if d.is_dir()}
    runs = {k: v for k, v in runs.items() if v is not None}
    for zorunlu in ("baz", "baz_tekrar"):
        if zorunlu not in runs:
            raise ValueError(f"DUR (K31/K32): '{zorunlu}' koşusu yok")
    baz = runs["baz"]["ndcg"]
    esik = max(abs(baz - runs["baz_tekrar"]["ndcg"]), ESIK_ALT)

    rows, asanlar = [], []
    for v, r in runs.items():
        delta = r["ndcg"] - baz
        asti = v not in ("baz", "baz_tekrar") and delta > esik
        dogru = None
        if asti:
            asanlar.append(v)
            mv, mb = _ort3(kok, model, v), _ort3(kok, model, "baz")
            dogru = None if mv is None or mb is None else (mv - mb) > esik
        rows.append({"variant": v, "seed": 42, "best_epoch": r["best_epoch"], "ndcg10_val": r["ndcg"],
                     "recall10_val": r["recall"], "delta_vs_base": delta, "threshold": esik,
                     "exceeded": asti, "validated_3seed": dogru})

    bekleyen = [r["variant"] for r in rows if r["exceeded"] and r["validated_3seed"] is None]
    dogrulanan = [r["variant"] for r in rows if r["validated_3seed"] is True]
    if secim is not None:
        if secim != "baz" and secim not in dogrulanan:
            raise ValueError(f"DUR (K33): '{secim}' 3 seed doğrulamasından geçmemiş; seçilebilir: baz, {dogrulanan}")
        secilen = secim
    elif len(runs) < N_KOSU:
        secilen = None
        print(f"[{model}] {len(runs)}/{N_KOSU} ayar koşusu var ({sorted(runs)}); seçim bütün koşular bitince (K31).")
    elif bekleyen:
        secilen = None
        print(f"[{model}] eşiği aşan varyant(lar) {bekleyen}: hm-v1 / val'de seed 42, 43, 44 ile bu varyant(lar) ve "
              f"baz koşulmalı (K33). Seçim henüz yok.")
    elif len(dogrulanan) > 1:
        secilen = None
        print(f"[{model}] birden çok varyant doğrulandı {dogrulanan}: en ucuz olan yargı kararıyla seçilir, "
              f"secim= ile verin (K33).")
    else:
        secilen = dogrulanan[0] if dogrulanan else "baz"
    for r in rows:
        r["selected"] = secilen is not None and r["variant"] == secilen
    df = pl.DataFrame(rows).select(SUTUNLAR).sort("variant")
    return df, secilen


def yaz(sonuclar: str | Path, model: str, cikti: str | Path = "tuning", secim: str | None = None) -> Path:
    df, secilen = ayar_tablosu(sonuclar, model, secim)
    out = Path(cikti)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{model}_tuning.csv"
    df.write_csv(p)
    print(df)
    print(f"[{model}] eşik={df['threshold'][0]:.5f}  seçilen={secilen}  -> {p}")
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sonuclar", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cikti", default="tuning")
    ap.add_argument("--secim", default=None)
    a = ap.parse_args()
    yaz(a.sonuclar, a.model, a.cikti, a.secim)
