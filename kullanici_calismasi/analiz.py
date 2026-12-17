"""Kullanıcı çalışması analizi (v1.8 madde 9; önceden yazılı). Girdi: uzun biçimli yanıt tablosu (CSV):
    katilimci, form, madde, kosul (aciklamasiz | atif | atif_yol), anlasilirlik, seffaflik, guven, kabul (1-5),
    kavrama_dogru (0/1), dikkat_gecti (0/1; katılımcı başına aynı)
Kurallar:
- Dikkat kontrolünü geçemeyen katılımcı analizden çıkarılır (sayısı raporlanır).
- Her ölçüm için katılımcı başına koşul ortalaması (denek içi). Kavrama: koşuldaki doğru oranı.
- Katılımcı sayısı ≥ 18 ise: Friedman (3 koşul), ardından üç koşul çifti için iki yönlü Wilcoxon, Holm (ölçüm başına
  3 çift); etki büyüklüğü eşlenik sıra-çift-serili korelasyon r = (W+ − W−) / (W+ + W−). Sonuç "ön kanıt".
- < 18 ise yalnızca betimsel tablo, "pilot" etiketiyle; test yapılmaz.
Kullanım: python -m kullanici_calismasi.analiz yanitlar.csv cikti_klasoru
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

KOSULLAR = ("aciklamasiz", "atif", "atif_yol")
OLCUMLER = ("anlasilirlik", "seffaflik", "guven", "kabul", "kavrama_dogru")
N_ESIK = 18


def holm(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p, kind="stable")
    adj, acc = np.empty(p.size), 0.0
    for k, j in enumerate(o):
        acc = max(acc, (p.size - k) * p[j])
        adj[j] = min(1.0, acc)
    return adj


def rank_biserial(d: np.ndarray) -> float:
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def katilimci_ortalamalari(df: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    dikkat = df.group_by("katilimci").agg(pl.col("dikkat_gecti").min())
    cikan = int((dikkat["dikkat_gecti"] == 0).sum())
    gecen = dikkat.filter(pl.col("dikkat_gecti") == 1).select("katilimci")
    ort = (df.join(gecen, on="katilimci").group_by("katilimci", "kosul")
           .agg([pl.col(o).cast(pl.Float64).mean() for o in OLCUMLER]).sort("katilimci", "kosul"))
    return ort, cikan


def analiz(df: pl.DataFrame) -> dict:
    ort, cikan = katilimci_ortalamalari(df)
    n = ort["katilimci"].n_unique()
    betimsel = ort.group_by("kosul").agg([pl.col(o).mean().alias(f"{o}_ort") for o in OLCUMLER] +
                                         [pl.col(o).std().alias(f"{o}_ss") for o in OLCUMLER]).sort("kosul")
    sonuc = {"n_katilimci": n, "dikkatten_cikan": cikan, "betimsel": betimsel,
             "etiket": "ön kanıt" if n >= N_ESIK else "pilot (test yapılmadı)", "testler": None}
    if n < N_ESIK:
        return sonuc
    satir = []
    for o in OLCUMLER:
        gen = ort.pivot(on="kosul", index="katilimci", values=o).drop_nulls()
        x = {k: gen[k].to_numpy() for k in KOSULLAR}
        fr = friedmanchisquare(*(x[k] for k in KOSULLAR))
        ciftler = list(combinations(KOSULLAR, 2))
        ps, rr = [], []
        for a, b in ciftler:
            d = x[b] - x[a]
            ps.append(float(wilcoxon(x[b], x[a]).pvalue) if np.any(d != 0) else 1.0)
            rr.append(rank_biserial(d))
        for (a, b), p, ph, r in zip(ciftler, ps, holm(ps), rr):
            satir.append({"olcum": o, "friedman_chi2": float(fr.statistic), "friedman_p": float(fr.pvalue),
                          "cift": f"{b} − {a}", "wilcoxon_p": p, "p_holm": float(ph), "r_rb": r})
    sonuc["testler"] = pl.DataFrame(satir)
    return sonuc


def main(argv=None) -> None:
    a = argv or sys.argv[1:]
    df = pl.read_csv(a[0])
    out = Path(a[1])
    out.mkdir(parents=True, exist_ok=True)
    s = analiz(df)
    s["betimsel"].write_csv(out / "betimsel.csv")
    if s["testler"] is not None:
        s["testler"].write_csv(out / "testler.csv")
    print(f"katılımcı={s['n_katilimci']} (dikkatten çıkan {s['dikkatten_cikan']}); {s['etiket']}")


if __name__ == "__main__":
    main()
