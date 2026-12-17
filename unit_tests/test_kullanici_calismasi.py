"""Kullanıcı çalışması analizi: dikkat dışlama, pilot eşiği, Friedman/Wilcoxon/Holm ve etki büyüklüğü."""

import numpy as np
import polars as pl
from scipy.stats import friedmanchisquare

from kullanici_calismasi import analiz as K


def _veri(n, etki=1.0, seed=0, dikkatsiz=0):
    rng = np.random.default_rng(seed)
    satir = []
    for p in range(n):
        for t in range(12):
            kosul = K.KOSULLAR[(t + p) % 3]
            artis = {"aciklamasiz": 0.0, "atif": 0.5 * etki, "atif_yol": etki}[kosul]
            v = lambda: int(np.clip(np.round(2.5 + artis + rng.normal(0, 0.7)), 1, 5))  # noqa: E731
            satir.append({"katilimci": p, "form": f"F{p % 3 + 1}", "madde": t + 1, "kosul": kosul,
                          "anlasilirlik": v(), "seffaflik": v(), "guven": v(), "kabul": v(),
                          "kavrama_dogru": int(rng.random() < 0.3 + 0.2 * artis),
                          "dikkat_gecti": 0 if p < dikkatsiz else 1})
    return pl.DataFrame(satir)


def test_pilot_esigi_ve_dikkat():
    s = K.analiz(_veri(20, dikkatsiz=3))
    assert s["dikkatten_cikan"] == 3 and s["n_katilimci"] == 17 and s["testler"] is None
    assert s["etiket"].startswith("pilot")


def test_testler_ve_friedman_elle():
    df = _veri(24, etki=1.2)
    s = K.analiz(df)
    t = s["testler"]
    assert t.height == len(K.OLCUMLER) * 3
    ort, _ = K.katilimci_ortalamalari(df)
    g = ort.pivot(on="kosul", index="katilimci", values="guven")
    fr = friedmanchisquare(*(g[k].to_numpy() for k in K.KOSULLAR))
    assert abs(t.filter(pl.col("olcum") == "guven")["friedman_p"][0] - fr.pvalue) < 1e-12
    r = t.filter((pl.col("olcum") == "guven") & (pl.col("cift") == "atif_yol − aciklamasiz")).row(0, named=True)
    assert r["p_holm"] < 0.05 and r["r_rb"] > 0.5


def test_holm_ve_rank_biserial():
    assert np.allclose(K.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert K.rank_biserial(np.array([1.0, 2.0, 3.0])) == 1.0
    assert K.rank_biserial(np.array([0.0, 0.0])) == 0.0
