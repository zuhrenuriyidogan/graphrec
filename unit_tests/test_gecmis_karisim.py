"""hm_model/gecmis_karisim.py testleri. Paket gerekmez (küçük yapay veri + paketin topk/metrik kodu gerekir:
PAKET ortam değişkeni ya da sys.path'te rec_eval_hm / topk_helper_hm).

    PAKET=<hm-v1-tune klasörü> python unit_tests/test_gecmis_karisim.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if os.environ.get("PAKET"):
    sys.path.insert(0, os.environ["PAKET"])

import rec_eval_hm as re  # noqa: E402
import topk_helper_hm as tk  # noqa: E402

from hm_model import gecmis_karisim as GK  # noqa: E402

N_U, N_I = 30, 200


class Veri:
    n_items, n_customers = N_I, N_U

    def __init__(self, seed=0):
        r = np.random.default_rng(seed)
        self.train = pl.DataFrame({"cust_idx": r.integers(0, N_U, 600), "item_idx": r.integers(0, 150, 600),
                                   "day_idx": r.integers(1, 100, 600)})
        n = r.integers(0, 30, N_I)
        n[150:] = 0
        self.item_dyn = pl.DataFrame({"item_idx": np.arange(N_I), "n_last7": n // 2, "n_last14": n,
                                      "n_last28": n * 2})


class Model:
    def __init__(self, seed=1):
        r = np.random.default_rng(seed)
        self.U, self.V = r.normal(size=(N_U, 8)), r.normal(size=(N_I, 8))

    def score_batch(self, cu, it):
        return self.U[cu] @ self.V[it].T


class WD:
    def __init__(self, veri):
        self.pools = {"warm": pl.Series("item_idx", np.arange(150))}
        son = veri.train.filter(pl.col("day_idx") == pl.col("day_idx").min().over("cust_idx"))
        self.last_basket = son.select("cust_idx", "item_idx").unique()

    def masked_dict(self, task, custs):
        d = {int(c): set() for c in custs}
        for c, i in self.last_basket.iter_rows():
            if int(c) in d:
                d[int(c)].add(int(i))
        return d


def _resmi(model, wd, cu):
    items = wd.pools["warm"].to_numpy()
    s = model.score_batch(cu, items)
    return tk.topk_from_matrix(cu, np.asarray(s, np.float64), items, "next_distinct",
                               wd.masked_dict("next_distinct", cu.tolist()))


def _liste(p):
    return p.select(pl.col("cust_idx").cast(pl.Int64), pl.col("rank").cast(pl.Int64),
                    pl.col("item_idx").cast(pl.Int64)).sort("cust_idx", "rank")


def test_sifir_agirlik_ham_modelle_ayni():
    v, m = Veri(), Model()
    wd, cu = WD(v), np.arange(N_U)
    assert _liste(_resmi(m, wd, cu)).equals(_liste(_resmi(GK.GecmisKarisim(m, v), wd, cu)))


def test_izgara_sarmalayiciyla_ayni():
    v, m = Veri(), Model()
    wd, cu = WD(v), np.arange(N_U)
    for beta, gamma, bicim, W in [(0, 0, "ikili", None), (1, 4, "ikili", None), (2, 64, "yakinlik14", None),
                                  (4, 8, "sayi", 14), (0.5, 2, "yakinlik56", 7)]:
        aday = GK.adaylar(m, v, wd, tk, cu, [beta], [W], batch=7)[(beta, W)]
        a = _liste(GK.sirala(aday, gamma, bicim, re.tie_key_expr))
        b = _liste(_resmi(GK.GecmisKarisim(m, v, beta=beta, gamma=gamma, bicim=bicim, W=W), wd, cu))
        assert a.equals(b), (beta, gamma, bicim, W)


def test_W_filtresi_gecmisi_elemez():
    v, m = Veri(), Model()
    cu = np.arange(N_U)
    it = np.arange(150)
    s = GK.GecmisKarisim(m, v, W=7).score_batch(cu, it)
    g = GK.gecmis_tablosu(v.train)
    for c, i in g.select("cust_idx", "item_idx").iter_rows():
        assert s[c, i] > -1e11
    satan = GK.satis_maskesi(v.item_dyn, N_I, 7)[:150]
    sahip = np.zeros((N_U, 150), bool)
    sahip[g["cust_idx"].to_numpy(), g["item_idx"].to_numpy()] = True
    assert np.all(s[:, ~satan][~sahip[:, ~satan]] <= -1e11)


def test_gamma_yalniz_gecmisi_artirir():
    v, m = Veri(), Model()
    cu, it = np.arange(N_U), np.arange(150)
    a = GK.GecmisKarisim(m, v, gamma=0, sigma=1.0).score_batch(cu, it)
    b = GK.GecmisKarisim(m, v, gamma=3, sigma=1.0).score_batch(cu, it)
    g = GK.gecmis_tablosu(v.train)
    beklenen = np.zeros_like(a)
    beklenen[g["cust_idx"].to_numpy(), g["item_idx"].to_numpy()] = 3.0
    assert np.allclose(b - a, beklenen)


def test_terim_yalniz_egitim_verisinden():
    v = Veri()
    g = GK.gecmis_tablosu(v.train)
    assert g.height == v.train.select("cust_idx", "item_idx").unique().height
    assert g["yas"].min() >= 1
    assert GK.pop_vektoru(v.item_dyn, N_I).max() == 1.0


def test_modelsiz_kontrol():
    v = Veri()
    wd, cu = WD(v), np.arange(N_U)
    k = GK.GecmisKarisim(GK.Modelsiz(), v, beta=1, gamma=0.5, bicim="sayi")
    assert k.sigma == 1.0
    aday = GK.adaylar(GK.Modelsiz(), v, wd, tk, cu, [1])[(1, None)]
    assert _liste(GK.sirala(aday, 0.5, "sayi", re.tie_key_expr)).equals(_liste(_resmi(k, wd, cu)))


if __name__ == "__main__":
    for ad, f in list(globals().items()):
        if ad.startswith("test_"):
            f()
            print("GEÇTİ", ad)
