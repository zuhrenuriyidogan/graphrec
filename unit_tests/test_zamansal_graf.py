"""Zamansal graf (v1.8, plan B-5): H_k haftasındaki birim yalnızca H_k başlangıcından önceki bilgiyle eğitilir.
Kaba kuvvet: her iddia ham `veri.train` olaylarından ayrıca hesaplanır."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from hm_model import readout as R  # noqa: E402
from hm_model import zaman as Z  # noqa: E402
from unit_tests.test_dikkat import _kur, _veri  # noqa: E402

GRAF = [("lightgcn_dikkat", {}), ("graphsage_dikkat", {})]


def _ham(v):
    t = v.train
    return t["cust_idx"].to_numpy().astype(np.int64), t["item_idx"].to_numpy().astype(np.int64), \
        t["day_idx"].to_numpy().astype(np.int64)


def test_birimler_kenarlar_havuz_kaba_kuvvet():
    v = _veri()
    c, i, d = _ham(v)
    hg = Z.HaftalikGraf(v)
    r = np.random.default_rng(0)
    assert hg.u.size > 0 and set(np.unique(hg.hafta)) <= set(np.unique(Z.hafta_no(d)))
    for k in r.choice(hg.u.size, 200, replace=False):
        u, it, h = hg.u[k], hg.i[k], hg.hafta[k]
        bas = 7 * h                                                     # H_h başlangıcı: day_idx > 7h öncesidir
        hafta_ici = (c == u) & (it == i) & (Z.hafta_no(d) == h)
        assert hafta_ici.any() and hg.yas[k] == d[hafta_ici].min()      # birim o haftada alındı; yaş en yeni alım
        assert hg.ay[k] == (v.cut - __import__("datetime").timedelta(days=int(hg.yas[k]))).month - 1   # o alımın ayı
        assert ((c == u) & (d > bas)).any()                             # müşterinin H_h'den önce geçmişi var
        assert ((i == it) & (d > bas)).any()                            # ürün H_h'den önce satılmış
        # graf: (müşteri, ürün) kenarı ancak H_h'den önce alınmışsa var (hedef ve gelecek grafa girmez)
        ku, ki = hg.kenarlar(h)
        beklenen = {(a, b) for a, b in zip(c[d > bas].tolist(), i[d > bas].tolist())}
        assert set(zip(ku.tolist(), ki.tolist())) == beklenen
        # readout havuzu: H_h'den önceki son 50 tekil ürün, yaşlar H_h başlangıcına göre
        H, K = hg.egitim(np.array([k]), np.array([it]))
        once = (c == u) & (d > bas)
        for urun, kova in zip(H[0], K[0]):
            if kova >= 0:
                assert urun != it and ((i == urun) & once).any()
                assert kova == R.yas_kovasi(np.array([[d[(i == urun) & once].min() - bas]]))[0, 0]
        tekil = set(np.unique(i[once]).tolist())
        havuz = set(H[0][K[0] >= 0].tolist())
        if len(tekil) <= R.HAVUZ_L:                                     # kısa geçmişte havuz = bütün geçmiş − pozitif
            assert havuz == tekil - {int(it)}


def test_negatifler_o_an_satilmis_ve_o_haftanin_alimi_degil():
    v = _veri()
    c, i, d = _ham(v)
    hg = Z.HaftalikGraf(v)
    k = np.random.default_rng(1).choice(hg.u.size, 3000)
    n = hg.negatifler(np.random.default_rng(2), k)
    ilk = np.full(v.n_items, -1)
    np.maximum.at(ilk, i, d)
    assert (ilk[n] > 7 * hg.hafta[k]).all()                             # H_k'den önce satılmış
    alim = set(zip(c.tolist(), i.tolist(), Z.hafta_no(d).tolist()))
    assert not any((a, b, h) in alim for a, b, h in zip(hg.u[k].tolist(), n.tolist(), hg.hafta[k].tolist()))


def test_parcalar_tek_haftali_ve_karisik():
    hg = Z.HaftalikGraf(_veri())
    order = np.random.default_rng(3).choice(hg.u.size, 5000)
    p = hg.parcalar(order, 64, np.random.default_rng(4))
    assert all(np.unique(hg.hafta[x]).size == 1 and x.size <= 64 * Z.HAFTA_PARCA_BATCH for x in p)
    assert np.array_equal(np.sort(np.concatenate(p)), np.sort(order))
    assert not np.array_equal(hg.hafta[np.concatenate(p)], np.sort(hg.hafta[order]))   # sıra karışık


@pytest.mark.parametrize("ad,cfg", GRAF)
def test_sifirinci_hafta_grafi_tahmin_grafina_esit(ad, cfg):
    m = _kur(ad, cfg)
    ku, ki = m.hg.kenarlar(0)
    if ad == "lightgcn_dikkat":
        assert torch.equal(m._adj_kur(ku, ki).to_dense(), m.adj.to_dense())
    else:
        A_ci, A_ic = m._ci_kur(ku, ki)
        assert torch.equal(A_ci.A.to_dense(), m.A_ci.A.to_dense()) and torch.equal(A_ic.A.to_dense(), m.A_ic.A.to_dense())


@pytest.mark.parametrize("ad,cfg", GRAF)
def test_iki_kip_egitilir_k25_ve_ayni_seed(ad, cfg):
    for graf in ("zamansal", "standart"):
        a, b = _kur(ad, {**cfg, "graf": graf}), _kur(ad, {**cfg, "graf": graf})
        ia, ib = a.initial_loss(), b.initial_loss()
        assert abs(ia - np.log(2)) < 0.05 and ia == ib
        la, lb = a.fit_epoch(1), b.fit_epoch(1)
        assert np.isfinite(la) and la == lb
        assert (a.hg is None) == (graf == "standart")
    with pytest.raises(ValueError, match="graf"):
        _kur(ad, {**cfg, "graf": "yok"})
