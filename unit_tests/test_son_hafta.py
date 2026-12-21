"""DEGISIKLIKLER_v1.8 §15: zamansal grafta eğitimin görmediği son haftanın ürünleri tahminde cold gibi puanlanır.

Sentetik veri (`test_cold._veri`): günler 7'nin katı, ilk satışı 7. günde olan ürünler son haftanındır."""

import numpy as np
import pytest
import torch

from unit_tests.test_cold import _veri

pytest.importorskip("torch")

MODELLER = [("lightgcn_dikkat", {"d": 16, "katman": 1, "batch": 2048, "device": "cpu"}),
            ("graphsage_dikkat", {"d": 16, "katman": 1, "batch": 2048, "device": "cpu"})]


def _kur(ad, cfg, graf="zamansal"):
    import importlib
    M = importlib.import_module(f"hm_model.{ad}")
    m = M.model_kur(_veri(), {**cfg, "graf": graf}, 42)
    m.fit_epoch(1)
    return M, m


def _kimlik(m, ad):
    """Ürün kimlik gömmesi tablosu (yerinde değiştirilecek)."""
    return m.item_id.weight.data if ad == "graphsage_dikkat" else m.emb.weight.data[m.n_u:]


@pytest.mark.parametrize("ad,cfg", MODELLER)
def test_son_hafta_egitimde_yok_ve_cold_sayilir(ad, cfg):
    M, m = _kur(ad, cfg)
    son = M.son_hafta_urunleri(m.hg)
    assert son.size > 0                                                  # sentetik veride var
    assert not np.isin(son, m.hg.i).any()                                # hiçbir haftada pozitif değil
    assert (m.hg.urun_ilk[np.isin(m.hg.urun_sira, son)] <= M.SON_HAFTA_GUN).all()
    assert m.id_egitilmedi[son].all() and m._kenarsiz[son].all()
    assert not m._kenarsiz[m.is_cold].any()                              # hiç satılmamışlar ayrı (kenarları zaten yok)
    assert np.array_equal(m.id_egitilmedi, m.is_cold | m._kenarsiz)


@pytest.mark.parametrize("ad,cfg", MODELLER)
def test_son_hafta_kimligi_skoru_etkilemez(ad, cfg):
    """Eğitilmemiş kimlik gömmesi hiçbir skora girmez (S1 / S2 ve tahmin grafında kenar yok)."""
    _, m = _kur(ad, cfg)
    son = np.flatnonzero(m._kenarsiz)
    it, cu = np.arange(m.n_i), np.arange(30)
    once = m.score_batch(cu, it)
    _kimlik(m, ad)[torch.as_tensor(son)] += 5.0
    m._final = None
    assert np.allclose(once, m.score_batch(cu, it), atol=1e-5)
    assert np.isfinite(once).all()


@pytest.mark.parametrize("ad,cfg", MODELLER)
def test_standartta_degisiklik_yok(ad, cfg):
    _, m = _kur(ad, cfg, graf="standart")
    assert not m._kenarsiz.any() and np.array_equal(m.id_egitilmedi, m.is_cold)


@pytest.mark.parametrize("ad,cfg", MODELLER)
def test_aciklama_kenar_silmesi_tahmin_grafini_gorur(ad, cfg):
    """`aciklama.py` kenar silmesi tahmin grafıyla aynı grafı ve aynı (doldurulmuş) tabloyu kullanır: silinmeyen
    bir kenar için temsil tam temsille aynıdır."""
    from hm_model.aciklama import Aciklayici
    _, m = _kur(ad, cfg)
    A = Aciklayici(m)
    tam = A.temsil()
    yok = A.temsil((-1, -1))                                             # var olmayan kenar: graf aynı kalmalı
    assert torch.allclose(tam[0], yok[0], atol=1e-5) and torch.allclose(tam[1], yok[1], atol=1e-5)
