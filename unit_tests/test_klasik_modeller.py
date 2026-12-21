"""FunkSVD ve ItemKNN (v1.8 klasik referans modelleri): benzerlik kaba kuvvetle, K25 eğitimsiz recall, aynı seed,
K27, arama alanı. Sentetik testler her yerde; paket testleri smoke paketi (~/hm_data/packages/hm-v1-smoke) ister."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

torch = pytest.importorskip("torch")

from hm_model import funksvd as F  # noqa: E402
from hm_model import itemknn as K  # noqa: E402
from hm_model import sablon as S  # noqa: E402

SMOKE = Path.home() / "hm_data" / "packages" / "hm-v1-smoke"
paketli = pytest.mark.skipif(not (SMOKE / "SHA256SUMS").exists(), reason="smoke paketi yok")


# ---------------- ItemKNN benzerliği: kaba kuvvet ----------------
@pytest.mark.parametrize("k,shrink", [(1, 0.0), (2, 3.0), (5, 10.0), (50, 0.0)])
def test_itemknn_benzerlik_kaba_kuvvet(k, shrink):
    rng = np.random.default_rng(0)
    n_u, n_i = 40, 12
    D = (rng.random((n_u, n_i)) < 0.3).astype(np.float64)
    D[:, 11] = 0                                                   # hiç alınmamış ürün: satırı boş
    X = sp.csr_matrix(D * rng.integers(1, 4, D.shape))             # değerler ikiliye çevrilmeli
    hedef = np.flatnonzero(D.sum(0) > 0)
    S_ = K.benzerlik(X, k, shrink, hedef).toarray()
    say = D.sum(0)
    co = D.T @ D
    for i in range(n_i):
        beklenen = np.zeros(n_i)
        if i in hedef:
            sims = [(co[i, j] / (np.sqrt(say[i] * say[j]) + shrink), j) for j in range(n_i)
                    if j != i and co[i, j] > 0]
            sims.sort(key=lambda t: (-t[0], t[1]))                 # eşitlikte küçük item_idx önce
            for v, j in sims[:k]:
                beklenen[j] = v
        assert np.allclose(S_[i], beklenen, atol=1e-6), i
    assert np.all(np.diag(S_) == 0)                                # köşegen atılır


def test_en_yakin_k_esitlikte_kucuk_sutun():
    C = sp.csr_matrix(np.array([[0.5, 0.5, 0.5, 0.2]]))
    assert K.en_yakin_k(C, 2).toarray().tolist() == [[0.5, 0.5, 0.0, 0.0]]


# ---------------- paket üzerinde ----------------
_VERI = {}


def _veri():
    if "v" not in _VERI:
        pkg = S.paket_bul(str(SMOKE))
        _re, _tk, spm, _ = S.puanlayici_yukle(pkg)
        _VERI["v"] = replace(S.veri_yukle(pkg, "val", spm), wd=None)
    return _VERI["v"]


@paketli
def test_itemknn_skor_gecmis_agirlikli_toplam():
    """s(u, i) = Σ_j w_uj sim(i, j): elle hesapla karşılaştır (τ'lu)."""
    v = _veri()
    m = K.model_kur(v, {"k": 20}, 42)
    m.fit_epoch(1)
    cu = np.unique(v.train["cust_idx"].to_numpy())[:30]
    it = m.warm_items[:500]
    s = m.score_batch(cu, it)
    beklenen = (m.H[cu].toarray() @ m.ST[:, it].toarray())
    assert np.allclose(s, beklenen, atol=1e-5)
    cold = np.flatnonzero(m.is_cold)[:3]                                       # S2 (K40): komşu sütunlarından
    sc = m.score_batch(cu[:2], np.concatenate([it[:5], cold]))
    assert np.all(np.isfinite(sc)) and np.allclose(sc[:, :5], s[:2, :5], atol=1e-6)   # sıcakların skoru değişmez


@paketli
def test_funksvd_egitimsiz_recall_rastgele_ve_kayip_duser():
    v = _veri()
    m = F.model_kur(v, {"device": "cpu", "d": 16}, 42)
    l1 = m.fit_epoch(1)
    l2 = m.fit_epoch(2)
    assert l2 < l1
    assert F.FunkSVD.loss_type == "none" and m.initial_loss() is None


@paketli
@pytest.mark.parametrize("mod,cfg", [(F, {"device": "cpu", "d": 16}), (K, {"k": 20})])
def test_ayni_seed_birebir_ayni(mod, cfg):
    v = _veri()
    a, b = mod.model_kur(v, cfg, 42), mod.model_kur(v, cfg, 42)
    a.fit_epoch(1)
    b.fit_epoch(1)
    cu = np.unique(v.train["cust_idx"].to_numpy())[:50]
    it = np.arange(v.n_items)[:3000]
    assert np.array_equal(a.score_batch(cu, it), b.score_batch(cu, it))


@paketli
@pytest.mark.parametrize("mod,cfg", [(F, {"device": "cpu", "d": 16}), (K, {"k": 20})])
def test_k27_sorgu_ani(mod, cfg):
    assert S.sorgu_ani_testi(mod.model_kur, cfg, str(SMOKE)) is True


@paketli
@pytest.mark.parametrize("mod,ad", [(F, "funksvd"), (K, "itemknn")])
def test_sablonla_kosu_k25_ve_cikti(tmp_path, mod, ad):
    """Şablonun tam yolu (FunkSVD'de K25 eğitimsiz recall kontrolü dahil) smoke val'de çalışır."""
    cfg = {"device": "cpu", "d": 16} if mod is F else {"k": 20}
    r = S.kos(mod.model_kur, model_adi=ad, varyant="baz", config=cfg, paket=str(SMOKE), pencere="val",
              seed=42, cikti=str(tmp_path), sure_butcesi=120)
    assert r is not None


@pytest.mark.parametrize("mod", [F, K])
def test_arama_alani_bazi_ve_varyantlari_icerir(mod):
    from hm_model import optuna_ayar as O
    O.baz_params(mod)
    for k, x in mod.BAZ.items():
        if k in mod.ARAMA_ALANI:
            spec = mod.ARAMA_ALANI[k]
            assert (x in spec[1]) if spec[0] == "kat" else (spec[1] <= x <= spec[2]), k
    for v, deg in mod.VARYANTLAR.items():
        for k, x in deg.items():
            spec = mod.ARAMA_ALANI[k]
            assert (x in spec[1]) if spec[0] == "kat" else (spec[1] <= x <= spec[2]), (v, k, x)
    assert {"baz", "baz_tekrar"} <= set(mod.VARYANTLAR)
    assert O.COLD[mod.__name__.split(".")[-1]] == "S2"                         # K40
