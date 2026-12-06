"""Zaman sürümlerinin mevsim terimi (Ekip kararları madde 11, kural belgesi K55-K56) -- sentetik veriyle, paket gerekmez.

LightFM-zaman (hibrit / id) ve MLP-zaman için: zaman kapalıyken ana modelle birebir aynılık, mevsim açıkken K25 ilk
kayıp, aynı seed determinizmi, cold ürünün kimliksiz puanlanması (S1), tahmin ayının yalnızca kesim tarihinden
gelmesi ve hedef ayının bütün müşterilere aynı ürün kaymasını vermesi (kişiye özel sızıntı yok), id kipinde mevsimin
yok sayılması, bazın arama alanında olması. Gerçek paketle K27: `test_model_sablonu.py` (smoke paketi gerekir).
"""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from hm_model import lightfm as L  # noqa: E402
from hm_model import lightfm_zaman as LZ  # noqa: E402
from hm_model import mlp as M  # noqa: E402
from hm_model import mlp_zaman as MZ  # noqa: E402


def _veri(cut=date(2020, 9, 9), n_u=600, n_i=500, n_ev=15000, seed=0):
    r = np.random.default_rng(seed)
    gun = r.integers(1, 720, n_ev)
    tr = pl.DataFrame({"cust_idx": r.integers(0, n_u, n_ev).astype(np.int32),
                       "item_idx": (r.zipf(1.3, n_ev) % (n_i - 20)).astype(np.int32),   # son 20 ürün cold
                       "date": [cut - timedelta(days=int(g)) for g in gun],
                       "day_idx": gun.astype(np.int32)})
    st = pl.DataFrame({"item_idx": np.arange(n_i),
                       **{f: r.integers(0, 40 if k else 50, n_i) for k, f in enumerate(L.OZELLIKLER)}})
    return SimpleNamespace(train=tr, item_static=st, cut=cut, n_items=n_i, n_customers=n_u)


def _egit(m, n=2):
    ilk = m.initial_loss()
    kayip = [m.fit_epoch(e) for e in range(1, n + 1)]
    return ilk, kayip, m.score_batch(np.arange(30), np.arange(m.n_i))


MODELLER = [(L, LZ, {"kip": "hibrit"}), (L, LZ, {"kip": "id"}), (M, MZ, {"katmanlar": [16, 8]})]
# Baz zamanlıdır (K56 d, v1.5); bileşen testleri kapalı başlangıçtan tek tek açar (ana modeller fazladan anahtarı yok sayar).
KAPALI = {"tau": None, "mevsim": "yok", "readout": "yok"}
ORTAK = {"device": "cpu", "batch": 2048, "d": 16, **KAPALI}


@pytest.mark.parametrize("A,Z,cfg", MODELLER)
def test_zaman_kapali_ana_modelle_birebir(A, Z, cfg):
    v = _veri()
    a = _egit(A.model_kur(v, {**cfg, **ORTAK}, 42))
    b = _egit(Z.model_kur(v, {**cfg, **ORTAK, "tau": None, "mevsim": "yok"}, 42))
    assert a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2])


@pytest.mark.parametrize("A,Z,cfg", [m for m in MODELLER if m[2].get("kip") != "id"])
def test_mevsim_k25_belirlenimci_cold_s1(A, Z, cfg):
    v = _veri()
    c = {**cfg, **ORTAK, "tau": 14.0, "mevsim": "ay"}
    m = Z.model_kur(v, c, 42)
    assert m.mevsim
    ilk, kayip, s = _egit(m)
    assert abs(ilk - np.log(2)) <= 0.05                                             # K25
    assert np.isfinite(s).all() and kayip[1] < ilk
    assert np.array_equal(s, _egit(Z.model_kur(v, c, 42))[2])                        # aynı seed, aynı sonuç
    cold = np.flatnonzero(m.is_cold)
    once = m.score_batch(np.arange(3), cold)
    m.item_id.weight.data[torch.as_tensor(cold)] += 5.0                              # cold kimliği kullanılmamalı
    m._item_cache = None
    assert np.allclose(once, m.score_batch(np.arange(3), cold))
    n_ana = len(A.model_kur(v, {**cfg, **ORTAK}, 42).get_state())
    assert len(m.get_state()) == n_ana + 1 + len(m.n_k)                              # A ve B_k en iyi epoch'ta saklanır


@pytest.mark.parametrize("A,Z,cfg", [m for m in MODELLER if m[2].get("kip") != "id"])
def test_hedef_ayi_yalnizca_kesimden_ve_herkese_ayni(A, Z, cfg):
    """Tahmin ayı cut + 3 günün ayı; ay değişince yalnızca ürün terimi kayar (bütün müşterilerde aynı fark)."""
    assert Z.hedef_ayi(date(2020, 9, 9)) == 8 and Z.hedef_ayi(date(2020, 9, 28)) == 9   # 28 Eyl + 3 = 1 Eki
    assert Z.hedef_ayi(date(2019, 12, 4)) == 11
    v = _veri()
    m = Z.model_kur(v, {**cfg, **ORTAK, "mevsim": "ay"}, 42)
    m.fit_epoch(1)
    s9 = m.score_batch(np.arange(5), np.arange(m.n_i))
    m.hedef_ay, m._item_cache = 0, None
    fark = s9 - m.score_batch(np.arange(5), np.arange(m.n_i))
    assert not np.allclose(fark, 0) and np.allclose(fark, fark[0][None, :], atol=1e-5)


def test_mevsim_birimleri_musteri_urun_ay():
    """Mevsim açık: eğitim birimi tekil (müşteri, ürün, ay); farklı aylarda alınan ürün her ayıyla ayrı birimdir,
    τ ağırlığı o aydaki son alışverişe göre; negatif örnekleme için pozitif çiftler değişmez."""
    v = _veri()
    m = LZ.model_kur(v, {**ORTAK, "tau": 14.0, "mevsim": "ay"}, 42)
    b = (v.train.with_columns((pl.col("date").dt.month() - 1).alias("ay"))
         .group_by("cust_idx", "item_idx", "ay").agg(pl.col("day_idx").min().alias("y"))
         .sort("cust_idx", "item_idx", "ay"))
    assert np.array_equal(m.u, b["cust_idx"].to_numpy()) and np.array_equal(m.ay, b["ay"].to_numpy())
    cift = v.train.select("cust_idx", "item_idx").unique()
    assert m.u.size == b.height > cift.height                          # birden çok ayda alınan çiftler var
    w = np.exp(-b["y"].to_numpy() / 14.0)
    assert np.allclose(m.w, w / w.sum())
    z = LZ.model_kur(v, {**ORTAK, "tau": 14.0, "mevsim": "yok"}, 42)
    assert np.array_equal(m.pos_keys, z.pos_keys) and z.u.size == cift.height


def test_mevsim_l2_ay_ozellik_sapmalarini_icerir():
    v = _veri()
    m = LZ.model_kur(v, {**ORTAK, "mevsim": "ay"}, 42)
    k = np.arange(64)
    _, r0 = m._bpr_k(k, train=False)
    for e in m.ay_b:
        e.weight.data += 1.0
    m.rng = np.random.default_rng(0)
    _, r1 = m._bpr_k(k, train=False)
    assert float(r1) > float(r0)


def test_id_kipinde_mevsim_yok_sayilir():
    """Madde 6: id kipi hibritin seçimini alır; seçimde mevsim 'ay' olsa da id kipinde terim yoktur."""
    v = _veri()
    a = _egit(LZ.model_kur(v, {**ORTAK, "kip": "id", "tau": 14.0, "mevsim": "ay"}, 42))
    b = _egit(LZ.model_kur(v, {**ORTAK, "kip": "id", "tau": 14.0, "mevsim": "yok"}, 42))
    assert a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2])


@pytest.mark.parametrize("Z", [LZ, MZ])
def test_baz_zamanli_ve_alanda(Z):
    """K56 d (v1.5): baz τ 14 + mevsim ay + readout havuz; ayarda yalnızca τ {7, 14, 28, 56} (τ = yok alanda yok)."""
    assert (Z.BAZ["tau"], Z.BAZ["mevsim"], Z.BAZ["readout"]) == (14.0, "ay", "havuz")
    assert Z.ARAMA_ALANI["tau"] == ("kat", [7.0, 14.0, 28.0, 56.0])
    assert "mevsim" not in Z.ARAMA_ALANI and "readout" not in Z.ARAMA_ALANI
    for k, spec in Z.ARAMA_ALANI.items():
        b = Z.BAZ[k]
        if spec[0] == "kat":
            assert ("-".join(map(str, b)) if isinstance(b, list) else b) in spec[1], k
        else:
            assert spec[1] <= b <= spec[2], k
    with pytest.raises(ValueError):
        Z.model_kur(_veri(), {**ORTAK, "mevsim": "hafta"}, 42)


# ---------------- pooled readout (K56 e) ----------------
@pytest.mark.parametrize("Z,cfg", [(LZ, {"kip": "hibrit"}), (LZ, {"kip": "id"}), (MZ, {"katmanlar": [16, 8]})])
def test_readout_gecmis_ve_agirliklar(Z, cfg):
    """Geçmiş: müşterinin son HAVUZ_L tekil ürünü, en yeni önce; log-ağırlık -yaş/τ; yalnızca eğitim dönemi."""
    v = _veri()
    m = Z.model_kur(v, {**cfg, **ORTAK, "tau": 14.0, "readout": "havuz"}, 42)
    g = (v.train.group_by("cust_idx", "item_idx").agg(pl.col("day_idx").min().alias("y"))
         .sort("cust_idx", "y", "item_idx"))
    for u in (0, 7, 123):
        gu = g.filter(pl.col("cust_idx") == u).head(Z.HAVUZ_L)
        n = gu.height
        assert np.array_equal(m.H[u, :n], gu["item_idx"].to_numpy())
        assert np.allclose(m.LW[u, :n], -gu["y"].to_numpy() / 14.0) and np.isneginf(m.LW[u, n:]).all()
    assert np.isfinite(m.LW).sum(1).max() <= Z.HAVUZ_L


@pytest.mark.parametrize("Z,cfg", [(LZ, {"kip": "hibrit"}), (LZ, {"kip": "id"}), (MZ, {"katmanlar": [16, 8]})])
def test_readout_egitimde_pozitif_havuzdan_cikar(Z, cfg):
    """_havuz(cikar=p): havuz v_p'ye bağlı değildir (ezber yok); cikar yoksa tam geçmiş."""
    v = _veri()
    m = Z.model_kur(v, {**cfg, **ORTAK, "readout": "havuz"}, 42)
    u = int(np.flatnonzero(np.isfinite(m.LW).sum(1) >= 3)[0])
    p = int(m.H[u, 0])
    us, ps = np.array([u]), np.array([p])
    with torch.no_grad():
        once_c, once_t = m._havuz(us, cikar=ps).clone(), m._havuz(us).clone()
        m.item_id.weight.data[p] += 3.0
        sonra_c, sonra_t = m._havuz(us, cikar=ps), m._havuz(us)
    assert torch.allclose(once_c, sonra_c) and not torch.allclose(once_t, sonra_t)


@pytest.mark.parametrize("Z,cfg", [(LZ, {"kip": "hibrit"}), (LZ, {"kip": "id"}), (MZ, {"katmanlar": [16, 8]})])
def test_readout_k25_belirlenimci_ve_etkili(Z, cfg):
    v = _veri()
    c = {**cfg, **ORTAK, "tau": 14.0, "readout": "havuz"}
    m = Z.model_kur(v, c, 42)
    ilk, kayip, s = _egit(m)
    assert abs(ilk - np.log(2)) <= 0.05 and np.isfinite(s).all() and kayip[1] < ilk
    assert np.array_equal(s, _egit(Z.model_kur(v, c, 42))[2])                        # aynı seed, aynı sonuç
    n_ana = len(Z.model_kur(v, {**cfg, **ORTAK}, 42).get_state())
    assert len(m.get_state()) == n_ana                                               # yeni parametre yok
    yok = _egit(Z.model_kur(v, {**c, "readout": "yok"}, 42))[2]
    assert not np.allclose(s, yok)                                                    # readout skoru değiştirir


@pytest.mark.parametrize("Z,cfg", [(LZ, {"kip": "hibrit"}), (LZ, {"kip": "id"}), (MZ, {"katmanlar": [16, 8]})])
def test_readout_tahminde_aday_kendi_havuzunda_yok(Z, cfg):
    """Tahmin de eğitimle aynı tanımı kullanır: (u, i) skorunda havuz i'yi içermez. score_batch her çift için
    _havuz(cikar=i) ile ayrı ayrı hesaplanan skora eşittir; geçmişteki ürünün vektörü değişse de kendi skoru,
    havuz yoluyla değişmez (yalnızca kendi ürün terimi üzerinden)."""
    v = _veri()
    m = Z.model_kur(v, {**cfg, **ORTAK, "tau": 14.0, "readout": "havuz", **({"mevsim": "ay"} if cfg.get("kip") != "id" else {})}, 42)
    m.fit_epoch(1)
    cu = np.arange(12)
    it = np.unique(np.concatenate([m.H[cu, :5].ravel(), np.arange(60)]))
    s = m.score_batch(cu, it)
    gecmis = 0
    with torch.no_grad():
        e_id = m.user(torch.as_tensor(cu))
        if hasattr(m, "ag"):
            av, b = m._all_items()
        else:
            vv, b = m._all_items()
        for j, i in enumerate(it):
            e = e_id + m._havuz(cu, cikar=np.full(cu.size, i))
            if hasattr(m, "ag"):
                x = m.ag.cikis(m.ag.gizli(m.ag.wu(e) + av[i][None, :])).squeeze(-1) + b[i]
            else:
                x = (e * vv[i][None, :]).sum(1) + b[i]
            if cfg.get("kip") == "id" and m.is_cold[i]:
                continue
            assert np.allclose(s[:, j], x.numpy(), atol=1e-5), int(i)
            gecmis += int((m.H[cu] == i).any())
    assert gecmis > 0                                                               # geçmişteki adaylar sınandı


def test_havuz_agirligi_eski_musteride_sifira_inmez():
    """Log-ağırlık: τ=7 ve yaş 700 gün de olsa (exp float32'de 0) havuz boşalmaz; çıkarılan ürün sonrası da."""
    H = np.array([[5, 9, 0]])
    LW = np.array([[-1.0, -700 / 7.0, -np.inf]])
    a = LZ.havuz_agirligi(LW, H, None)
    assert np.isclose(a.sum(), 1.0) and a[0, 2] == 0
    b = LZ.havuz_agirligi(LW, H, np.array([5]))
    assert np.allclose(b, [[0.0, 1.0, 0.0]])
    c = LZ.havuz_agirligi(LW - 1000.0, H, None)                                      # ölçekten bağımsız
    assert np.allclose(a, c)
    assert np.array_equal(MZ.havuz_agirligi(LW, H, np.array([5])), b)


def test_lightgcn_readout_kenar_agirligi():
    """LightGCN: readout = havuz ve τ varken komşuluk exp(-yaş/τ) ağırlıklı; τ yoksa ana modelle aynı."""
    from hm_model import lightgcn as G
    from hm_model import lightgcn_zaman as GZ
    v = _veri()
    c = {"device": "cpu", "batch": 2048, "d": 16}
    a = G.model_kur(v, c, 42)
    b = GZ.model_kur(v, {**c, "readout": "havuz", "tau": None}, 42)
    assert torch.equal(a.adj.to_dense(), b.adj.to_dense())
    z = GZ.model_kur(v, {**c, "readout": "havuz", "tau": 14.0}, 42)
    assert not torch.allclose(a.adj.to_dense(), z.adj.to_dense())
    assert abs(z.initial_loss() - np.log(2)) <= 0.05
