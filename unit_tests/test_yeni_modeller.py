"""Yeni modeller (SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower): K25, K27, K29-K30, K56 f-g ve arama alanları.
Smoke paketi (~/hm_data/packages/hm-v1-smoke) ve PyTorch gerekir; yoksa atlanır."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

SMOKE = Path.home() / "hm_data" / "packages" / "hm-v1-smoke"
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not (SMOKE / "SHA256SUMS").exists(), reason="smoke paketi yok")

from hm_model import sablon as S  # noqa: E402

_VERI = {}


def _veri():
    if "v" not in _VERI:
        _re, _tk, sp, _ = S.puanlayici_yukle(S.paket_bul(str(SMOKE)))
        _VERI["v"] = replace(S.veri_yukle(S.paket_bul(str(SMOKE)), "val", sp), wd=None)
    return _VERI["v"]


ZAMAN = {"tau": 14.0, "mevsim": "ay", "readout": "havuz"}          # = baz (K56 d, v1.5)
KAPALI = {"tau": None, "mevsim": "yok", "readout": "yok"}           # yalnızca testte: zaman bileşenleri kapalı
KUCUK = {"sasrec": {"d": 16, "katman": 1, "batch": 512}, "bert4rec": {"d": 16, "katman": 1, "batch": 512},
         "srgnn": {"d": 16, "batch": 1024}, "graphsage": {"d": 16, "katman": 1, "batch": 65536},
         "two_tower": {"d": 16, "batch": 8192}}
DURUMLAR = [("sasrec", {}), ("sasrec", {"kayip": "tam"}), ("bert4rec", {}), ("srgnn", {}), ("graphsage", {}),
            ("graphsage", KAPALI), ("two_tower", {}), ("two_tower", {"kip": "feat"}), ("two_tower", KAPALI)]


@pytest.mark.parametrize("ad,cfg", DURUMLAR)
def test_k25_ilk_kayip(ad, cfg):
    """K25: BPR'da ln 2; softmax'ta (madde 12) sıcak havuzun tamamında ln(sıcak ürün sayısı), şablonun kontrolüyle."""
    M = importlib.import_module(f"hm_model.{ad}")
    m = M.model_kur(_veri(), {**cfg, "device": "cpu"}, 42)
    if m.loss_type == "bpr":
        assert abs(m.initial_loss() - np.log(2)) < 0.02
    else:
        assert m.n_softmax_classes() == _veri().train["item_idx"].n_unique()
        assert abs(m.initial_loss() - np.log(m.n_softmax_classes())) < 0.02 * np.log(m.n_softmax_classes())


@pytest.mark.parametrize("ad,cfg", [("sasrec", {}), ("bert4rec", {}), ("srgnn", {}), ("graphsage", ZAMAN),
                                    ("two_tower", ZAMAN)])
def test_k27_sorgu_ani(ad, cfg):
    M = importlib.import_module(f"hm_model.{ad}")
    assert S.sorgu_ani_testi(M.model_kur, {**KUCUK[ad], **cfg, "device": "cpu"}, str(SMOKE)) is True


@pytest.mark.parametrize("ad", ["sasrec", "bert4rec", "srgnn", "graphsage", "two_tower"])
def test_arama_alani_bazi_ve_bolum3_varyantlarini_icerir(ad):
    """Madde 10: alan baz ve Bölüm 3'ün varyantlarını içerir; zaman (K56 d-f, v1.6) bütün yeni modellerde: baz τ 14 +
    readout havuz (+ mevsim ay çift tabanlılarda), ayarda yalnızca τ {7, 14, 28, 56}."""
    from hm_model import optuna_ayar as O
    M = importlib.import_module(f"hm_model.{ad}")
    O.baz_params(M)                                                    # baz alanın içinde (deneme 0-1)
    for v, deg in M.VARYANTLAR.items():
        for k, x in deg.items():
            spec = M.ARAMA_ALANI[k]
            assert (x in spec[1]) if spec[0] == "kat" else (spec[1] <= x <= spec[2]), (v, k, x)
    assert "mevsim" not in M.ARAMA_ALANI and "readout" not in M.ARAMA_ALANI
    assert M.ARAMA_ALANI["tau"] == ("kat", [7.0, 14.0, 28.0, 56.0])
    assert (M.BAZ["tau"], M.BAZ["readout"]) == (14.0, "havuz")                              # baz zamanlı
    assert ("mevsim" in M.BAZ) == (ad in ("graphsage", "two_tower")) and M.BAZ.get("mevsim", "ay") == "ay"
    if ad == "two_tower":
        assert "gamma" not in M.ARAMA_ALANI                     # readout hep açık: γ kullanılmaz, aranmaz


# ---------------- ortak dizi kodu (K29, K30) ----------------
def test_dizi_sirasi_sepetler_ve_parcalar():
    from hm_model import dizi as D
    v = _veri()
    d = D.Diziler(v)
    ev = v.train.sort("cust_idx", "date", "ord_key", "item_idx")
    assert np.array_equal(d.item, ev["item_idx"].to_numpy())
    # sepet = aynı müşteri, aynı gün; sonraki sepet aynı müşterinin bir sonraki alışveriş günü
    gun = ev["date"].cast(pl.Int32).to_numpy()
    cust = ev["cust_idx"].to_numpy()
    b = d.bofs[:-1]
    s = d.sonraki
    ok = s >= 0
    assert np.all(cust[b[ok]] == cust[d.bofs[s[ok]]]) and np.all(gun[b[ok]] < gun[d.bofs[s[ok]]])
    # parçalar: her kayıp pozisyonu tam bir parçada, parça boyu <= L, en yeni parça müşterinin son L olayı
    pb, pe = d.parcalar(50)
    say = np.zeros(d.item.size, dtype=np.int64)
    for x, y in zip(pb, pe):
        say[x:y] += 1
    assert np.all(say[d.hedefli] == 1) and np.all(pe - pb <= 50)
    idx, okm, n = d.son_olaylar(np.array([0, 1, 2]), 50)
    for j, c in enumerate([0, 1, 2]):
        assert np.array_equal(d.item[idx[j, :n[j]]], d.item[d.cofs[c]:d.cofs[c + 1]][-50:])


def test_k30_hedef_sepeti_maskelenir_etiket_kalir():
    from hm_model import dizi as D
    d = D.Diziler(_veri())
    rng = np.random.default_rng(0)
    boy = d.bofs[1:] - d.bofs[:-1]
    sepet = np.flatnonzero(boy >= 3)[:50]
    hedef = d.hedef_cek(rng, sepet)
    ut, etiket = np.unique(hedef, return_inverse=True)
    aday = np.concatenate([ut, d.negatifler(rng), d.item[d.bofs[sepet]]])     # sepet ürünlerini negatife de koy
    r, col = d._sepet_maskesi(sepet, aday, etiket)
    m = np.zeros((sepet.size, aday.size), bool)
    m[r, col] = True
    for j, sp_ in enumerate(sepet):
        uyeler = set(d.item[d.bofs[sp_]:d.bofs[sp_ + 1]])
        beklenen = np.array([a in uyeler for a in aday])
        beklenen[etiket[j]] = False
        assert np.array_equal(m[j], beklenen)
        assert hedef[j] in uyeler


def test_bert4rec_sepet_maskesi_ve_tekrarlar():
    from hm_model import bert4rec as B
    m = B.model_kur(_veri(), {"d": 16, "katman": 1, "device": "cpu"}, 42)
    tok, ok, kp, sepet, hedef = m._maskele(np.arange(min(500, m.pb.size)), 0.3, 0.5)
    assert np.all(tok[kp] == m.MASK) and np.all(tok[~ok] == m.PAD)
    rows = np.nonzero(kp)
    for r, c, h, sp_ in zip(rows[0], rows[1], hedef, sepet):
        assert h not in set(tok[r, c + 1:][ok[r, c + 1:]])                    # hedefin sonraki tekrarı görünmez
        uyeler = set(m.D.item[m.D.bofs[sp_]:m.D.bofs[sp_ + 1]])
        assert h in uyeler                                                     # hedef maskelenen sepetten


# ---------------- cold ve geçmişten çıkarma ----------------
def test_cold_dizi_modelleri_puanlamaz_ozellikliler_puanlar():
    from hm_model import dizi as D
    v = _veri()
    cold = np.flatnonzero(D.Diziler(v).is_cold)[:200]
    cs = np.arange(5)
    for ad in ("sasrec", "srgnn"):
        s = importlib.import_module(f"hm_model.{ad}").model_kur(v, {**KUCUK[ad], "device": "cpu"}, 42).score_batch(cs, cold)
        assert np.all(s == D.COLD_SKOR)
    for ad in ("graphsage", "two_tower"):
        s = importlib.import_module(f"hm_model.{ad}").model_kur(v, {**KUCUK[ad], "device": "cpu"}, 42).score_batch(cs, cold)
        assert np.all(np.isfinite(s)) and np.all(s > -1e8) and np.unique(s[0]).size > 1   # S1: özelliklerden


@pytest.mark.parametrize("cfg", [KAPALI, {}])
def test_two_tower_puanlanan_urun_gecmisten_cikarilir(cfg):
    """Tahminde geçmişteki aday, kendisi çıkarılmış geçmişle puanlanır (eğitimdeki pozitifle aynı tanım, K56 c/g)."""
    from hm_model import two_tower as T
    m = T.model_kur(_veri(), {"d": 16, "device": "cpu", **cfg}, 42)
    m.fit_epoch(1)
    cu = np.arange(40)
    it = np.unique(m.H[cu][np.isfinite(m.LW[cu])])[:300]
    s = m.score_batch(cu, it)
    v_all, b_all = m._all_items()
    with torch.no_grad():
        for r in range(cu.size):
            for j, h in enumerate(it):
                gecmiste = np.any((m.H[cu[r]] == h) & np.isfinite(m.LW[cu[r]]))
                u = m._kullanici(cu[r:r + 1], np.array([h]) if gecmiste else None)
                beklenen = float((u[0] * v_all[h]).sum() / m.c["sicaklik"] + b_all[h])
                assert abs(s[r, j] - beklenen) < 1e-4


def test_graphsage_readout_tau_yokken_etkisiz():
    from hm_model import graphsage as G
    v = _veri()
    a = G.model_kur(v, {"d": 16, "katman": 1, "device": "cpu", **KAPALI}, 42)
    b = G.model_kur(v, {"d": 16, "katman": 1, "device": "cpu", **KAPALI, "readout": "havuz"}, 42)
    assert torch.equal(a.A_ci.A.to_dense(), b.A_ci.A.to_dense())
    c = G.model_kur(v, {"d": 16, "katman": 1, "device": "cpu", **KAPALI, "readout": "havuz", "tau": 7.0}, 42)
    assert not torch.equal(a.A_ci.A.to_dense(), c.A_ci.A.to_dense())
    s = torch.sparse.mm(c.A_ci.A, torch.ones(c.n_i, 1)).squeeze(1)
    assert torch.allclose(s[s > 0], torch.ones_like(s[s > 0]), atol=1e-5)    # eski müşteride de satır toplamı 1


@pytest.mark.parametrize("ad", ["sasrec", "bert4rec", "srgnn", "two_tower", "graphsage"])
def test_ayni_seed_birebir_cpu(ad):
    """Aynı seed iki koşu CPU'da birebir aynı, baz ayarla (zamanlı; Hücre 2b'nin CPU karşılığı; GraphSAGE'de geri
    yayılım Aᵀ ile)."""
    M = importlib.import_module(f"hm_model.{ad}")
    v = _veri()

    def kos():
        m = M.model_kur(v, {**KUCUK[ad], "device": "cpu"}, 42)
        return [m.initial_loss(), m.fit_epoch(1)], m.score_batch(np.arange(30), np.arange(2000))
    (k1, s1), (k2, s2) = kos(), kos()
    assert k1 == k2 and np.array_equal(s1, s2)


# ---------------- dizi modellerinde pooled readout (K56 c, f, g; v1.6) ----------------
def test_dizi_tahmin_havuzu_gecmis_havuzuyla_birebir():
    """K56 g: tahmin havuzu (sorgu anı kesim) zaman.gecmis_havuzu ile bütün müşterilerde birebir aynı."""
    from hm_model import dizi as D
    from hm_model import zaman as Z
    v = _veri()
    d = D.Diziler(v)
    for tau in (7.0, 14.0, None):
        H0, LW0 = Z.gecmis_havuzu(v, v.n_customers, Z.HAVUZ_L, tau)
        H1, LW1 = d.havuz_tahmin(np.arange(v.n_customers), tau)
        assert np.array_equal(H0, H1) and np.array_equal(LW0, LW1)


def test_dizi_egitim_havuzu_onekten_ve_sorgu_gununden():
    """Eğitim havuzu: sorgu günü T'den önceki olaylar (sonraki olaylar sızmaz), yaş = T - son alışveriş günü; kısa
    pencerede L tekil ürün çıkmayan uzun önekler de tam (4L geri bakışın ötesi)."""
    from hm_model import dizi as D
    v = _veri()
    d = D.Diziler(v)
    rng = np.random.default_rng(0)
    p = rng.choice(np.flatnonzero(d.hedefli), 300, replace=False)
    uzun = np.flatnonzero(d.hedefli & (np.arange(d.item.size) - d.cofs[d.cust] > 4 * 50))[:100]   # uzun önekler
    p = np.r_[p, uzun]
    T = d.gun[d.bofs[d.sonraki[d.bas[p]]]]
    H, LW = d.havuz(d.cust[p], p + 1, T, 14.0)
    for q in range(p.size):
        a, b = d.cofs[d.cust[p[q]]], p[q] + 1
        assert np.all(d.gun[a:b] < T[q])                                       # önek = T'den önceki olaylar
        son = {}
        for x in range(a, b):
            son[d.item[x]] = d.gun[x]                                          # her ürünün son günü
        bek = sorted(son.items(), key=lambda t: (-t[1], t[0]))[:50]
        k = len(bek)
        assert np.array_equal(H[q, :k], [t[0] for t in bek])
        assert np.array_equal(LW[q, :k], [-(T[q] - t[1]) / 14.0 for t in bek]) and np.all(np.isneginf(LW[q, k:]))


def test_dizi_havuz_logit_puanlanan_urunu_cikarir():
    """Her aday sütunu (tekrar edenler dahil) kendisi çıkarılmış havuzla puanlanır; kaba kuvvetle aynı."""
    from hm_model import dizi as D
    from hm_model import zaman as Z
    v = _veri()
    d = D.Diziler(v)
    g = torch.Generator().manual_seed(0)
    W = torch.randn(v.n_items + 1, 8, generator=g)
    cu = np.arange(200)
    H, LW = d.havuz_tahmin(cu, 7.0)
    h = torch.randn(cu.size, 8, generator=g)
    gec = np.unique(H[np.isfinite(LW)])
    aday = np.r_[gec[:150], gec[:40], np.arange(300)]                         # havuzdakiler, tekrarlar, diğerleri
    s = d.havuz_logit(h, H, LW, W, aday)
    for r in range(cu.size):
        for j, x in enumerate(aday):
            a = torch.as_tensor(Z.havuz_agirligi(LW[r:r + 1], H[r:r + 1], np.array([x])))[0]
            u = h[r] + (a[:, None] * W[torch.as_tensor(H[r])]).sum(0)
            assert abs(float(s[r, j]) - float(u @ W[x])) < 1e-4


@pytest.mark.parametrize("ad", ["sasrec", "bert4rec", "srgnn"])
def test_dizi_readout_skoru_degistirir(ad):
    M = importlib.import_module(f"hm_model.{ad}")
    v = _veri()
    a = M.model_kur(v, {**KUCUK[ad], "device": "cpu", "readout": "yok"}, 42).score_batch(np.arange(30), np.arange(3000))
    b = M.model_kur(v, {**KUCUK[ad], "device": "cpu"}, 42).score_batch(np.arange(30), np.arange(3000))
    assert not np.array_equal(a, b)
