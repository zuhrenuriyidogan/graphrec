"""Öğrenilen pooled readout, zaman ve mevsim (readout.py, dizi.py, zaman.py; madde 11, 14). Sentetik veri; K27 smoke ister."""

from __future__ import annotations

import importlib
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")
from hm_model import dizi as D  # noqa: E402
from hm_model.cold_s2 import OZELLIKLER as S2_OZELLIK  # noqa: E402
from hm_model import readout as R  # noqa: E402
from hm_model import zaman as Z  # noqa: E402

SMOKE = Path.home() / "hm_data" / "packages" / "hm-v1-smoke"
OZELLIK = ["product_type_idx", "department_idx", "section_idx", "colour_group_idx", "graphical_appearance_idx",
           "garment_group_idx"]
CIFT = [("lightfm_dikkat", {"kip": "hibrit"}), ("lightfm_dikkat", {"kip": "id"}), ("mlp_dikkat", {"katmanlar": [16, 8]}),
        ("lightgcn_dikkat", {}), ("graphsage_dikkat", {}), ("two_tower", {})]
DIZI = [("sasrec", {"batch": 64}), ("bert4rec", {"batch": 64}), ("srgnn", {"batch": 256})]
GRAFLI = ("lightgcn_dikkat", "graphsage_dikkat")
MEVSIMLI = [m for m in CIFT if m[1].get("kip") != "id" and m[0] != "lightgcn_dikkat"]


def _veri(n_u=300, n_i=400, n_ev=9000, seed=0, cut=date(2020, 9, 9)):
    r = np.random.default_rng(seed)
    t = pl.DataFrame({"cust_idx": r.integers(0, n_u, n_ev).astype(np.int32),
                      "item_idx": (r.zipf(1.3, n_ev) % (n_i - 20)).astype(np.int32),          # son 20 ürün cold
                      "day_idx": (r.integers(1, 90, n_ev) * 7).astype(np.int32)}).unique(maintain_order=True)
    t = t.with_columns(pl.Series("date", [cut - timedelta(days=int(g)) for g in t["day_idx"]]),
                       pl.Series("ord_key", r.permutation(t.height).astype(np.uint32)))
    st = pl.DataFrame({"item_idx": np.arange(n_i), **{f: r.integers(0, 30, n_i) for f in OZELLIK}})
    r2 = np.random.default_rng(seed + 1000)                     # K12'nin öbür kategorik sütunları (S2 bütün 11'ini ister)
    st = st.with_columns(*[pl.Series(f, r2.integers(0, 10, n_i)) for f in S2_OZELLIK if f not in st.columns])
    dyn = pl.DataFrame({"item_idx": np.arange(n_i), "price_mean": r.random(n_i) + 0.1, "rel_price": r.random(n_i) + 0.5})
    return SimpleNamespace(train=t, item_static=st, item_dyn=dyn, cut=cut, n_items=n_i, n_customers=n_u)


def _kur(ad, cfg, v=None, seed=42):
    return importlib.import_module(f"hm_model.{ad}").model_kur(
        v or _veri(), {"d": 16, "batch": 2048, "device": "cpu", **cfg}, seed)


# ---------------- ağırlıklar ----------------
def test_agirlik_toplami_bir_bos_havuz_sifir():
    d = R.DikkatHavuz(8)
    V = torch.randn(3, 5, 8)
    kova = torch.tensor([[0, 1, 2, 7, 7], [3, -1, -1, -1, -1], [-1] * 5])
    a = d.agirlik(V, kova)
    assert torch.allclose(a.sum(1), torch.tensor([1.0, 1.0, 0.0])) and torch.all(a[kova < 0] == 0)
    assert torch.all(d(V, kova)[2] == 0)


def test_yas_kovasi_sinirlari_ve_sizinti_durur():
    y = np.array([[1, 7, 8, 14, 15, 364, 365, 900, -1]])
    assert R.yas_kovasi(y).tolist() == [[0, 0, 1, 1, 2, 6, 7, 7, -1]]
    with pytest.raises(AssertionError):
        R.yas_kovasi(np.array([[3, 0]]))                                       # sorgu günüyle aynı gün


@pytest.mark.parametrize("ad,cfg", CIFT + DIZI)
def test_agirliklar_gercekten_ogrenilir(ad, cfg):
    m = _kur(ad, cfg)
    assert m.dikkat.n_parametre() == 16 * 16 + 16 + R.N_KOVA
    assert torch.all(m.dikkat.b == 0)                                          # yakınlık önceden verilmez
    beklenen = np.log(2) if m.loss_type == "bpr" else np.log(m.n_softmax_classes())
    assert abs(m.initial_loss() - beklenen) < 0.05 * max(1, beklenen)          # K25
    once = {n: p.detach().clone() for n, p in m.dikkat.named_parameters()}
    opt = {id(p) for g in m.opt.param_groups for p in g["params"]}
    for e in (1, 2):
        m.fit_epoch(e)
    for n, p in m.dikkat.named_parameters():
        assert id(p) in opt and not torch.equal(once[n], p), n
    if ad == "lightgcn_dikkat":
        assert m.katman_s.numel() == m.c["katman"] + 1 and torch.any(m.katman_s != 0)


@pytest.mark.parametrize("ad,cfg", CIFT + DIZI)
def test_ayni_seed_ve_durum_kaydi(ad, cfg):
    v = _veri()
    b = _kur(ad, cfg, v)                                                       # kur + eğit art arda (dropout global RNG kullanır)
    kb = b.fit_epoch(1)
    a = _kur(ad, cfg, v)
    assert a.fit_epoch(1) == kb
    cu, it = np.arange(40), np.arange(v.n_items)
    s = a.score_batch(cu, it)
    assert np.array_equal(s, b.score_batch(cu, it)) and np.isfinite(s).all()
    durum = a.get_state()                                                      # K28: readout ağırlıkları da kayıtlı
    a.fit_epoch(2)
    assert not np.array_equal(s, a.score_batch(cu, it))
    a.set_state(durum)
    assert np.array_equal(s, a.score_batch(cu, it))


@pytest.mark.parametrize("ad,cfg", CIFT + DIZI)
def test_eski_formullu_ayar_reddedilir(ad, cfg):
    with pytest.raises(ValueError):
        _kur(ad, {**cfg, "readout": "havuz"})


def test_lightgcn_katman_agirligi_baslangicta_ortalama():
    from hm_model import lightgcn as A
    m = _kur("lightgcn_dikkat", {})
    assert torch.allclose(m._propagate(), A.LightGCN._propagate(m), atol=1e-7)


# ---------------- havuzun içeriği ----------------
@pytest.mark.parametrize("ad,cfg", CIFT)
def test_havuz_yalnizca_onceki_gunlerden_kaba_kuvvet(ad, cfg):
    """Eğitim havuzu = birimin alışveriş gününden ÖNCE alınan son 50 tekil ürün (pozitif hariç), yaş o güne göre.
    Graf modellerinde standart kip (zamansal kipin havuzu: test_zamansal_graf.py)."""
    v = _veri()
    m = _kur(ad, {**cfg, "graf": "standart"} if ad in GRAFLI else cfg, v)
    ev = list(zip(*(v.train[c].to_list() for c in ("cust_idx", "item_idx", "day_idx", "date"))))
    for k in np.random.default_rng(1).choice(m.u.size, 150, replace=False):
        benim = [x for x in ev if x[0] == m.u[k]]
        ay = None if not hasattr(m, "ay") else m.ay[k] + 1
        yas = min(g for _, i, g, t in benim if i == m.i[k] and (ay is None or t.month == ay))
        son = {}
        for _, i, g, _t in benim:
            if g > yas:
                son[i] = min(son.get(i, 10**9), g - yas)
        bek = dict(sorted(son.items(), key=lambda x: (x[1], x[0]))[:50])
        bek.pop(int(m.i[k]), None)
        H, kova = m.gecmis.egitim(np.array([k]), m.i[[k]])
        al = {int(h): int(b) for h, b in zip(H[0], kova[0]) if b >= 0}
        assert al == {i: int(np.searchsorted(R.KOVA_SINIR, g)) for i, g in bek.items()}
        assert m.gecmis.gun_e[k] == len({g for _, _, g, _t in benim if g > yas})       # önceki alışveriş günü sayısı


def test_tahmin_havuzu_butun_gecmis():
    v = _veri()
    g = Z.Gecmis(v, *Z.cift_birimleri(v)[::2])
    t = v.train.group_by("cust_idx", "item_idx").agg(pl.col("day_idx").min().alias("y")).sort("cust_idx", "y", "item_idx")
    for c in (0, 7, 123):
        x = t.filter(pl.col("cust_idx") == c).head(50)
        H, K = g.tahmin(np.array([c]))
        assert np.array_equal(H[0][K[0] >= 0], x["item_idx"].to_numpy())
        assert np.array_equal(K[0][K[0] >= 0], np.searchsorted(R.KOVA_SINIR, x["y"].to_numpy()))
        assert g.gun_t[c] == v.train.filter(pl.col("cust_idx") == c)["date"].n_unique()


def test_dizi_egitim_havuzu_onekten_ve_uzun_gecmiste_tam():
    v = _veri(n_u=12, n_ev=9000)                                              # müşteri başına > 4·50 olay
    d = D.Diziler(v)
    p = np.random.default_rng(0).choice(np.flatnonzero(d.hedefli), 200, replace=False)
    T = d.gun[d.bofs[d.sonraki[d.bas[p]]]]
    H, Y = d.havuz_yas(d.cust[p], p + 1, T)
    assert (p - d.cofs[d.cust[p]] > 200).any()
    for q in range(p.size):
        a, b = d.cofs[d.cust[p[q]]], p[q] + 1
        assert np.all(d.gun[a:b] < T[q])
        son = {d.item[x]: d.gun[x] for x in range(a, b)}
        bek = sorted(son.items(), key=lambda t: (-t[1], t[0]))[:50]
        assert H[q, :len(bek)].tolist() == [t[0] for t in bek]
        assert Y[q, :len(bek)].tolist() == [T[q] - t[1] for t in bek] and np.all(Y[q, len(bek):] == -1)


def test_dizi_havuzu_bos_onekte_bos_doner():
    """Batch'teki bütün sorguların öneki boşsa (ör. son küçük batch) hata vermez, havuz boş döner."""
    d = D.Diziler(_veri(n_u=12))
    c = np.array([0, 3, 5])
    for e in (d.cofs[c], d.cofs[c[:1]]):                                    # öneki boş sorgular
        k = c[:e.size]
        H, Y = d.havuz_yas(k, e, np.full(e.size, d.cut_gun))
        assert H.shape == (e.size, R.HAVUZ_L) and np.all(H == 0) and np.all(Y == -1)
    karisik = np.array([d.cofs[0], d.cofs[3] + 2])                            # biri boş, biri dolu
    H, Y = d.havuz_yas(np.array([0, 3]), karisik, np.full(2, d.cut_gun))
    assert np.all(Y[0] == -1) and (Y[1] >= 0).sum() >= 1


# ---------------- puanlanan ürün havuzdan çıkar ----------------
@pytest.mark.parametrize("ad,cfg", CIFT)
def test_tahminde_aday_kendi_havuzunda_yok(ad, cfg):
    """Toplu puanlama = her çift tek tek, aday havuzdan çıkarılarak."""
    v = _veri()
    m = _kur(ad, cfg, v)
    m.fit_epoch(1)
    warm = np.flatnonzero(~m.is_cold)
    s = m.score_batch(np.arange(8), warm)
    tw = torch.as_tensor(warm)
    with torch.no_grad():
        for c in range(8):
            H, K = m.gecmis.tahmin(np.full(warm.size, c), warm)
            assert not ((H == warm[:, None]) & (K >= 0)).any()
            if ad == "two_tower":
                vv, b = m._all_items()
                x = (m._kullanici(H, K, np.full(warm.size, m.gecmis.gun_t[c])) * vv[tw]).sum(1) / m.c["sicaklik"] + b[tw]
            elif ad in ("lightgcn_dikkat", "graphsage_dikkat"):
                f = m._final_emb()
                hc, hi, b = (f[:m.n_u], f[m.n_u:], torch.zeros(m.n_i)) if ad == "lightgcn_dikkat" else f
                x = ((hc[c] + Z.havuzla(m.dikkat, hi, H, K)) * hi[tw]).sum(1) + b[tw]
            else:
                vv, b = m._all_items()
                e = m.user.weight[c] + m._havuz(H, K)
                x = (m.ag.cikis(m.ag.gizli(m.ag.wu(e) + vv[tw])).squeeze(-1) if ad == "mlp_dikkat"
                     else (e * vv[tw]).sum(1)) + b[tw]
            assert np.allclose(s[c], x.numpy(), atol=1e-4)


def test_dizi_havuz_logit_puanlanan_urunu_cikarir():
    """Her aday sütunu (tekrar edenler dahil) kendisi çıkarılmış havuzla puanlanır; kaba kuvvetle aynı."""
    v = _veri()
    d = D.Diziler(v)
    torch.manual_seed(0)
    dik, W, cu = R.DikkatHavuz(8), torch.randn(v.n_items + 1, 8), np.arange(60)
    H, K = d.havuz_tahmin(cu)
    h = torch.randn(cu.size, 8)
    aday = np.r_[np.arange(150), np.arange(40)]
    with torch.no_grad():
        s = d.havuz_logit(dik, h, H, K, W, aday)
        for j, x in enumerate(aday):
            u = h + dik(W[torch.as_tensor(H)], np.where(H == x, -1, K))
            assert np.allclose(s[:, j].numpy(), (u @ W[x]).numpy(), atol=1e-4)


# ---------------- örnekleme ve mevsim (K56 a-b) ----------------
def test_tau_orneklemesi_yakini_one_cikarir():
    m = _kur("lightfm_dikkat", {"kip": "id", "tau": 14.0})
    yas = Z.cift_birimleri(_veri())[2]
    w = np.exp(-yas / 14.0)
    assert np.allclose(m.w, w / w.sum())
    assert np.mean(yas[m._sira()] <= 28) > 5 * np.mean(yas <= 28)


def test_hedef_ayi_yalnizca_kesimden():
    assert [Z.hedef_ayi(x) for x in (date(2020, 9, 9), date(2020, 9, 28), date(2019, 12, 4))] == [8, 9, 11]


@pytest.mark.parametrize("ad,cfg", MEVSIMLI)
def test_mevsim_terimi_herkese_ayni_ve_cold_ozellikten(ad, cfg):
    v = _veri()
    m = _kur(ad, {**cfg, "graf": "standart"} if ad in GRAFLI else cfg, v)      # zamansal birim: hafta (ayrı test)
    ay = v.train.with_columns(pl.col("date").dt.month().alias("ay")).select("cust_idx", "item_idx", "ay").unique()
    assert m.u.size == ay.height                                               # birim (müşteri, ürün, ay)
    m.fit_epoch(1)
    it = np.arange(m.n_i)

    def skor():
        m._item_cache = m._final = None
        return m.score_batch(np.arange(5), it)
    s9 = skor()
    m.hedef_ay = 0
    fark = s9 - skor()
    assert not np.allclose(fark, 0) and np.allclose(fark, fark[0][None, :], atol=1e-4)
    cold = np.flatnonzero(m.is_cold)
    once = skor()[:, cold]
    m.item_id.weight.data[torch.as_tensor(cold)] += 5.0                        # cold kimliği kullanılmaz (S1)
    assert np.allclose(once, skor()[:, cold], atol=1e-5) and np.unique(once[0]).size > 1


def test_id_kipinde_mevsim_yok():
    m = _kur("lightfm_dikkat", {"kip": "id"})
    assert not m.mevsim and not hasattr(m, "ay_vec")


# ---------------- Optuna ve K27 ----------------
def test_optuna_kaydi():
    from hm_model import optuna_ayar as O
    for ad, _ in CIFT + DIZI:
        M = importlib.import_module(f"hm_model.{ad}")
        p = O.baz_params(M)
        assert M.BAZ["readout"] == "dikkat" and not {"readout", "mevsim", "gamma"} & set(M.ARAMA_ALANI)
        assert (p.get("tau") == 14.0) == ((ad, _) in CIFT) and ("tau" in M.BAZ) == ((ad, _) in CIFT)
        ek = {"lightfm_dikkat": ["_hibrit", "_id"], "two_tower": ["_featid", "_feat"]}.get(ad, [""])
        assert all(ad + e in O.COLD for e in ek)
    assert O.KIPLI == {"lightfm": "hibrit", "lightfm_dikkat": "hibrit", "two_tower": "featid"}


@pytest.mark.skipif(not (SMOKE / "SHA256SUMS").exists(), reason="smoke paketi yok")
@pytest.mark.parametrize("ad,cfg", CIFT + [(a, {"graf": "standart"}) for a in GRAFLI] + [(a, {}) for a, _ in DIZI])
def test_k27_sorgu_ani(ad, cfg):
    from hm_model import sablon as S
    M = importlib.import_module(f"hm_model.{ad}")
    ek = {"katman": 1} if "katman" in M.BAZ else {}
    b = {"sasrec": 512, "bert4rec": 512, "srgnn": 1024, "two_tower": 8192}.get(ad, 65536)
    assert S.sorgu_ani_testi(M.model_kur, {"d": 8, "batch": b, "device": "cpu", **ek, **cfg}, str(SMOKE)) is True
