"""S2 cold-start (K40, `hm_model/cold_s2.py`) ve T2 ek analizi (K10, K42, `hm_model/cold_t2.py`). Sentetik; paket gerekmez."""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from hm_model import cold_s2 as S2

KOK = Path(__file__).resolve().parents[1]


# ---------------- komşu seçimi: kaba kuvvet ----------------
def _kaba_kuvvet(F, is_cold, k, sicaklik):
    """Tanımın düz yazımı: sim = ortak bilinen değer / sqrt(n_bilinen_c · n_bilinen_j); sıra (−sim, tie_key)."""
    warm = [j for j in range(len(F)) if not is_cold[j]]
    out = {}
    for c in np.flatnonzero(is_cold):
        nc = sum(1 for x in F[c] if x > 0)
        sims = []
        for j in warm:
            nj = sum(1 for x in F[j] if x > 0)
            ortak = sum(1 for a, b in zip(F[c], F[j]) if a > 0 and a == b)
            s = ortak / np.sqrt(nc * nj) if nc * nj > 0 else 0.0
            sims.append((-round(s, 9), int((j * 2654435761) % 2**32), j, s))
        sims.sort()
        sec = sims[:k]
        z = np.array([x[3] for x in sec]) / sicaklik
        w = np.exp(z - z.max())
        out[int(c)] = ([x[2] for x in sec], w / w.sum())
    return out


@pytest.mark.parametrize("seed,k", [(0, 3), (1, 5), (2, 20)])
def test_komsular_kaba_kuvvetle_ayni(seed, k):
    r = np.random.default_rng(seed)
    n = 60
    F = r.integers(0, 4, (n, 5))                                     # 0 = bilinmiyor; çok eşitlik var
    F[7] = 0                                                         # bilinen özelliği olmayan ürün
    is_cold = r.random(n) < 0.3
    is_cold[7] = True
    cold, komsu, w = S2.komsular(F, is_cold, k=k, sicaklik=0.1)
    bek = _kaba_kuvvet(F, is_cold, min(k, int((~is_cold).sum())), 0.1)
    assert cold.tolist() == sorted(bek)
    for a, c in enumerate(cold):
        assert komsu[a].tolist() == bek[int(c)][0]
        assert np.allclose(w[a], bek[int(c)][1]) and abs(w[a].sum() - 1) < 1e-12
    assert not is_cold[komsu].any()                                  # K40: komşu havuzu yalnızca sıcaklar


def test_bilinmeyen_eslesme_sayilmaz_ve_belirlenimci():
    F = np.array([[0, 0, 5], [0, 0, 5], [0, 1, 5], [2, 1, 5], [0, 0, 0]])
    is_cold = np.array([True, False, False, False, False])
    cold, komsu, w = S2.komsular(F, is_cold, k=4)
    # sim(0,1) = 1/1, sim(0,2) = 1/sqrt(2), sim(0,3) = 1/sqrt(3), sim(0,4) = 0 (0 = bilinmiyor eşleşmez)
    assert komsu[0].tolist() == [1, 2, 3, 4]
    assert np.all(np.diff(w[0]) < 0)
    c2, k2, w2 = S2.komsular(F, is_cold, k=4)
    assert np.array_equal(komsu, k2) and np.array_equal(w, w2)


# ---------------- doldurma ----------------
def _st(n, r):
    return pl.DataFrame({"item_idx": np.arange(n), **{f: r.integers(0, 6, n) for f in S2.OZELLIKLER}})


@pytest.mark.parametrize("torchlu", [False, True])
def test_doldur_formul_norm_ve_sicaklar_degismez(torchlu):
    r = np.random.default_rng(3)
    n, d = 80, 6
    is_cold = r.random(n) < 0.25
    s2 = S2.S2(_st(n, r), is_cold)
    X = r.normal(size=(n + 2, d)).astype(np.float32)                 # +2: PAD/MASK gibi fazla satırlar
    if torchlu:
        torch = pytest.importorskip("torch")
        Y = s2.doldur(torch.as_tensor(X)).numpy()
    else:
        Y = s2.doldur(X)
    cold, komsu, w = s2.komsu_agirlik()
    assert np.array_equal(Y[~np.r_[is_cold, False, False]], X[~np.r_[is_cold, False, False]])
    for a, c in enumerate(cold):
        v = (w[a][:, None] * X[komsu[a]].astype(np.float64)).sum(0)
        v *= np.linalg.norm(X[komsu[a]], axis=1).mean() / np.linalg.norm(v)
        assert np.allclose(Y[c], v, atol=1e-5)
    if not torchlu:
        assert not np.shares_memory(X, Y)                            # kopya: modelin tablosu değişmez


def test_doldur_sapmali_birlesik_vektor():
    r = np.random.default_rng(4)
    n = 50
    is_cold = r.random(n) < 0.3
    s2 = S2.S2(_st(n, r), is_cold)
    V, b = r.normal(size=(n, 4)), r.normal(size=n)
    V2, b2 = s2.doldur_sapmali(V, b)
    Z = s2.doldur(np.c_[V, b])
    assert np.allclose(V2, Z[:, :-1]) and np.allclose(b2, Z[:, -1])
    assert np.array_equal(V2[~is_cold], V[~is_cold]) and np.array_equal(b2[~is_cold], b[~is_cold])


def test_eksik_ozellik_sutunu_dur():
    st = pl.DataFrame({"item_idx": np.arange(5), "product_type_idx": np.arange(5)})
    s2 = S2.S2(st, np.array([True, False, False, False, False]))          # kurulum sessiz (eğitim etkilenmez)
    with pytest.raises(AssertionError, match="DUR"):
        s2.doldur(np.ones((5, 2)))


# ---------------- modeller (sentetik veri, 11 özellik) ----------------
def _veri(n_u=250, n_i=400, n_ev=8000, seed=0, cut=date(2020, 9, 9)):
    r = np.random.default_rng(seed)
    t = pl.DataFrame({"cust_idx": r.integers(0, n_u, n_ev).astype(np.int32),
                      "item_idx": (r.zipf(1.3, n_ev) % (n_i - 30)).astype(np.int32),        # son 30 ürün cold
                      "day_idx": (r.integers(1, 90, n_ev) * 7).astype(np.int32)}).unique(maintain_order=True)
    t = t.with_columns(pl.Series("date", [cut - timedelta(days=int(g)) for g in t["day_idx"]]),
                       pl.Series("ord_key", r.permutation(t.height).astype(np.uint32)))
    st = pl.DataFrame({"item_idx": np.arange(n_i), **{f: r.integers(0, 8, n_i) for f in S2.OZELLIKLER}})
    dyn = pl.DataFrame({"item_idx": np.arange(n_i), "price_mean": r.random(n_i) + 0.1, "rel_price": r.random(n_i) + 0.5})
    return SimpleNamespace(train=t, item_static=st, item_dyn=dyn, cut=cut, n_items=n_i, n_customers=n_u)


S2_MODELLERI = [("lightfm_dikkat", {"kip": "id", "d": 16, "batch": 2048, "device": "cpu"}),
                ("lightgcn_dikkat", {"d": 16, "katman": 1, "batch": 2048, "device": "cpu"}),
                ("sasrec", {"d": 16, "katman": 1, "batch": 64, "device": "cpu"}),
                ("bert4rec", {"d": 16, "katman": 1, "batch": 64, "device": "cpu"}),
                ("srgnn", {"d": 16, "batch": 256, "device": "cpu"}),
                ("funksvd", {"d": 8, "device": "cpu"}),
                ("itemknn", {"k": 10}),
                ("als", {"factors": 8, "iterations": 2, "num_threads": 1})]


def _model(ad, cfg, v):
    if ad == "als":
        pytest.importorskip("implicit")
    pytest.importorskip("torch")
    m = importlib.import_module(f"hm_model.{ad}").model_kur(v, cfg, 42)
    m.fit_epoch(1)
    return m


@pytest.mark.parametrize("ad,cfg", S2_MODELLERI)
def test_s2_modelleri_cold_puanlar_sicaklari_degistirmez(ad, cfg):
    v = _veri()
    m = _model(ad, cfg, v)
    # S2'nin doldurduğu ürünler: hiç satılmamışlar; LightGCN-dikkat zamansalda eğitimin görmediği son haftanın
    # ürünleri de (DEGISIKLIKLER_v1.8 §15)
    is_cold = np.asarray(getattr(m, "id_egitilmedi", None) if hasattr(m, "id_egitilmedi")
                         else m.is_cold if hasattr(m, "is_cold") else m.D.is_cold)
    cold, warm = np.flatnonzero(is_cold), np.flatnonzero(~is_cold)
    assert cold.size >= 30                                           # son 30 ürün hiç satılmadı
    cu = np.arange(40)
    s_w = m.score_batch(cu, warm)                                    # yalnız sıcaklar: S2 kurulmaz
    s_t = m.score_batch(cu, np.r_[warm, cold])                       # tam havuz gibi: cold'lar S2 ile
    assert np.all(np.isfinite(s_t)) and np.all(s_t[:, warm.size:] > -1e8)
    assert np.allclose(s_t[:, :warm.size], s_w, atol=1e-5)           # sıcak ürünlerin skoru değişmez (T1 aynı)
    assert np.unique(np.round(s_t[:, warm.size:], 6)).size > 1        # cold'lar ayırt edilir
    c, komsu, _w = m.s2.komsu_agirlik()                              # K40: komşular eğitim sıcaklarından
    assert np.array_equal(c, cold) and not is_cold[komsu].any()
    F = S2.ozellik_matrisi(v.item_static, v.n_items)
    assert np.array_equal(komsu, S2.komsular(F, is_cold)[1])          # yalnızca item_static + eğitim sıcakları


@pytest.mark.parametrize("ad,cfg", [S2_MODELLERI[0], S2_MODELLERI[2], S2_MODELLERI[5], S2_MODELLERI[6]])
def test_s2_ayni_seed_birebir_ve_durum_yuklenince_yenilenir(ad, cfg):
    v = _veri()
    a, b = _model(ad, cfg, v), _model(ad, cfg, v)
    it = np.arange(v.n_items)
    assert np.array_equal(a.score_batch(np.arange(20), it), b.score_batch(np.arange(20), it))
    st0 = a.get_state()
    once = a.score_batch(np.arange(20), it)
    a.fit_epoch(2)
    a.set_state(st0)                                                 # en iyi epoch'a dönüş: S2 önbelleği yenilenmeli
    assert np.allclose(a.score_batch(np.arange(20), it), once, atol=1e-6)


def test_cold_support_kaydi():
    from hm_model import optuna_ayar as O
    for ad in ("als", "funksvd", "itemknn", "lightfm_dikkat_id", "lightgcn_dikkat", "sasrec", "bert4rec", "srgnn"):
        assert O.COLD[ad] == "S2", ad
    for ad in ("lightfm_dikkat_hibrit", "mlp_dikkat", "graphsage_dikkat", "two_tower_featid", "two_tower_feat"):
        assert O.COLD[ad] == "S1", ad


# ---------------- T2 (sahte paket; puanlayıcı paketin kendi kopyası) ----------------
@pytest.fixture
def sahte_paket(tmp_path, monkeypatch):
    for ad in ("rec_eval_hm", "topk_helper_hm", "score_predictions_hm"):
        monkeypatch.delitem(sys.modules, ad, raising=False)          # test sonunda eski modüller geri gelir
    monkeypatch.setattr(sys, "path", list(sys.path))

    def kur(sample_id="hm-v1-smoke"):
        pkg = tmp_path / sample_id
        (pkg / "val").mkdir(parents=True)
        for f in ("rec_eval_hm.py", "topk_helper_hm.py", "score_predictions_hm.py"):
            shutil.copy(KOK / f, pkg / f)
        sha = hashlib.sha256((pkg / "score_predictions_hm.py").read_bytes()).hexdigest()
        (pkg / "config_hm_v1.json").write_text(json.dumps(
            {"data_version": "t", "package": {"scorer_sha256": sha, "sample_id": sample_id}}))
        (pkg / "SHA256SUMS").write_text("")
        pl.DataFrame({"customer_id": ["a", "b", "c"], "cust_idx": [0, 1, 2]}).write_parquet(pkg / "customer_index.parquet")
        g = date(2020, 9, 1)
        pl.DataFrame({"cust_idx": [0, 0, 1, 2], "item_idx": [1, 2, 2, 4], "date": [g] * 4}) \
            .write_parquet(pkg / "val" / "blocks_train.parquet")
        pl.DataFrame({"cust_idx": [0, 0, 1, 2], "item_idx": [5, 100000, 100001, 3], "tdate": [date(2020, 9, 10)] * 4,
                      "is_repeat": [False] * 4, "is_cold": [False, True, True, False],
                      "in_last_basket": [False] * 4}).write_parquet(pkg / "val" / "targets.parquet")
        n = 105_542
        pl.DataFrame({"item_idx": np.arange(n), "is_warm": np.arange(n) < 10}).write_parquet(pkg / "val" / "item_dyn.parquet")
        return pkg
    return kur


def _liste(ilk):
    """ilk: başa konacak ürünler; kalan sıralar 30000+ cold dolgu."""
    return list(ilk) + [30000 + j for j in range(20 - len(ilk))]


def _yaz_kosu(kok, model, seed, listeler, destek):
    d = kok / "hm-v1-smoke" / model / "val" / "baz"
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"cust_idx": c, "task": t, "rank": r + 1, "item_idx": it, "score": float(20 - r)}
            for t in ("next_distinct", "new_item") for c, lst in listeler.items() for r, it in enumerate(lst)]
    pl.DataFrame(rows).write_parquet(d / f"predictions_top20_full_seed{seed}.parquet")
    (d / f"params_seed{seed}.json").write_text(json.dumps({"cold_support": destek}))


def test_t2_alt_sinir_elle_hesap(sahte_paket, tmp_path):
    from hm_model import cold_t2 as T
    pkg = sahte_paket()
    kok = tmp_path / "results"
    l42 = {0: _liste([100000, 6, 7]), 1: _liste([6, 7, 100001]), 2: _liste([3, 6])}
    l43 = {0: _liste([100000, 6, 7]), 1: _liste([100001, 6, 7]), 2: _liste([3, 6])}
    _yaz_kosu(kok, "m_s2", 42, l42, "S2")
    _yaz_kosu(kok, "m_s2", 43, l43, "S2")
    _yaz_kosu(kok, "m_yok", 42, {c: _liste([6, 7, 8]) for c in range(3)}, "none")
    t = T.t2_tablosu(str(pkg), str(kok), ["val"], ["m_s2", "m_yok"], varyant="baz")
    a = t.filter((pl.col("model") == "m_s2") & (pl.col("gorev") == "next_distinct")).row(0, named=True)
    # sorgular: müşteri 0 (cold hedef 100000) ve 1 (100001); müşteri 2'nin cold hedefi yok
    assert a["n_sorgu"] == 2 and a["n_cold_targets"] == 2 and a["az_hedef"] and a["coverage_served"] == 1.0
    # seed 42: m0 NDCG 1, m1 1/log2(4) = 0,5; seed 43: ikisi de 1 -> müşteri ortalaması (1 + 0,75) / 2
    assert a["ndcg@10_all_queries"] == pytest.approx(0.875) and a["recall@20_all_queries"] == pytest.approx(1.0)
    assert a["ndcg@10_served_only"] == pytest.approx(0.875)
    # cold payı: her listede 18 cold (dolgular, varsa cold hedef), top-10'da 8 (bütün sorgular, iki seed aynı)
    assert a["cold_pay_top20"] == pytest.approx((18 + 18 + 18) / 60) and a["cold_pay_top10"] == pytest.approx(24 / 30)
    b = t.filter((pl.col("model") == "m_yok") & (pl.col("gorev") == "new_item")).row(0, named=True)
    assert b["coverage_served"] == 0.0 and b["ndcg@10_all_queries"] == 0.0 and b["ndcg@10_served_only"] is None


def test_t2_2019_paketi_dur(sahte_paket, tmp_path):
    from hm_model import cold_t2 as T
    pkg = sahte_paket("hm-v1-2019")
    with pytest.raises(SystemExit, match="2019"):
        T.t2_tablosu(str(pkg), str(tmp_path), ["val"], ["x"], varyant="baz")
