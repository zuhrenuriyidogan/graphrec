"""Model şablonunun doğrulama kapıları (gerçek hm-v1-smoke paketiyle; paket yoksa atlanır).

Kapı 1: popülerlik modeli R1/R2 referanslarını (refs_val.csv) birebir üretir.
Kapı 4: bilinçli hatalı modeller durdurulur (K6 test penceresi, K25 epoch 0, K27 gelecek sızıntısı,
        NaN / yanlış şekil); erken durdurma en iyi epoch'u geri yükler (K21).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hm_model import sablon as S

SMOKE = Path(os.environ.get("HM_SMOKE_PKG", Path.home() / "hm_data/packages/hm-v1-smoke"))
pytestmark = pytest.mark.skipif(not (SMOKE / "SHA256SUMS").exists(), reason="hm-v1-smoke paketi yok")
METRICS = ["recall@5", "recall@10", "recall@20", "ndcg@5", "ndcg@10", "ndcg@20", "hitrate@10", "mrr@10"]


def _kos(model_kur, tmp_path, config=None, **kw):
    return S.kos(model_kur, model_adi="t", varyant="t", config=config or {}, paket=str(SMOKE),
                 pencere=kw.pop("pencere", "val"), cikti=str(tmp_path), **kw)


@pytest.mark.parametrize("ref,kolon", [("R1", "n_train"), ("R2", "n_last14")])
def test_kapi1_populerlik_referanslari_birebir(tmp_path, ref, kolon):
    r = _kos(S.PopulerlikModeli, tmp_path, {"kolon": kolon})
    got = pl.concat([x["summary"] for x in r["results"].values()])
    exp = pl.read_csv(SMOKE / "refs/refs_val.csv").filter(pl.col("ref") == ref)
    j = got.join(exp, on=["task", "scope"], suffix="_ref")
    assert j.height == 4 and (j["n"] == j["n_ref"]).all()
    assert max(float((j[m] - j[m + "_ref"]).abs().max()) for m in METRICS) <= 1e-12


def test_kos_dosyalari_yazar(tmp_path):
    r = _kos(S.PopulerlikModeli, tmp_path)
    names = {p.name for p in r["out"].iterdir()}
    for f in ["summary_seed42.csv", "per_user_metrics_seed42.parquet", "predictions_top20_warm_seed42.parquet",
              "predictions_top20_full_seed42.parquet", "groups_seed42.csv", "popbias_seed42.csv",
              "curve_seed42.csv", "params_seed42.json", "run_manifest_seed42.json", "best_seed42.pkl"]:
        assert f in names, f
    pb = pl.read_csv(r["out"] / "popbias_seed42.csv")
    shares = pb.select([f"bucket{b}_share" for b in range(1, 6)]).sum_horizontal()
    assert ((shares - 1).abs() < 1e-9).all()


def test_k6_test_penceresi_onaysiz_calismaz(tmp_path):
    with pytest.raises(PermissionError):
        _kos(S.PopulerlikModeli, tmp_path, pencere="test")


class _Sizdiran(S.PopulerlikModeli):
    """Hedef haftasını diskten (targets.parquet) okuyan hatalı model."""
    def __init__(self, veri, config, seed):
        super().__init__(veri, config, seed)
        assert veri.wd is None  # şablon hedefleri modele vermez
        self.t = pl.read_parquet(veri.pkg / veri.window / "targets.parquet")

    def score_batch(self, cust_idx, item_idx):
        s = np.array(super().score_batch(cust_idx, item_idx), dtype=float)
        pos = {int(x): j for j, x in enumerate(item_idx)}
        row = {int(c): r for r, c in enumerate(cust_idx)}
        for c, i in self.t.filter(pl.col("cust_idx").is_in(list(row))).select("cust_idx", "item_idx").iter_rows():
            if int(i) in pos:
                s[row[int(c)], pos[int(i)]] += 1e9
        return s


def test_k27_durust_model_gecer_sizdiran_yakalanir():
    assert S.sorgu_ani_testi(S.PopulerlikModeli, {}, str(SMOKE)) is True
    assert S.sorgu_ani_testi(_Sizdiran, {}, str(SMOKE)) is False


class _EpochModel(S.PopulerlikModeli):
    """epoch 1-3: R2 popülerliği; sonrası rastgele -> en iyi epoch 1..3, patience ile durur."""
    epoch_based = True
    loss_type = "bpr"

    def __init__(self, veri, config, seed):
        super().__init__(veri, config, seed)
        self.pop = self.score.copy()
        self.rng = np.random.default_rng(seed)
        self.score = self.rng.random(self.pop.size)
        self.l0 = config.get("l0", float(np.log(2)))

    def initial_loss(self):
        return self.l0

    def fit_epoch(self, epoch):
        self.score = self.pop.copy() if epoch <= 3 else self.rng.random(self.pop.size)
        return 0.5

    def get_state(self):
        return self.score.copy()

    def set_state(self, state):
        self.score = state.copy()


def test_k21_erken_durdurma_en_iyi_epochu_geri_yukler(tmp_path):
    r = _kos(_EpochModel, tmp_path)
    p = r["params"]
    assert p["stopped_by"] == "patience" and 1 <= p["best_epoch"] <= 3
    t1 = r["results"]["warm"]["summary"].filter(pl.col("task") == "next_distinct")["ndcg@10"][0]
    ref = pl.read_csv(SMOKE / "refs/refs_val.csv").filter(
        (pl.col("ref") == "R2") & (pl.col("task") == "next_distinct") & (pl.col("scope") == "T1"))["ndcg@10"][0]
    assert abs(t1 - ref) <= 1e-12  # geri yüklenen ağırlık = popülerlik


def test_k25_yanlis_ilk_kayip_durdurur(tmp_path):
    with pytest.raises(AssertionError, match="K25"):
        _kos(_EpochModel, tmp_path, {"l0": 2.0})


class _Bozuk(S.PopulerlikModeli):
    def __init__(self, veri, config, seed):
        super().__init__(veri, config, seed)
        self.mode = config["mode"]

    def score_batch(self, cust_idx, item_idx):
        if self.mode == "nan":
            return np.full((len(cust_idx), len(item_idx)), np.nan)
        return np.zeros((len(cust_idx), len(item_idx) - 1))


@pytest.mark.parametrize("mode", ["nan", "shape"])
def test_bozuk_skor_durdurur(tmp_path, mode):
    with pytest.raises(ValueError):
        _kos(_Bozuk, tmp_path, {"mode": mode})


# ---------------- test kipi (K6, K35, K36) ----------------
def test_test_kipi_sabit_epoch_zorunlu(tmp_path):
    with pytest.raises(ValueError, match="sabit_epoch"):
        _kos(_EpochModel, tmp_path, pencere="test", test_onay=True)


def test_test_kipi_degerlendirme_yok_son_epoch_puanlanir(tmp_path):
    r = _kos(_EpochModel, tmp_path, pencere="test", test_onay=True, sabit_epoch=5)
    p = r["params"]
    assert p["stopped_by"] == "fixed_epochs" and p["best_epoch"] == 5 and p["val_sample"] is None
    curve = pl.read_csv(r["out"] / "curve_seed42.csv")
    assert curve["epoch"].to_list() == [1, 2, 3, 4, 5] and "ndcg@10" not in curve.columns


def test_test_kipi_epochsuz_model(tmp_path):
    r = _kos(S.PopulerlikModeli, tmp_path, pencere="test", test_onay=True)
    assert r["params"]["stopped_by"] == "single_fit"


# ---------------- K27: diğer sızıntı yolları ----------------
class _SonrakiPencereOkuyan(S.PopulerlikModeli):
    """val koşusunda test/blocks_train'i (val haftasını içerir) okuyup val haftasında satılanları öne alır."""
    def __init__(self, veri, config, seed):
        super().__init__(veri, config, seed)
        b = pl.read_parquet(veri.pkg / "test" / "blocks_train.parquet")
        hafta = b.filter(pl.col("date") >= veri.cut)["item_idx"].to_numpy()
        self.score[np.unique(hafta)] += 1e9


class _OlaylardanOkuyan(S.PopulerlikModeli):
    """events.parquet'ten kesim sonrasını okur."""
    def __init__(self, veri, config, seed):
        super().__init__(veri, config, seed)
        ev = pl.read_parquet(veri.pkg / "events.parquet")
        self.score[np.unique(ev.filter(pl.col("date") >= veri.cut)["item_idx"].to_numpy())] += 1e9


@pytest.mark.parametrize("model", [_SonrakiPencereOkuyan, _OlaylardanOkuyan])
def test_k27_dosyadan_gelecek_okuyan_yakalanir(model):
    assert S.sorgu_ani_testi(model, {}, str(SMOKE)) is False


# ---------------- kovalar ----------------
def test_pop_kovalari_esit_satis_payi():
    rng = np.random.default_rng(0)
    n = rng.zipf(1.6, 5000).clip(0, 5000).astype(np.int64)
    n[:300] = 0
    items = pl.DataFrame({"item_idx": np.arange(5000), "n_train": n,
                          "tk": (np.arange(5000, dtype=np.uint64) * 2654435761) % 2**32})
    k = S.pop_kovalari(items)
    assert set(k.filter(pl.col("n_train") == 0)["bucket"].unique().to_list()) == {5}
    pay = k.group_by("bucket").agg(pl.col("n_train").sum()).sort("bucket")["n_train"].to_numpy() / n.sum()
    en_buyuk = n.max() / n.sum()
    assert np.all(np.abs(pay - 0.2) <= en_buyuk + 1e-9), pay      # her kova ≈ %20 satış (tek ürün payı kadar sapma)
    assert (k["bucket"].diff().drop_nulls() >= 0).all()           # popülerlik sırasıyla monoton


def test_kirilim_alisveris_gunu_sayisi(tmp_path):
    r = _kos(S.PopulerlikModeli, tmp_path)
    g = pl.read_csv(r["out"] / "groups_seed42.csv").filter(
        (pl.col("breakdown") == "hist_len") & (pl.col("task") == "next_distinct") & (pl.col("scope") == "T1"))
    n_kirilim = int(g["n"].sum())
    n_toplam = r["results"]["warm"]["summary"].filter(pl.col("task") == "next_distinct")["n"][0]
    assert n_kirilim == n_toplam   # her müşteri tam bir kovada


# ---------------- LightGCN (PyTorch varsa) ----------------
def _torch_var():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _torch_var(), reason="PyTorch yok")
def test_lightgcn_k25_ilk_kayip_ve_k27():
    from hm_model.lightgcn import LightGCN, model_kur
    pkg = S.paket_bul(str(SMOKE))
    _, _, sp, _ = S.puanlayici_yukle(pkg)
    v = S.veri_yukle(pkg, "val", sp)
    m = LightGCN(v, {"device": "cpu"}, 42)
    assert abs(m.initial_loss() - np.log(2)) <= 0.05          # K25
    kucuk = {"d": 8, "katman": 1, "batch": 65536, "device": "cpu"}
    assert S.sorgu_ani_testi(model_kur, kucuk, str(SMOKE)) is True   # K27 (deterministik, CPU)


@pytest.mark.skipif(not _torch_var(), reason="PyTorch yok")
def test_agirlik_pt_kaydedilir(tmp_path):
    import torch
    p = S.agirlik_kaydet({"w": torch.zeros(2)}, tmp_path, "_seed42")
    assert p.name == "best_seed42.pt" and torch.load(p)["w"].shape == (2,)
    assert S.agirlik_kaydet(None, tmp_path, "_seed42").name == "best_seed42.pkl"


# ---------------- cold ürünler ve ALS ----------------
@pytest.mark.skipif(not _torch_var(), reason="PyTorch yok")
def test_lightgcn_cold_urun_puanlanmaz():
    from dataclasses import replace

    from hm_model.lightgcn import COLD_SKOR, LightGCN
    pkg = S.paket_bul(str(SMOKE))
    _, _, sp, _ = S.puanlayici_yukle(pkg)
    v = S.veri_yukle(pkg, "val", sp)
    m = LightGCN(replace(v, wd=None), {"d": 8, "katman": 1, "device": "cpu"}, 42)
    cold = np.flatnonzero(m.is_cold)[:50]
    warm = m.warm_items[:50]
    s = m.score_batch(np.arange(3), np.concatenate([warm, cold]))
    assert (s[:, 50:] == COLD_SKOR).all() and (s[:, :50] > COLD_SKOR).all()
    assert set(v.item_dyn.filter(pl.col("n_train") == 0)["item_idx"].to_list()) == set(np.flatnonzero(m.is_cold).tolist())


def _implicit_var():
    try:
        import implicit  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _implicit_var(), reason="implicit yok")
def test_als_calisir_ve_k27(tmp_path):
    from hm_model import als as A
    r = _kos(A.model_kur, tmp_path, {"factors": 16, "num_threads": 1})
    assert r["params"]["stopped_by"] == "single_fit"
    assert (r["out"] / "best_seed42.pkl").exists()
    assert S.sorgu_ani_testi(A.model_kur, {"num_threads": 1, "factors": 16}, str(SMOKE)) is True


# ---------------- LightFM ----------------
@pytest.mark.skipif(not _torch_var(), reason="PyTorch yok")
@pytest.mark.parametrize("kip", ["hibrit", "id"])
def test_lightfm_k25_k27_ve_cold(kip):
    from dataclasses import replace

    from hm_model.lightfm import COLD_SKOR, LightFM, model_kur
    pkg = S.paket_bul(str(SMOKE))
    _, _, sp, _ = S.puanlayici_yukle(pkg)
    v = S.veri_yukle(pkg, "val", sp)
    m = LightFM(replace(v, wd=None), {"kip": kip, "device": "cpu"}, 42)
    assert abs(m.initial_loss() - np.log(2)) <= 0.05                    # K25
    cold = np.flatnonzero(m.is_cold)[:50]
    s = m.score_batch(np.arange(3), np.concatenate([m.warm_items[:50], cold]))
    assert np.isfinite(s).all() and (s[:, :50] > COLD_SKOR).all()
    if kip == "id":
        assert (s[:, 50:] == COLD_SKOR).all()                           # puanlanamaz (K42)
    else:
        assert (s[:, 50:] > COLD_SKOR).all()                            # S1: özelliklerle puanlanır
        before = m.score_batch(np.arange(3), cold)
        m.item_id.weight.data[cold] += 5.0                              # cold kimlik gömmesi kullanılmamalı
        m._item_cache = None
        assert np.allclose(before, m.score_batch(np.arange(3), cold))
    kucuk = {"kip": kip, "d": 8, "batch": 65536, "device": "cpu"}
    assert S.sorgu_ani_testi(model_kur, kucuk, str(SMOKE)) is True      # K27


# ---------------- MLP (NCF-tarzı) ----------------
@pytest.mark.skipif(not _torch_var(), reason="PyTorch yok")
def test_mlp_k25_k27_cold_ve_parcali_puanlama():
    from dataclasses import replace

    import torch

    from hm_model import mlp as M
    try:
        pkg = S.paket_bul(str(SMOKE))
        _, _, sp, _ = S.puanlayici_yukle(pkg)
        v = S.veri_yukle(pkg, "val", sp)
        m = M.MLP(replace(v, wd=None), {"device": "cpu"}, 42)
        assert abs(m.initial_loss() - np.log(2)) <= 0.05                    # K25
        cold = np.flatnonzero(m.is_cold)[:50]
        items = np.concatenate([m.warm_items[:50], cold])
        s = m.score_batch(np.arange(3), items)
        assert s.shape == (3, 100) and np.isfinite(s).all()                 # S1: cold ürün özelliklerle puanlanır
        before = m.score_batch(np.arange(3), cold)
        m.item_id.weight.data[cold] += 5.0                                  # cold kimlik gömmesi kullanılmamalı
        m._item_cache = None
        assert np.allclose(before, m.score_batch(np.arange(3), cold))
        eski = M.PARCA                                                      # parçalı puanlama = tek parça
        try:
            M.PARCA = 1 << 40
            tek = m.score_batch(np.arange(3), items)
        finally:
            M.PARCA = eski
        assert np.allclose(tek, m.score_batch(np.arange(3), items), atol=1e-6)
        kucuk = {"d": 8, "katmanlar": [16, 8], "batch": 65536, "device": "cpu"}
        assert S.sorgu_ani_testi(M.model_kur, kucuk, str(SMOKE)) is True    # K27
    finally:
        torch.use_deterministic_algorithms(False)                           # MLP genel ayarı diğer testlere taşmasın


# ---------------- Aşama 7 ayar tablosu (sentetik sonuç klasörleri) ----------------
def _sahte(kok, paket, model, varyant, seed, ndcg):
    d = kok / paket / model / "val" / varyant
    d.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"task": ["next_distinct", "new_item"], "scope": ["T1", "T1"], "ndcg@10": [ndcg, 0.0],
                  "recall@10": [ndcg * 2, 0.0]}).write_csv(d / f"summary_seed{seed}.csv")
    (d / f"params_seed{seed}.json").write_text('{"best_epoch": 7}')


# ---------------- kod sürümü ve gerçek cihaz (K28 ek) ----------------
@pytest.mark.skipif(not _torch_var(), reason="PyTorch yok")
def test_kod_surumu_ve_gercek_cihaz(tmp_path):
    import hashlib
    import json

    from hm_model import lightfm as F
    r = _kos(F.model_kur, tmp_path, {"kip": "id", "d": 8, "batch": 65536, "device": "cpu"}, device="cuda")
    p = r["params"]
    assert p["device"] == "cpu"                                         # bildirilen değil, modelin cihazı
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()   # noqa: E731
    assert p["code"]["template_sha256"] == sha(S.__file__)
    assert p["code"]["model_file"] == "lightfm.py" and p["code"]["model_sha256"] == sha(F.__file__)
    man = json.loads((r["out"] / "run_manifest_seed42.json").read_text())
    assert all(m["template_sha256"] == p["code"]["template_sha256"] for m in man.values())
    assert S.kod_surumu(S.PopulerlikModeli.__new__(S.PopulerlikModeli))["model_sha256"]   # şablon içi model


# ---------------- Optuna ile ayar (Ekip kararları madde 10) ----------------
def _optuna_var():
    try:
        import optuna  # noqa: F401
        return True
    except ImportError:
        return False


def _ns(kok, n):
    import argparse
    return argparse.Namespace(sonuclar=str(kok), tuning=str(kok / "tuning"), n_deneme=n, paketler=str(SMOKE.parent),
                              paket_tune="hm-v1-tune", paket_ana="hm-v1", sure_dk=90, model="als", kip=None)


@pytest.mark.skipif(not _optuna_var(), reason="optuna yok")
def test_optuna_tablo_esik_ve_k33(tmp_path):
    """Sentetik çalışma: deneme 0-1 baz (eşik), aşan deneme K33'te 3 seed ortalamasıyla seçilir ya da elenir."""
    import optuna
    from optuna.distributions import CategoricalDistribution, FloatDistribution

    from hm_model import als as A
    from hm_model import optuna_ayar as O
    dist = {k: (CategoricalDistribution(s[1]) if s[0] == "kat" else FloatDistribution(s[1], s[2], log=s[0] == "log"))
            for k, s in A.ARAMA_ALANI.items()}
    baz = O.baz_params(A)
    iyi = {**baz, "factors": 256}
    for kok, (mi, mb, beklenen) in {"gecer": (0.0200, 0.0180, 2), "elenir": (0.0185, 0.0180, 0)}.items():
        a = _ns(tmp_path / kok, 4)
        st = O.calisma(a, "als")
        for p, v in ((baz, 0.0160), (baz, 0.0160), (iyi, 0.0175), ({**baz, "tau": None}, 0.0108)):
            st.add_trial(optuna.trial.create_trial(params=p, distributions=dist, value=v))
        df, d = O.tablo(a, "als", A)
        assert d["esik"] == 0.001 and d["en_iyi"] == 2 and d["asti"] and d["secilen"] is None   # K33 bekleniyor
        for n, x in ((2, mi), (0, mb)):
            for s in (42, 43, 44):
                _sahte(tmp_path / kok, "hm-v1", "als", O.varyant_adi(n), s, x)
        df, d = O.tablo(a, "als", A)
        assert d["secilen"] == beklenen and df.filter(pl.col("selected"))["deneme"].to_list() == [beklenen]
        assert df.filter(pl.col("deneme") == 2)["validated_3seed"][0] == (beklenen == 2)


@pytest.mark.skipif(not _optuna_var(), reason="optuna yok")
def test_optuna_k33_esik_icindeki_adaylardan_en_ucuz(tmp_path):
    """K33: eşiği aşan ve en iyinin eşik içinde kalan denemelerden en kısa eğitim süreli olan K33'e gider;
    eşik dışında kalan (en iyiden 0,001'den fazla geride) aday olmaz; süre yoksa durur (K46)."""
    import optuna
    from optuna.distributions import CategoricalDistribution, FloatDistribution

    from hm_model import als as A
    from hm_model import optuna_ayar as O
    dist = {k: (CategoricalDistribution(s[1]) if s[0] == "kat" else FloatDistribution(s[1], s[2], log=s[0] == "log"))
            for k, s in A.ARAMA_ALANI.items()}
    baz = O.baz_params(A)

    def kur(kok, sureler):
        a = _ns(tmp_path / kok, 6)
        st = O.calisma(a, "als")
        denemeler = ((baz, 0.0160, 20.0), (baz, 0.0160, 20.0), ({**baz, "factors": 256}, 0.0185, sureler[0]),
                     ({**baz, "factors": 64}, 0.0178, sureler[1]), ({**baz, "alpha": 20.0}, 0.0182, sureler[2]),
                     ({**baz, "alpha": 30.0}, 0.0171, 5.0))        # 0,0171: bazı aşar, en iyiden 0,0014 geride
        for p, v, t in denemeler:
            attrs = {} if t is None else {"train_seconds": t}
            st.add_trial(optuna.trial.create_trial(params=p, distributions=dist, value=v, user_attrs=attrs))
        return a

    df, d = O.tablo(kur("ucuz", (200.0, 60.0, 90.0)), "als", A)
    assert d["asti"] and d["en_yuksek"] == 2 and d["k33_adaylar"] == [2, 3, 4] and d["en_iyi"] == 3
    assert df.filter(pl.col("exceeded"))["deneme"].to_list() == [2, 3, 4, 5]
    assert df.filter(pl.col("k33_aday"))["deneme"].to_list() == [2, 3, 4]

    with pytest.raises(SystemExit, match="train_seconds"):
        O.tablo(kur("suresiz", (200.0, None, 90.0)), "als", A)


@pytest.mark.skipif(not _optuna_var(), reason="optuna yok")
def test_optuna_oturum_siniri_sonucu_degistirmez(tmp_path, monkeypatch):
    """--en-fazla-kosu: oturum en fazla N yeni koşu yapıp normal biter; parça parça sürdürülen ayar, sınırsız
    ayarla aynı denemeleri verir ve yarım (FAIL) deneme bırakmaz. Koşu sahte: skor parametrelerden hesaplanır."""
    import json

    from optuna.trial import TrialState

    from hm_model import optuna_ayar as O

    def sahte_kos(model_kur, *, model_adi, varyant, config, paket, pencere, seed, cikti, **kw):
        d = Path(cikti) / O.sid(paket) / model_adi / pencere / varyant
        d.mkdir(parents=True, exist_ok=True)
        x = 0.01 + 1e-5 * config["factors"] + (0.002 if config.get("tau") else 0.0) + 1e-4 * config["iterations"]
        pl.DataFrame({"task": ["next_distinct", "new_item"], "scope": ["T1", "T1"], "ndcg@10": [x, 0.0],
                      "recall@10": [2 * x, 0.0]}).write_csv(d / f"summary_seed{seed}.csv")
        (d / f"params_seed{seed}.json").write_text(json.dumps({"best_epoch": 1, "train_seconds": config["factors"]}))

    monkeypatch.setattr(O.S, "kos", sahte_kos)
    ortak = ["--model", "als", "--paketler", "", "--n-deneme", "6"]
    O.main(["ayar", *ortak, "--sonuclar", str(tmp_path / "tek")])
    for _ in range(3):
        O.main(["ayar", *ortak, "--sonuclar", str(tmp_path / "parca"), "--en-fazla-kosu", "2"])
    tek = pl.read_csv(tmp_path / "tek" / "tuning" / "als_optuna.csv")
    parca = pl.read_csv(tmp_path / "parca" / "tuning" / "als_optuna.csv")
    assert parca.height == 6 and tek.select("params", "ndcg10_val").equals(parca.select("params", "ndcg10_val"))
    st = O.calisma(O.argparse.Namespace(sonuclar=str(tmp_path / "parca")), "als")
    assert all(t.state == TrialState.COMPLETE for t in st.trials)


@pytest.mark.skipif(not (_optuna_var() and SMOKE.exists()), reason="optuna ya da smoke paketi yok")
def test_optuna_als_belirlenimci_ve_devam(tmp_path):
    """Aynı seed aynı denemeleri verir; yarıda kesilip devam ettirilen çalışma kesintisizle aynıdır."""
    from hm_model import optuna_ayar as O
    pytest.importorskip("implicit")
    ortak = ["--model", "als", "--paketler", str(SMOKE.parent), "--paket-tune", SMOKE.name, "--paket-ana", SMOKE.name]
    O.main(["ayar", *ortak, "--sonuclar", str(tmp_path / "a"), "--n-deneme", "3"])
    O.main(["ayar", *ortak, "--sonuclar", str(tmp_path / "b"), "--n-deneme", "2"])
    O.main(["ayar", *ortak, "--sonuclar", str(tmp_path / "b"), "--n-deneme", "3"])
    a = pl.read_csv(tmp_path / "a" / "tuning" / "als_optuna.csv")
    b = pl.read_csv(tmp_path / "b" / "tuning" / "als_optuna.csv")
    assert a.select("params", "ndcg10_val").equals(b.select("params", "ndcg10_val"))
    assert a["ndcg10_val"][0] == a["ndcg10_val"][1]                    # baz = baz tekrarı (K32)
    cfg = __import__("json").loads((tmp_path / "a" / SMOKE.name / "als" / "val" / "optuna_002" /
                                    "params_seed42.json").read_text())["config"]
    assert cfg["ayar_yontemi"] == "optuna-v1" and cfg["optuna_deneme"] == 2


# ---------------- zaman ağırlıklı sürümler (Ekip kararları madde 11) ----------------
def _smoke_veri():
    from dataclasses import replace
    _re, _tk, sp, _ = S.puanlayici_yukle(S.paket_bul(str(SMOKE)))
    return replace(S.veri_yukle(S.paket_bul(str(SMOKE)), "val", sp), wd=None)


_KAPALI = {"tau": None, "mevsim": "yok", "readout": "yok"}   # baz zamanlı (K56 d, v1.5); testler kapalıdan başlar
_ZAMAN = [("lightfm", "lightfm_zaman", {"kip": "hibrit", "device": "cpu", **_KAPALI}),
          ("mlp", "mlp_zaman", {"device": "cpu", **_KAPALI}),
          ("lightgcn", "lightgcn_zaman", {"device": "cpu", "tau": None, "readout": "yok"})]


@pytest.mark.skipif(not _torch_var(), reason="PyTorch yok")
@pytest.mark.parametrize("ana,zaman,cfg", _ZAMAN)
def test_zaman_tau_yok_ana_modelle_birebir(ana, zaman, cfg):
    """Bileşenler kapalı: zaman sürümü ana modelle aynı K25 kaybını, epoch kayıplarını ve skorları verir (kod yalnızca
    ana modelin üstüne ekler; baz zamanlıdır, K56 d v1.5)."""
    import importlib
    A, Z = importlib.import_module(f"hm_model.{ana}"), importlib.import_module(f"hm_model.{zaman}")
    veri, cs = _smoke_veri(), np.arange(30)

    def kos(K):
        m = K.model_kur(veri, dict(cfg), 42)
        return m.initial_loss(), m.fit_epoch(1), m.fit_epoch(2), m.score_batch(cs, np.arange(veri.n_items))
    a, z = kos(A), kos(Z)
    assert a[:3] == z[:3] and np.array_equal(a[3], z[3])


@pytest.mark.skipif(not _torch_var(), reason="PyTorch yok")
@pytest.mark.parametrize("ana,zaman,cfg", _ZAMAN)
def test_zaman_agirligi_yakin_donemi_one_cikarir(ana, zaman, cfg):
    import importlib
    A, Z = importlib.import_module(f"hm_model.{ana}"), importlib.import_module(f"hm_model.{zaman}")
    mevsim = {"mevsim": "ay"} if ana in ("lightfm", "mlp") else {}                     # özellikli modellerde (K56 b)
    assert Z.ARAMA_ALANI == {**A.ARAMA_ALANI, "tau": ("kat", [7.0, 14.0, 28.0, 56.0])}  # K56 d (v1.5): yalnızca τ
    assert Z.BAZ == {**A.BAZ, "tau": 14.0, **mevsim, "readout": "havuz"}               # baz zamanlı
    veri = _smoke_veri()
    m = Z.model_kur(veri, {**cfg, "tau": 14.0}, 42)
    yas = (veri.train.group_by("cust_idx", "item_idx").agg(pl.col("day_idx").min().alias("y"))
           .sort("cust_idx", "item_idx"))["y"].to_numpy()
    assert abs(m.w.sum() - 1) < 1e-9 and np.all(np.diff(m.w[np.argsort(yas)]) <= 1e-18)   # yaş büyüdükçe ağırlık azalır
    sira = m._sira()
    assert sira.size == m.u.size and np.mean(yas[sira] <= 14) > 10 * np.mean(yas <= 14)
    assert abs(m.initial_loss() - np.log(2)) < 0.05                                        # K25 değişmez


@pytest.mark.skipif(not _torch_var(), reason="PyTorch yok")
@pytest.mark.parametrize("zaman,cfg", [("lightfm_zaman", {"kip": "hibrit", "d": 8, "batch": 65536}),
                                       ("mlp_zaman", {"d": 8, "katmanlar": [16, 8], "batch": 65536})])
def test_zaman_mevsim_k25_k27(zaman, cfg):
    """Mevsim açık (K56): K25 ilk kayıp ln 2 ve K27 sorgu anı değişmezliği (tahmin ayı yalnızca kesimden)."""
    import importlib
    Z = importlib.import_module(f"hm_model.{zaman}")
    c = {**cfg, "device": "cpu", "tau": 14.0, "mevsim": "ay"}
    m = Z.model_kur(_smoke_veri(), c, 42)
    assert m.mevsim and abs(m.initial_loss() - np.log(2)) < 0.05
    assert S.sorgu_ani_testi(Z.model_kur, c, str(SMOKE)) is True


@pytest.mark.skipif(not _torch_var(), reason="PyTorch yok")
@pytest.mark.parametrize("zaman,cfg", [("lightfm_zaman", {"kip": "hibrit", "d": 8, "batch": 65536}),
                                       ("lightfm_zaman", {"kip": "id", "d": 8, "batch": 65536}),
                                       ("mlp_zaman", {"d": 8, "katmanlar": [16, 8], "batch": 65536}),
                                       ("lightgcn_zaman", {"d": 8, "katman": 1, "batch": 65536})])
def test_zaman_readout_k25_k27(zaman, cfg):
    """Pooled readout açık (K56): K25 ilk kayıp ln 2 ve K27 sorgu anı değişmezliği (geçmiş yalnızca date < cut)."""
    import importlib
    Z = importlib.import_module(f"hm_model.{zaman}")
    c = {**cfg, "device": "cpu", "tau": 14.0, "readout": "havuz", **({"mevsim": "ay"} if "mevsim" in Z.BAZ else {})}
    m = Z.model_kur(_smoke_veri(), c, 42)
    assert abs(m.initial_loss() - np.log(2)) < 0.05
    assert S.sorgu_ani_testi(Z.model_kur, c, str(SMOKE)) is True
