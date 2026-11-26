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
