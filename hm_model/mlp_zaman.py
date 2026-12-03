"""MLP-zaman: zaman ağırlıklı MLP (Ekip kararları madde 11; danışmanın "zamanı kullanın" isteği).

`hm_model/mlp.py` aynen kullanılır (aynı ürün temsili, MLP skoru, BPR, dropout, deterministik algoritmalar). Tek
fark, her epoch'ta eğitime giren (müşteri, ürün) çiftlerinin seçimi:
- tau = None: çiftler eskisi gibi karıştırılır (`rng.permutation`); model `mlp.py` ile birebir aynıdır.
- tau = τ gün: her çiftin ağırlığı w = exp(-yaş_gün / τ), yaş_gün = çiftin eğitimdeki EN SON alışverişinden kesime
  gün (ALS ile aynı tanım, madde 3). Epoch başına çift sayısı kadar çift, ağırlıkla orantılı olasılıkla (iadeli)
  çekilir.
τ Optuna'da {7, 14, 28, 56, yok} içinden aranır; baz τ = yok (deneme 0-1 = zamansız model).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl

from hm_model import mlp as _A

ANA_DOSYA_SHA256 = "bdce5919e50e48f953576f557b5d45bd2a01a7a88f4b173fb041a24e20e1601e"
if hashlib.sha256(Path(_A.__file__).read_bytes()).hexdigest() != ANA_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/mlp.py değişmiş; mlp_zaman bu sürüme göre yazıldı (madde 11)")

TAU_ALANI = [7.0, 14.0, 28.0, 56.0, None]
BAZ = {**_A.BAZ, "tau": None}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}}
ARAMA_ALANI = {**_A.ARAMA_ALANI, "tau": ("kat", TAU_ALANI)}
ayar_coz = _A.ayar_coz


def zaman_agirligi(veri, u: np.ndarray, i: np.ndarray, tau) -> np.ndarray | None:
    """(u, i) sırasındaki çiftler için exp(-yaş/τ); τ yoksa None."""
    if tau is None:
        return None
    yas = (veri.train.group_by(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))
           .agg(pl.col("day_idx").min().alias("yas")).sort("cust_idx", "item_idx"))
    if not (np.array_equal(yas["cust_idx"].to_numpy(), u) and np.array_equal(yas["item_idx"].to_numpy(), i)):
        raise AssertionError("DUR: yaş tablosu çift sırasıyla eşleşmiyor")
    w = np.exp(-yas["yas"].to_numpy().astype(np.float64) / float(tau))
    return w / w.sum()


class MLPZaman(_A.MLP):
    def __init__(self, veri, config: dict, seed: int):
        super().__init__(veri, {**BAZ, **config}, seed)
        self.w = zaman_agirligi(veri, self.u, self.i, self.c["tau"])

    def _sira(self) -> np.ndarray:
        n = self.u.size
        return self.rng.permutation(n) if self.w is None else self.rng.choice(n, size=n, replace=True, p=self.w)

    def fit_epoch(self, epoch: int) -> float:
        self._item_cache = None
        self.modules.train()
        order = self._sira()
        tot, nb = 0.0, 0
        for s in range(0, order.size, self.c["batch"]):
            k = order[s:s + self.c["batch"]]
            loss, reg = self._bpr(self.u[k], self.i[k], self._negatives(self.u[k]), train=True)
            self.opt.zero_grad()
            (loss + self.c["l2"] * reg).backward()
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        self.modules.eval()
        return tot / max(nb, 1)


def model_kur(veri, config, seed):
    return MLPZaman(veri, config, seed)
