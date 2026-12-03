"""LightFM-zaman: zaman ağırlıklı LightFM (Ekip kararları madde 11; danışmanın "zamanı kullanın" isteği).

`hm_model/lightfm.py` aynen kullanılır (kip hibrit / id, aynı ürün temsili, BPR, aynı negatif örnekleme). Tek fark,
her epoch'ta eğitime giren (müşteri, ürün) çiftlerinin seçimi:
- tau = None: çiftler eskisi gibi karıştırılır (`rng.permutation`); model `lightfm.py` ile birebir aynıdır.
- tau = τ gün: her çiftin ağırlığı w = exp(-yaş_gün / τ), yaş_gün = çiftin eğitimdeki EN SON alışverişinden kesime
  gün (`day_idx`'in en küçüğü; ALS ile aynı tanım, madde 3). Epoch başına çift sayısı kadar çift, ağırlıkla
  orantılı olasılıkla (iadeli) çekilir: yakın dönem alışverişleri eğitimde daha sık görülür.
τ Optuna'da {7, 14, 28, 56, yok} içinden aranır; baz τ = yok (deneme 0-1 = zamansız model).
Ana dosya değişirse koşular başka kodla yapılmış olur: aşağıdaki sha256 kontrolü bunu durdurur.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl

from hm_model import lightfm as _A

ANA_DOSYA_SHA256 = "f85b92eca24db7f3e44edeaefddaf988eeab5c424f40f282740fd954d041683b"
if hashlib.sha256(Path(_A.__file__).read_bytes()).hexdigest() != ANA_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/lightfm.py değişmiş; lightfm_zaman bu sürüme göre yazıldı (madde 11)")

TAU_ALANI = [7.0, 14.0, 28.0, 56.0, None]
BAZ = {**_A.BAZ, "tau": None}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}}
ARAMA_ALANI = {**_A.ARAMA_ALANI, "tau": ("kat", TAU_ALANI)}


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


class LightFMZaman(_A.LightFM):
    def __init__(self, veri, config: dict, seed: int):
        super().__init__(veri, {**BAZ, **config}, seed)
        self.w = zaman_agirligi(veri, self.u, self.i, self.c["tau"])

    def _sira(self) -> np.ndarray:
        n = self.u.size
        return self.rng.permutation(n) if self.w is None else self.rng.choice(n, size=n, replace=True, p=self.w)

    def fit_epoch(self, epoch: int) -> float:
        self._item_cache = None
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
        return tot / max(nb, 1)


def model_kur(veri, config, seed):
    return LightFMZaman(veri, config, seed)
