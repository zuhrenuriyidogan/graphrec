"""LightGCN-zaman: zaman ağırlıklı LightGCN (Ekip kararları madde 11; danışmanın "zamanı kullanın" isteği).

`hm_model/lightgcn.py` aynen kullanılır (aynı graf ve normalize komşuluk, aynı yayılım, BPR, aynı negatif
örnekleme). Tek fark, her epoch'ta BPR'a giren (müşteri, ürün) çiftlerinin seçimi:
- tau = None: çiftler eskisi gibi karıştırılır (`rng.permutation`); model `lightgcn.py` ile birebir aynıdır.
- tau = τ gün: her çiftin ağırlığı w = exp(-yaş_gün / τ), yaş_gün = çiftin eğitimdeki EN SON alışverişinden kesime
  gün (ALS ile aynı tanım, madde 3). Epoch başına çift sayısı kadar çift, ağırlıkla orantılı olasılıkla (iadeli)
  çekilir. Graf (komşuluk) değişmez: bütün eğitim çiftleri yayılımda kalır.
τ Optuna'da {7, 14, 28, 56, yok} içinden aranır; baz τ = yok (deneme 0-1 = zamansız model).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl

from hm_model import lightgcn as _A

ANA_DOSYA_SHA256 = "7f147ec58c2ebffb250c90299cc2842aa4c3d6fc73b4b9d9e5faca345e323996"
if hashlib.sha256(Path(_A.__file__).read_bytes()).hexdigest() != ANA_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/lightgcn.py değişmiş; lightgcn_zaman bu sürüme göre yazıldı (madde 11)")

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


class LightGCNZaman(_A.LightGCN):
    def __init__(self, veri, config: dict, seed: int):
        super().__init__(veri, {**BAZ, **config}, seed)
        self.w = zaman_agirligi(veri, self.u, self.i, self.c["tau"])

    def _sira(self) -> np.ndarray:
        n = self.u.size
        return self.rng.permutation(n) if self.w is None else self.rng.choice(n, size=n, replace=True, p=self.w)

    def fit_epoch(self, epoch: int) -> float:
        self._final = None
        order = self._sira()
        bs, tot, nb = self.c["batch"], 0.0, 0
        for s in range(0, order.size, bs):
            k = order[s:s + bs]
            loss, reg = self._bpr(self._propagate(), self.u[k], self.i[k], self._negatives(self.u[k]))
            self.opt.zero_grad()
            (loss + self.c["l2"] * reg).backward()
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        return tot / max(nb, 1)


def model_kur(veri, config, seed):
    return LightGCNZaman(veri, config, seed)
