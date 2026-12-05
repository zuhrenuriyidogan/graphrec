"""LightGCN-zaman: zaman bilgili LightGCN (Ekip kararları madde 11, kural belgesi K55-K56; danışmanın isteği).

`hm_model/lightgcn.py` aynen kullanılır (aynı graf, yayılım, BPR, negatif örnekleme). Üstüne iki zaman bileşeni (mevsim yok, aşağıda):
1. Yakın dönem ağırlığı (`tau`): her epoch'ta BPR'a giren (müşteri, ürün) çiftleri w = exp(-yaş_gün / τ) ile
   orantılı olasılıkla (iadeli) çekilir; yaş_gün = çiftin eğitimdeki EN SON alışverişinden kesime gün (ALS ile aynı,
   madde 3). tau = None: çiftler eskisi gibi karıştırılır.
2. Pooled readout (`readout` = "havuz"): LightGCN'de müşteri vektörü zaten komşu ürünlerin (normalize) ortalamasıdır;
   readout açıkken bu ortalama son alışverişlere ağırlık verir: komşuluk kenarı w = exp(-yaş_gün/τ),
   Â = D^-1/2 W D^-1/2 (D = ağırlıklı derece). τ = yok iken kenarlar eşit (ana modelin grafı).
Mevsim terimi yok (ürün özelliği yok). Baz: tau = None, readout = "yok" (deneme 0-1 = zamansız model); bu ayarda
model `lightgcn.py` ile birebir aynıdır (testli). Optuna tau {7, 14, 28, 56, yok} ve readout {yok, havuz} arar.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hm_model import lightgcn as _A

ANA_DOSYA_SHA256 = "7f147ec58c2ebffb250c90299cc2842aa4c3d6fc73b4b9d9e5faca345e323996"
if hashlib.sha256(Path(_A.__file__).read_bytes()).hexdigest() != ANA_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/lightgcn.py değişmiş; lightgcn_zaman bu sürüme göre yazıldı (madde 11)")

TAU_ALANI = [7.0, 14.0, 28.0, 56.0, None]
READOUT_ALANI = ["yok", "havuz"]
BAZ = {**_A.BAZ, "tau": None, "readout": "yok"}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}}
ARAMA_ALANI = {**_A.ARAMA_ALANI, "tau": ("kat", TAU_ALANI), "readout": ("kat", READOUT_ALANI)}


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
        c = {**BAZ, **config}
        if c["readout"] not in READOUT_ALANI:
            raise ValueError(f"readout {READOUT_ALANI} içinden olmalı")
        self._veri = veri                                   # _norm_adj ana modelin __init__'inde çağrılır
        super().__init__(veri, c, seed)
        del self._veri
        self.w = zaman_agirligi(veri, self.u, self.i, self.c["tau"])

    def _norm_adj(self) -> torch.Tensor:
        """readout = havuz ve τ varken pooled readout: yayılımdaki komşu ortalaması son alışverişlere ağırlık verir.
        Kenar ağırlığı w = exp(-yaş_gün/τ), Â = D^-1/2 W D^-1/2 (D = ağırlıklı derece). Aksi hâlde ana modelinki."""
        if self.c["readout"] != "havuz" or self.c["tau"] is None:
            return super()._norm_adj()
        w = zaman_agirligi(self._veri, self.u, self.i, self.c["tau"]) * self.u.size   # ölçek önemsiz (normalize)
        n = self.n_u + self.n_i
        r = np.concatenate([self.u, self.n_u + self.i])
        col = np.concatenate([self.n_u + self.i, self.u])
        wv = np.concatenate([w, w])
        deg = np.bincount(r, weights=wv, minlength=n)
        dinv = np.zeros(n)
        dinv[deg > 0] = deg[deg > 0] ** -0.5
        val = wv * dinv[r] * dinv[col]
        idx = torch.from_numpy(np.vstack([r, col]))
        return torch.sparse_coo_tensor(idx, torch.from_numpy(val).float(), (n, n)).coalesce().to_sparse_csr()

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
