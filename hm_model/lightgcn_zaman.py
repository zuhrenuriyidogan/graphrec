"""LightGCN-zaman: zaman bilgili LightGCN (Ekip kararları madde 11, kural belgesi K55-K56; danışmanın isteği).

`hm_model/lightgcn.py` aynen kullanılır (aynı graf, yayılım, BPR, negatif örnekleme). Üstüne iki zaman bileşeni (mevsim yok, aşağıda):
1. Yakın dönem ağırlığı (`tau`): her epoch'ta BPR'a giren (müşteri, ürün) çiftleri w = exp(-yaş_gün / τ) ile
   orantılı olasılıkla (iadeli) çekilir; yaş_gün = çiftin eğitimdeki EN SON alışverişinden kesime gün (ALS ile aynı,
   madde 3). tau = None: çiftler eskisi gibi karıştırılır.
2. Pooled readout (`readout` = "havuz"): LightGCN'de müşteri vektörü zaten komşu ürünlerin (normalize) ortalamasıdır;
   readout açıkken bu ortalama son alışverişlere ağırlık verir: komşuluk kenarı w = exp(-yaş_gün/τ),
   Â = D^-1/2 W D^-1/2 (D = ağırlıklı derece). τ = yok iken kenarlar eşit (ana modelin grafı).
Mevsim terimi yok (ürün özelliği yok). Baz (K56 d, v1.5): tau 14, readout "havuz"; sonuç her zaman zamanlıdır.
Optuna yalnızca tau {7, 14, 28, 56} değerini arar, readout her zaman açıktır. Bileşenler kapalıyken (yalnızca birim
testinde) model `lightgcn.py` ile birebir aynıdır.
Yaş, ağırlık ve ağırlıklı sıra ortak `hm_model/zaman.py`'den gelir (LightFM-zaman, MLP-zaman ile aynı tanım).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from hm_model import lightgcn as _A
from hm_model import zaman as Z

ANA_DOSYA_SHA256 = "7f147ec58c2ebffb250c90299cc2842aa4c3d6fc73b4b9d9e5faca345e323996"
ZAMAN_DOSYA_SHA256 = "a8b518a6926b60710e37d6802c2a47f229ab51dd3e98ae172408c563ec1fed48"
if hashlib.sha256(Path(_A.__file__).read_bytes()).hexdigest() != ANA_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/lightgcn.py değişmiş; lightgcn_zaman bu sürüme göre yazıldı (madde 11)")
if hashlib.sha256(Path(Z.__file__).read_bytes()).hexdigest() != ZAMAN_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/zaman.py değişmiş; ZAMAN_DOSYA_SHA256'yı güncelleyin (madde 11)")

TAU_ALANI, READOUT_ALANI = Z.TAU_ALANI, Z.READOUT_ALANI
zaman_agirligi = Z.zaman_agirligi
BAZ = {**_A.BAZ, "tau": Z.BAZ_ZAMAN["tau"], "readout": Z.BAZ_ZAMAN["readout"]}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}}
ARAMA_ALANI = {**_A.ARAMA_ALANI, "tau": ("kat", TAU_ALANI)}


class LightGCNZaman(Z.AgirlikliSira, _A.LightGCN):
    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        Z.secenek_kontrolu(c, mevsim=False)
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
