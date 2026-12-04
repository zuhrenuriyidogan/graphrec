"""LightFM-zaman: zaman bilgili LightFM (Ekip kararları madde 11, kural belgesi K55-K56; danışmanın "zamanı
kullanın" isteği).

`hm_model/lightfm.py` aynen kullanılır (kip hibrit / id, aynı ürün temsili, BPR, aynı negatif örnekleme). Üstüne iki
zaman sinyali eklenir; ikisi de yalnızca eğitim döneminden (`veri.train`, date < cut) ve sorgu anında bilinen takvim
tarihinden gelir (K14, K26, K27, K55):
1. Yakın dönem ağırlığı (`tau`, bütün zaman modellerinde): her epoch'ta eğitime giren (müşteri, ürün) çiftleri.
   - tau = None: çiftler eskisi gibi karıştırılır (`rng.permutation`).
   - tau = τ gün: her çiftin ağırlığı w = exp(-yaş_gün / τ), yaş_gün = çiftin eğitimdeki EN SON alışverişinden kesime
     gün (`day_idx`'in en küçüğü; ALS ile aynı tanım, madde 3). Epoch başına çift sayısı kadar çift, ağırlıkla
     orantılı olasılıkla (iadeli) çekilir: yakın dönem alışverişleri eğitimde daha sık görülür.
2. Mevsim (`mevsim`, yalnızca ürün özelliği kullanan modellerde: LightFM hibrit, MLP): mevsim = "ay" iken skora
   s(ürün, ay) = <A[ay], f(ürün)> + Σ_k B_k[ay, özellik_k(ürün)] eklenir. f(ürün) = ürünün özellik gömmelerinin
   toplamı (kimlik hariç), A[ay] ayın vektörü, B_k ay × özellik sapması (ör. Aralık × örgü kazak). Eğitimde ay =
   çiftin son alışveriş tarihinin ayı (pozitif ve negatif aynı ay bağlamıyla karşılaştırılır); tahminde ay = hedef
   haftasının ortası (cut + 3 gün). Takvim tarihi sorgu anında bilinir, hedef haftasının işlemlerinden gelmez.
   id kipinde ürün özelliği olmadığı için mevsim terimi tanımsızdır: id kipi (madde 6, hibritin seçimini kullanır)
   mevsim'i yok sayar, yalnızca tau'yu alır.
Baz: tau = None, mevsim = "yok" (deneme 0-1 = zamansız model); bu ayarda model `lightfm.py` ile birebir aynıdır
(testli). Optuna tau {7, 14, 28, 56, yok} ve mevsim {yok, ay} içinden arar: zamanın katkısını K32/K33 ölçer.
Ana dosya değişirse koşular başka kodla yapılmış olur: aşağıdaki sha256 kontrolü bunu durdurur.
"""

from __future__ import annotations

import hashlib
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hm_model import lightfm as _A

ANA_DOSYA_SHA256 = "f85b92eca24db7f3e44edeaefddaf988eeab5c424f40f282740fd954d041683b"
if hashlib.sha256(Path(_A.__file__).read_bytes()).hexdigest() != ANA_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/lightfm.py değişmiş; lightfm_zaman bu sürüme göre yazıldı (madde 11)")

TAU_ALANI = [7.0, 14.0, 28.0, 56.0, None]
MEVSIM_ALANI = ["yok", "ay"]
HEDEF_ORTA_GUN = 3          # hedef haftası [cut, cut+6]; tahmin ayı = cut + 3 günün ayı
BAZ = {**_A.BAZ, "tau": None, "mevsim": "yok"}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}}
ARAMA_ALANI = {**_A.ARAMA_ALANI, "tau": ("kat", TAU_ALANI), "mevsim": ("kat", MEVSIM_ALANI)}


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


def cift_aylari(veri, u: np.ndarray, i: np.ndarray) -> np.ndarray:
    """(u, i) sırasındaki çiftlerin eğitimdeki son alışveriş ayı (0..11)."""
    son = (veri.train.group_by(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))
           .agg(pl.col("date").max().alias("son")).sort("cust_idx", "item_idx"))
    if not (np.array_equal(son["cust_idx"].to_numpy(), u) and np.array_equal(son["item_idx"].to_numpy(), i)):
        raise AssertionError("DUR: ay tablosu çift sırasıyla eşleşmiyor")
    if (son["son"] >= veri.cut).any():
        raise AssertionError("DUR (K26): kesimden sonra tarihli eğitim çifti")
    return son["son"].dt.month().to_numpy().astype(np.int64) - 1


def hedef_ayi(cut) -> int:
    """Tahmin ayı (0..11): hedef haftasının ortası. Yalnızca kesim tarihinden (K27, K55)."""
    return (cut + timedelta(days=HEDEF_ORTA_GUN)).month - 1


class LightFMZaman(_A.LightFM):
    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        if c["mevsim"] not in MEVSIM_ALANI:
            raise ValueError(f"mevsim {MEVSIM_ALANI} içinden olmalı")
        super().__init__(veri, c, seed)
        self.w = zaman_agirligi(veri, self.u, self.i, self.c["tau"])
        self.mevsim = self.c["mevsim"] == "ay" and self.hibrit      # id kipinde özellik yok: mevsim yok sayılır
        if self.mevsim:                                               # ana modelin parametrelerinden SONRA kurulur
            self.ay = cift_aylari(veri, self.u, self.i)
            self.hedef_ay = hedef_ayi(veri.cut)
            self.n_k = [int(self.feats[:, k].max()) + 1 for k in range(len(_A.OZELLIKLER))]
            d, std = self.c["d"], self.c["init_std"]

            def emb(n, dim):
                e = torch.nn.Embedding(n, dim).to(self.device)
                torch.nn.init.normal_(e.weight, std=std)
                return e

            self.ay_vec = emb(12, d)                                              # A[ay]
            self.ay_b = torch.nn.ModuleList([emb(12 * n, 1) for n in self.n_k])   # B_k[ay, özellik]
            self.modules = torch.nn.ModuleList(list(self.modules) + [self.ay_vec, self.ay_b])
            self.opt = torch.optim.Adam(self.modules.parameters(), lr=self.c["lr"])

    def _sira(self) -> np.ndarray:
        n = self.u.size
        return self.rng.permutation(n) if self.w is None else self.rng.choice(n, size=n, replace=True, p=self.w)

    def _mevsim(self, items: torch.Tensor, ay: torch.Tensor) -> torch.Tensor:
        """s(ürün, ay) = <A[ay], özellik toplamı> + Σ_k B_k[ay, özellik_k]. ay: (B,) ya da skaler tensör."""
        f = self.feats[items]
        fv = sum(self.feat[k](f[:, k]) for k in range(len(_A.OZELLIKLER)))
        a = self.ay_vec(ay)
        s = (fv * a).sum(-1) if a.dim() == 2 else fv @ a
        for k, n in enumerate(self.n_k):
            s = s + self.ay_b[k](ay * n + f[:, k]).squeeze(-1)
        return s

    def _bpr_k(self, k: np.ndarray, train: bool):
        """k: çift indisleri. Mevsim kapalıyken ana modelin _bpr'ı (birebir aynı)."""
        u, p, n = self.u[k], self.i[k], self._negatives(self.u[k])
        if not self.mevsim:
            return self._bpr(u, p, n, train=train)
        tu = torch.as_tensor(u, device=self.device)
        tp = torch.as_tensor(p, device=self.device)
        tn = torch.as_tensor(n, device=self.device)
        eu = self.user(tu)
        vp, bp = self._item(tp, self._keep(p, train))
        vn, bn = self._item(tn, self._keep(n, train))
        ay = torch.as_tensor(self.ay[k], device=self.device)
        x = (eu * vp).sum(1) + bp - (eu * vn).sum(1) - bn + self._mevsim(tp, ay) - self._mevsim(tn, ay)
        loss = torch.nn.functional.softplus(-x).mean()
        reg = (eu.pow(2).sum() + vp.pow(2).sum() + vn.pow(2).sum() + self.ay_vec(ay).pow(2).sum()) / (2 * len(u))
        return loss, reg

    def initial_loss(self) -> float:
        with torch.no_grad():
            k = self.rng.choice(self.u.size, min(self.c["batch"], self.u.size), replace=False)
            loss, _ = self._bpr_k(k, train=False)
        return float(loss)

    def fit_epoch(self, epoch: int) -> float:
        self._item_cache = None
        order = self._sira()
        tot, nb = 0.0, 0
        for s in range(0, order.size, self.c["batch"]):
            loss, reg = self._bpr_k(order[s:s + self.c["batch"]], train=True)
            self.opt.zero_grad()
            (loss + self.c["l2"] * reg).backward()
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        return tot / max(nb, 1)

    def _all_items(self):
        if self._item_cache is None and self.mevsim:
            with torch.no_grad():
                all_i = np.arange(self.n_i)
                ti = torch.as_tensor(all_i, device=self.device)
                v, b = self._item(ti, self._keep(all_i, False))
                self._item_cache = (v, b + self._mevsim(ti, torch.tensor(self.hedef_ay, device=self.device)))
        return super()._all_items()


def model_kur(veri, config, seed):
    return LightFMZaman(veri, config, seed)
