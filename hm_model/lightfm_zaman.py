"""LightFM-zaman: zaman bilgili LightFM (Ekip kararları madde 11, kural belgesi K55-K56; danışmanın "zamanı
kullanın" isteği).

`hm_model/lightfm.py` aynen kullanılır (kip hibrit / id, aynı ürün temsili, BPR, aynı negatif örnekleme). Üstüne üç
zaman bileşeni eklenir; tanımları ve kodu ortak `hm_model/zaman.py`'dedir (MLP-zaman ile aynı):
1. Yakın dönem ağırlığı (`tau`): birimler exp(-yaş_gün/τ) ile orantılı olasılıkla çekilir; tau = None düz karıştırma.
2. Mevsim (`mevsim` = "ay"): skora <A[ay], özellik toplamı> + Σ_k B_k[ay, özellik_k] eklenir; eğitim birimi
   (müşteri, ürün, ay), tahminde ay = cut + 3 günün ayı. id kipinde ürün özelliği olmadığı için tanımsızdır: id kipi
   (madde 6, hibritin seçimini kullanır) mevsim'i yok sayar; tau'yu ve readout'u alır.
3. Pooled readout (`readout` = "havuz"): müşteri = kimlik + son 50 tekil ürünün exp(-yaş/τ) ağırlıklı ortalaması;
   puanlanan ürün havuzdan çıkarılır (eğitimde ve tahminde). id kipinde de tanımlıdır (kimlik gömmeleri havuzlanır).
Baz: tau = None, mevsim = "yok", readout = "yok" (deneme 0-1 = zamansız model); bu ayarda model `lightfm.py` ile
birebir aynıdır (testli). Optuna tau {7, 14, 28, 56, yok}, mevsim {yok, ay} ve readout {yok, havuz} içinden arar:
zamanın katkısını K32/K33 ölçer. Ana dosya ya da ortak zaman dosyası değişirse koşular başka kodla yapılmış olur:
aşağıdaki sha256 kontrolleri bunu durdurur (şablon koşu kaydına bu dosyanın sha256'sını yazar).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from hm_model import lightfm as _A
from hm_model import zaman as Z

ANA_DOSYA_SHA256 = "f85b92eca24db7f3e44edeaefddaf988eeab5c424f40f282740fd954d041683b"
ZAMAN_DOSYA_SHA256 = "69ee90a3bab9b4e24d899d5027155756ea6a623171a104148268c78d058c227f"
if hashlib.sha256(Path(_A.__file__).read_bytes()).hexdigest() != ANA_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/lightfm.py değişmiş; lightfm_zaman bu sürüme göre yazıldı (madde 11)")
if hashlib.sha256(Path(Z.__file__).read_bytes()).hexdigest() != ZAMAN_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/zaman.py değişmiş; ZAMAN_DOSYA_SHA256'yı güncelleyin (madde 11)")

TAU_ALANI, MEVSIM_ALANI, READOUT_ALANI, HAVUZ_L = Z.TAU_ALANI, Z.MEVSIM_ALANI, Z.READOUT_ALANI, Z.HAVUZ_L
hedef_ayi, havuz_agirligi = Z.hedef_ayi, Z.havuz_agirligi
BAZ = {**_A.BAZ, "tau": None, "mevsim": "yok", "readout": "yok"}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}}
ARAMA_ALANI = {**_A.ARAMA_ALANI, "tau": ("kat", TAU_ALANI), "mevsim": ("kat", MEVSIM_ALANI),
               "readout": ("kat", READOUT_ALANI)}


class LightFMZaman(Z.ZamanKarisimi, _A.LightFM):
    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        Z.secenek_kontrolu(c)
        super().__init__(veri, c, seed)
        self._zaman_kur(veri, mevsim_tanimli=self.hibrit)      # id kipinde özellik yok: mevsim yok sayılır

    def _cift(self, eu, v):
        return (eu * v).sum(1)

    def _all_items(self):
        if self._item_cache is None and self.mevsim:
            with torch.no_grad():
                all_i = np.arange(self.n_i)
                ti = torch.as_tensor(all_i, device=self.device)
                v, b = self._item(ti, self._keep(all_i, False))
                self._item_cache = (v, self._mevsim_onbellek(v, b, ti))
        return super()._all_items()

    def score_batch(self, cust_idx, item_idx):
        if not self.readout:
            return super().score_batch(cust_idx, item_idx)
        v, b = self._all_items()
        it = np.asarray(item_idx, dtype=np.int64)
        cu = np.asarray(cust_idx, dtype=np.int64)
        with torch.no_grad():
            e_id = self.user(torch.as_tensor(cu, device=self.device))
            ti = torch.as_tensor(it, device=self.device)
            s = (e_id + self._havuz(cu)) @ v[ti].T + b[ti][None, :]
            self._loo_duzelt(s, e_id, cu, it, lambda e, th: (e * v[th]).sum(1) + b[th])
            s = s.float().cpu().numpy()
        if not self.hibrit:
            cold = self.is_cold[it]
            if cold.any():
                s[:, cold] = _A.COLD_SKOR
        return s


def model_kur(veri, config, seed):
    return LightFMZaman(veri, config, seed)
