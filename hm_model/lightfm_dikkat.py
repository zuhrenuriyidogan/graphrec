"""LightFM-dikkat: LightFM (`lightfm.py`) + yakın dönem örneklemesi + mevsim + öğrenilen pooled readout.

Müşteri = kimlik gömmesi + son 50 tekil ürünün ÖĞRENİLEN ağırlıklı ortalaması (`readout.py`); zaman kodu `zaman.py`'den.
Ürün temsili, BPR ve negatif örnekleme `lightfm.py` ile aynıdır. kip: "hibrit" | "id"; id kipi hibritin seçtiği ayarı
kullanır (madde 6), ürün özelliği olmadığı için mevsim terimi yoktur. Ayarda LightFM'in alanına τ eklenir.
"""

from __future__ import annotations

import numpy as np
import torch

from hm_model import lightfm as _A
from hm_model import readout as R
from hm_model import zaman as Z

BAGIMLI = {"readout.py": "42bd683ffa3537c78027ecc9b1fb342907e98879734f3162ec5080185fc960ee", "dizi.py": "2448823675bca7b7e433aa3b8d5ee46e19c96c5b99b773bb2fda635d47aef432", "zaman.py": "95b1fb1d28f82907aba2fed32f1cae0bc0f7244d130378d0726b4d115f593c8f", "lightfm.py": "f85b92eca24db7f3e44edeaefddaf988eeab5c424f40f282740fd954d041683b"}
R.surum_kontrolu(BAGIMLI)

BAZ = {**_A.BAZ, **Z.BAZ_ZAMAN}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}}
ARAMA_ALANI = {**_A.ARAMA_ALANI, "tau": ("kat", Z.TAU_ALANI)}


class LightFMDikkat(Z.ZamanKarisimi, _A.LightFM):
    def __init__(self, veri, config: dict, seed: int):
        # Aynı seed birebir aynı (MLP-dikkat'teki gibi; kapalıyken CPU'da da skor farkı 3,6e-7 ölçüldü: gömme geri
        # yayılımındaki paralel toplama). cuBLAS ayarı `dizi.py`'de (zaman üzerinden) CUDA başlamadan yapılır.
        # warn_only: deterministik sürümü olmayan bir CUDA işlemi koşuyu düşürmez, uyarı verir; GPU'da birebir
        # aynılık notebook Hücre 2b'de ölçülür.
        torch.use_deterministic_algorithms(True, warn_only=True)
        c = {**BAZ, **config}
        Z.ayar_kontrolu(c)
        super().__init__(veri, c, seed)
        self._zaman_kur(veri, mevsim=self.hibrit)

    def _cift(self, eu, v):
        return (eu * v).sum(1)

    def _all_items(self):
        if self._item_cache is None:
            with torch.no_grad():
                all_i = np.arange(self.n_i)
                ti = torch.as_tensor(all_i, device=self.device)
                v, b = self._item(ti, self._keep(all_i, False))
                self._item_cache = (v, self._hedef_sapma(b, ti))
        return self._item_cache

    def score_batch(self, cust_idx, item_idx):
        v, b = self._all_items()
        it = np.asarray(item_idx, dtype=np.int64)
        cu = np.asarray(cust_idx, dtype=np.int64)
        with torch.no_grad():
            e_id = self.user(torch.as_tensor(cu, device=self.device))
            ti = torch.as_tensor(it, device=self.device)
            s = (e_id + self._havuz(*self.gecmis.tahmin(cu))) @ v[ti].T + b[ti][None, :]
            self._loo_duzelt(s, e_id, cu, it, lambda e, th: (e * v[th]).sum(1) + b[th])
            s = s.float().cpu().numpy()
        if not self.hibrit:
            cold = self.is_cold[it]
            if cold.any():
                s[:, cold] = _A.COLD_SKOR
        return s


def model_kur(veri, config, seed):
    return LightFMDikkat(veri, config, seed)
