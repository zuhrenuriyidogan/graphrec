"""MLP-zaman: zaman bilgili MLP (Ekip kararları madde 11, kural belgesi K55-K56; danışmanın "zamanı kullanın" isteği).

`hm_model/mlp.py` aynen kullanılır (aynı ürün temsili, MLP skoru, BPR, dropout, deterministik algoritmalar). Üstüne
LightFM-zaman'la aynı üç zaman bileşeni eklenir; tanımları ve kodu ortak `hm_model/zaman.py`'dedir:
1. Yakın dönem ağırlığı (`tau`): birimler exp(-yaş_gün/τ) ile orantılı olasılıkla çekilir; tau = None düz karıştırma.
2. Mevsim (`mevsim` = "ay"): skora <A[ay], özellik toplamı> + Σ_k B_k[ay, özellik_k] eklenir (MLP çıktısına
   toplanan, ürün sapması gibi bir terim); eğitim birimi (müşteri, ürün, ay), tahminde ay = cut + 3 günün ayı.
3. Pooled readout (`readout` = "havuz"): müşteri = kimlik + son 50 tekil ürünün exp(-yaş/τ) ağırlıklı ortalaması,
   MLP'nin müşteri girdisi olur; puanlanan ürün havuzdan çıkarılır (eğitimde ve tahminde).
Baz (K56 d, v1.5): tau 14, mevsim "ay", readout "havuz" (`zaman.BAZ_ZAMAN`); sonuç her zaman zamanlıdır. Optuna
yalnızca tau {7, 14, 28, 56} değerini arar. Bileşenler kapalıyken (yalnızca birim testinde) model `mlp.py` ile
birebir aynıdır.
Ana dosya ya da ortak zaman dosyası değişirse aşağıdaki sha256 kontrolleri durdurur.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from hm_model import mlp as _A
from hm_model import zaman as Z

ANA_DOSYA_SHA256 = "bdce5919e50e48f953576f557b5d45bd2a01a7a88f4b173fb041a24e20e1601e"
ZAMAN_DOSYA_SHA256 = "a8b518a6926b60710e37d6802c2a47f229ab51dd3e98ae172408c563ec1fed48"
if hashlib.sha256(Path(_A.__file__).read_bytes()).hexdigest() != ANA_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/mlp.py değişmiş; mlp_zaman bu sürüme göre yazıldı (madde 11)")
if hashlib.sha256(Path(Z.__file__).read_bytes()).hexdigest() != ZAMAN_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/zaman.py değişmiş; ZAMAN_DOSYA_SHA256'yı güncelleyin (madde 11)")

TAU_ALANI, MEVSIM_ALANI, READOUT_ALANI, HAVUZ_L = Z.TAU_ALANI, Z.MEVSIM_ALANI, Z.READOUT_ALANI, Z.HAVUZ_L
hedef_ayi, havuz_agirligi = Z.hedef_ayi, Z.havuz_agirligi
BAZ = {**_A.BAZ, **Z.BAZ_ZAMAN}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}}
ARAMA_ALANI = {**_A.ARAMA_ALANI, "tau": ("kat", TAU_ALANI)}
ayar_coz = _A.ayar_coz


class MLPZaman(Z.ZamanKarisimi, _A.MLP):
    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        Z.secenek_kontrolu(c)
        super().__init__(veri, c, seed)
        self._zaman_kur(veri, mevsim_tanimli=True)

    def _cift(self, eu, v):
        return self.ag.ciftler(eu, v)

    def _havuz_keep(self, n):
        return torch.ones(n, device=self.device)

    def _kip(self, egitim):
        self.modules.train() if egitim else self.modules.eval()

    def _all_items(self):
        if self._item_cache is None and self.mevsim:
            self.modules.eval()
            with torch.no_grad():
                all_i = np.arange(self.n_i)
                ti = torch.as_tensor(all_i, device=self.device)
                v, b = self._item(ti, self._keep(all_i, False))
                self._item_cache = (self.ag.wv(v), self._mevsim_onbellek(v, b, ti))
        return super()._all_items()

    def score_batch(self, cust_idx, item_idx):
        if not self.readout:
            return super().score_batch(cust_idx, item_idx)
        av_all, b_all = self._all_items()
        it_np = np.asarray(item_idx, dtype=np.int64)
        it = torch.as_tensor(it_np, device=self.device)
        av, b = av_all[it], b_all[it]
        cu = np.asarray(cust_idx, dtype=np.int64)
        self.modules.eval()
        with torch.no_grad():
            e_id = self.user(torch.as_tensor(cu, device=self.device))
            au = self.ag.wu(e_id + self._havuz(cu))
            parca = max(1, _A.PARCA // (au.shape[0] * au.shape[1]))
            s = torch.cat([self.ag.matris(au, av[j:j + parca]) for j in range(0, av.shape[0], parca)], dim=1)
            s = s + b[None, :]
            self._loo_duzelt(s, e_id, cu, it_np, lambda e, th: self.ag.cikis(
                self.ag.gizli(self.ag.wu(e) + av_all[th])).squeeze(-1) + b_all[th])
            s = s.float().cpu().numpy()
        return s


def model_kur(veri, config, seed):
    return MLPZaman(veri, config, seed)
