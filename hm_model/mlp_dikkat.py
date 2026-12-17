"""MLP-dikkat: MLP (`mlp.py`) + yakın dönem örneklemesi + mevsim + öğrenilen pooled readout.

MLP'nin müşteri girdisi = kimlik gömmesi + son 50 tekil ürünün ÖĞRENİLEN ağırlıklı ortalaması (`readout.py`); zaman kodu
`zaman.py`'den, LightFM-dikkat ile aynı. Mevsim terimi MLP çıktısına toplanır. Ürün temsili, MLP skoru, BPR, dropout ve
deterministik algoritmalar `mlp.py` ile aynıdır. Ayarda MLP'nin alanına τ eklenir.
"""

from __future__ import annotations

import numpy as np
import torch

from hm_model import mlp as _A
from hm_model import readout as R
from hm_model import zaman as Z

BAGIMLI = {"readout.py": "42bd683ffa3537c78027ecc9b1fb342907e98879734f3162ec5080185fc960ee", "dizi.py": "2448823675bca7b7e433aa3b8d5ee46e19c96c5b99b773bb2fda635d47aef432", "zaman.py": "95b1fb1d28f82907aba2fed32f1cae0bc0f7244d130378d0726b4d115f593c8f", "mlp.py": "1681db2acb2d1b517573f9a613bd37084487fa8eee774c4851efc17288802adf"}
R.surum_kontrolu(BAGIMLI)

BAZ = {**_A.BAZ, **Z.BAZ_ZAMAN}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}}
ARAMA_ALANI = {**_A.ARAMA_ALANI, "tau": ("kat", Z.TAU_ALANI)}
ayar_coz = _A.ayar_coz


class MLPDikkat(Z.ZamanKarisimi, _A.MLP):
    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        Z.ayar_kontrolu(c)
        super().__init__(veri, c, seed)
        self._zaman_kur(veri, mevsim=True)

    def _cift(self, eu, v):
        return self.ag.ciftler(eu, v)

    def _havuz_keep(self, n):
        return torch.ones(n, device=self.device)

    def _kip(self, egitim):
        self.modules.train() if egitim else self.modules.eval()

    def _all_items(self):
        if self._item_cache is None:
            self.modules.eval()
            with torch.no_grad():
                all_i = np.arange(self.n_i)
                ti = torch.as_tensor(all_i, device=self.device)
                v, b = self._item(ti, self._keep(all_i, False))
                self._item_cache = (self.ag.wv(v), self._hedef_sapma(b, ti))
        return self._item_cache

    def score_batch(self, cust_idx, item_idx):
        av_all, b_all = self._all_items()
        it_np = np.asarray(item_idx, dtype=np.int64)
        it = torch.as_tensor(it_np, device=self.device)
        av, b = av_all[it], b_all[it]
        cu = np.asarray(cust_idx, dtype=np.int64)
        self.modules.eval()
        with torch.no_grad():
            e_id = self.user(torch.as_tensor(cu, device=self.device))
            au = self.ag.wu(e_id + self._havuz(*self.gecmis.tahmin(cu)))
            parca = max(1, _A.PARCA // (au.shape[0] * au.shape[1]))
            s = torch.cat([self.ag.matris(au, av[j:j + parca]) for j in range(0, av.shape[0], parca)], dim=1)
            s = s + b[None, :]
            self._loo_duzelt(s, e_id, cu, it_np, lambda e, th: self.ag.cikis(
                self.ag.gizli(self.ag.wu(e) + av_all[th])).squeeze(-1) + b_all[th])
            return s.float().cpu().numpy()


def model_kur(veri, config, seed):
    return MLPDikkat(veri, config, seed)
