"""LightGCN-dikkat: LightGCN (`lightgcn.py`) + yakın dönem örneklemesi + öğrenilen pooled readout ve katman ağırlıkları.

1. Pooled readout (`readout.py`): müşteri = yayılımdan çıkan müşteri vektörü + son 50 tekil ürünün yayılımdan çıkan
   vektörlerinin ÖĞRENİLEN ağırlıklı ortalaması.
2. Katman birleştirme: son gömme = Σ_k α_k E_k, α = softmax(s), s öğrenilir (katman + 1 parametre). s = 0'dan başlar,
   yani ilk değer LightGCN'in sabit 1 / (katman + 1) ortalamasıdır.
Graf `lightgcn.py`'nin grafıdır (kenarlar eşit). BPR'a giren çiftler exp(-yaş_gün/τ) ile örneklenir (`zaman.py`, K56 a);
ayarda LightGCN'in alanına τ eklenir. Ürün özelliği olmadığı için mevsim yoktur.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from hm_model import lightgcn as _A
from hm_model import readout as R
from hm_model import zaman as Z

BAGIMLI = {"readout.py": "96cd3e3dfe7cb546f1cda68f4734d8cba8ebc75040315a6237868851a18b4e19", "dizi.py": "91e8a81b9911d3c9fe631a7e42e7d9bfe68bf9b86bc56f1f1bb06a1d8432baf6", "zaman.py": "5a25ddfa309253fd64879dd25bf3f32e32e830c119dd1ac9cc248b644cc6cf75", "lightgcn.py": "7f147ec58c2ebffb250c90299cc2842aa4c3d6fc73b4b9d9e5faca345e323996"}
R.surum_kontrolu(BAGIMLI)

BAZ = {**_A.BAZ, "tau": Z.BAZ_ZAMAN["tau"], "readout": Z.BAZ_ZAMAN["readout"]}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}}
ARAMA_ALANI = {**_A.ARAMA_ALANI, "tau": ("kat", Z.TAU_ALANI)}


class LightGCNDikkat(Z.AgirlikliSira, _A.LightGCN):
    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        Z.ayar_kontrolu(c)
        super().__init__(veri, c, seed)
        self.u, self.i, yas = Z.cift_birimleri(veri)                   # ana modelin çiftleri, aynı sırada
        self.w = Z.ornekleme_agirligi(yas, c["tau"])
        self.gecmis = Z.Gecmis(veri, self.u, yas)
        self.dikkat = R.DikkatHavuz(c["d"]).to(self.device)
        self.katman_s = torch.nn.Parameter(torch.zeros(c["katman"] + 1, device=self.device))
        self.modules = torch.nn.ModuleDict({"emb": self.emb, "dikkat": self.dikkat,
                                            "katman": torch.nn.ParameterList([self.katman_s])})
        self.opt = torch.optim.Adam(self.modules.parameters(), lr=c["lr"])

    def _propagate(self) -> torch.Tensor:
        a = torch.softmax(self.katman_s, 0)
        e = self.emb.weight
        acc = a[0] * e
        for k in range(self.c["katman"]):
            e = torch.sparse.mm(self.adj, e)
            acc = acc + a[k + 1] * e
        return acc

    def _bpr_k(self, k: np.ndarray):
        final = self._propagate()
        hc, hi = final[:self.n_u], final[self.n_u:]
        u, p = self.u[k], self.i[k]
        n = self._negatives(u)
        tu, tp, tn = (torch.as_tensor(x, device=self.device) for x in (u, p, n))
        eu = hc[tu] + Z.havuzla(self.dikkat, hi, *self.gecmis.egitim(k, p))
        x = (eu * hi[tp]).sum(1) - (eu * hi[tn]).sum(1)
        ego = self.emb.weight
        reg = (ego[tu].pow(2).sum() + ego[self.n_u + tp].pow(2).sum() + ego[self.n_u + tn].pow(2).sum()) / (2 * len(u))
        return torch.nn.functional.softplus(-x).mean(), reg

    def initial_loss(self) -> float:
        """K25: eğitimsiz BPR kaybı (ln 2 ≈ 0,693 beklenir)."""
        with torch.no_grad():
            k = self.rng.choice(self.u.size, min(self.c["batch"], self.u.size), replace=False)
            return float(self._bpr_k(k)[0])

    def fit_epoch(self, epoch: int) -> float:
        self._final = None
        order = self._sira()
        tot, nb = 0.0, 0
        for s in range(0, order.size, self.c["batch"]):
            loss, reg = self._bpr_k(order[s:s + self.c["batch"]])
            self.opt.zero_grad()
            (loss + self.c["l2"] * reg).backward()
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        alfa = " ".join(f"{x:.3f}" for x in torch.softmax(self.katman_s.detach(), 0).tolist())
        print(f"{self.dikkat.ozet()} | katman ağırlıkları ({self.katman_s.numel()}): {alfa}", flush=True)
        return tot / max(nb, 1)

    def score_batch(self, cust_idx, item_idx):
        f = self._final_emb()
        it = np.asarray(item_idx, dtype=np.int64)
        with torch.no_grad():
            s = Z.graf_puanla(self.dikkat, self.gecmis, f[:self.n_u], f[self.n_u:], None,
                         np.asarray(cust_idx, dtype=np.int64), it).float().cpu().numpy()
        cold = self.is_cold[it]
        if cold.any():
            s[:, cold] = _A.COLD_SKOR
        return s

    def get_state(self):
        return copy.deepcopy(self.modules.state_dict())                # gerçek kopya (K28)

    def set_state(self, state) -> None:
        self.modules.load_state_dict(state)
        self._final = None


def model_kur(veri, config, seed):
    return LightGCNDikkat(veri, config, seed)
