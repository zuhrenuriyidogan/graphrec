"""FunkSVD -- proposal'ın klasik baz modellerinden biri (ALS, FunkSVD, LightFM). Kurallar kitabının Bölüm 3'ünde
yok (v1.8'e yazılır). Ortak şablonun ModelArayuzu'na uyar. PyTorch, CPU'da koşar (GPU varsa onu kullanır).

Model (Funk 2006; Koren vd. 2009, sapmalı MF): r̂(u, i) = μ + b_u + b_i + p_uᵀ q_i.
Kayıp: noktasal KARESEL hata + L2 (batch'teki p, q, b'ler). ALS'den (tüm girdiler üzerinde kapalı çözüm, güven
ağırlıklı) ve LightFM id kipinden (BPR, sıralama kaybı) bu yüzden ayrıdır.
Örtük veri: H&M'de puan yok, yalnızca satın alma. Hedef y = 1 eğitimdeki tekil (müşteri, ürün) çifti, y = 0 o
müşterinin almadığı rastgele sıcak ürün (her pozitife `neg_oran` negatif, her adımda yeni). μ = 1/(1+neg_oran)
sabit (etiket ortalaması).
Zaman (K55-K56, madde 11 ile aynı biçim): pozitif çiftler her epoch ∝ exp(−yaş/τ) olasılıkla (iadeli) çekilir;
yaş = çiftin en son alımından kesime gün (`day_idx`'in en küçüğü, ALS ile aynı). τ None ise her çift bir kez,
karıştırılmış sırayla.
Optimizasyon: proposal Surprise'ı anıyor; Surprise açık puan bekler (hepsi 1 olan veride çöker), tek tek `predict`
ile tam katalog top-20 üretemez ve kurulu değil. Bu yüzden aynı model PyTorch'ta, örnek-başı SGD yerine diğer
modellerle aynı mini-batch Adam (batch 8192) ile eğitilir (v1.8'de yazılı sapma).
Epoch'lu: erken durdurma ve K35 sabit epoch geçerli. K25: kayıp karesel olduğu için ln2 referansı yok
(loss_type "none"); eğitimsiz recall kontrolü çalışır. Cold ürünler: S2 (K40, `cold_s2.py`); ürün tarafı [q_i ; b_i]
tek vektör olarak doldurulur (yalnızca puanlanan ürünlerde cold varsa, eğitimi etkilemez).
Aynı seed birebir aynı sonuç: sabit çift sırası, seed'li üreteçler, deterministik algoritmalar.

Baz: d64, lr 2e-3, L2 1e-4, neg_oran 4, τ 14, batch 8192, init_std 0,01.
"""

from __future__ import annotations

import copy
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministik cuBLAS (CUDA başlamadan önce)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from hm_model import cold_s2 as S2  # noqa: E402

BAGIMLI = {"cold_s2.py": "2a303057110eb7b80956ef252b51842bdfb7b4269424cf2fd0e3c0c325359de0"}
S2.surum_kontrolu(BAGIMLI)

BAZ ={"d": 64, "lr": 2e-3, "l2": 1e-4, "neg_oran": 4, "tau": 14.0, "batch": 8192, "init_std": 0.01}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "d128": {"d": 128}, "lr5e-3": {"lr": 5e-3}, "neg8": {"neg_oran": 8},
              "tau_yok": {"tau": None}}
ARAMA_ALANI = {"d": ("kat", [32, 64, 128]), "lr": ("log", 5e-4, 1e-2), "l2": ("log", 1e-6, 1e-3),
               "neg_oran": ("kat", [1, 2, 4, 8]), "tau": ("kat", [7.0, 14.0, 28.0, 56.0, None])}
PARCA = 1 << 24            # puanlamada bir parçadaki (müşteri × ürün) eleman sayısı üst sınırı


class FunkSVD:
    epoch_based = True
    loss_type = "none"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        self.c = c
        self.device = torch.device(c.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_u, self.n_i = veri.n_customers, veri.n_items
        pairs = (veri.train.group_by(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))
                 .agg(pl.col("day_idx").min().alias("yas")).sort("cust_idx", "item_idx"))   # deterministik (K27)
        self.u, self.i = pairs["cust_idx"].to_numpy(), pairs["item_idx"].to_numpy()
        tau = c["tau"]
        if tau is None:
            self.p = None
        else:
            w = np.exp(-pairs["yas"].to_numpy().astype(np.float64) / float(tau))
            self.p = w / w.sum()
        self.pos_keys = np.sort(self.u * self.n_i + self.i)
        self.warm_items = np.unique(self.i)
        self.is_cold = np.ones(self.n_i, dtype=bool)
        self.is_cold[self.warm_items] = False
        self.s2, self._s2 = S2.S2(veri.item_static, self.is_cold), S2.Onbellek()   # K40 komşu havuzu: eğitim sıcakları
        self.mu = 1.0 / (1.0 + c["neg_oran"])
        d, std = c["d"], c["init_std"]

        def emb(n, dim, s):
            e = torch.nn.Embedding(n, dim).to(self.device)
            torch.nn.init.normal_(e.weight, std=s) if s > 0 else torch.nn.init.zeros_(e.weight)
            return e

        self.P, self.Q = emb(self.n_u, d, std), emb(self.n_i, d, std)
        self.bu, self.bi = emb(self.n_u, 1, 0.0), emb(self.n_i, 1, 0.0)
        self.modules = torch.nn.ModuleList([self.P, self.Q, self.bu, self.bi])
        self.opt = torch.optim.Adam(self.modules.parameters(), lr=c["lr"])

    def _negatives(self, users: np.ndarray) -> np.ndarray:
        """Müşterinin eğitimde almadığı rastgele sıcak ürün (LightFM ile aynı çekim, çakışan bir kez yeniden)."""
        neg = self.warm_items[self.rng.integers(0, self.warm_items.size, users.size)]
        keys = users * self.n_i + neg
        hit = self.pos_keys[np.clip(np.searchsorted(self.pos_keys, keys), 0, self.pos_keys.size - 1)] == keys
        if hit.any():
            neg[hit] = self.warm_items[self.rng.integers(0, self.warm_items.size, int(hit.sum()))]
        return neg

    def _tahmin(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        return self.mu + self.bu(u).squeeze(-1) + self.bi(i).squeeze(-1) + (self.P(u) * self.Q(i)).sum(-1)

    def _batch_kaybi(self, u_np: np.ndarray, i_np: np.ndarray):
        k = self.c["neg_oran"]
        nu = np.repeat(u_np, k)
        ni = self._negatives(nu)
        uu = torch.as_tensor(np.concatenate([u_np, nu]), device=self.device)
        ii = torch.as_tensor(np.concatenate([i_np, ni]), device=self.device)
        y = torch.cat([torch.ones(u_np.size, device=self.device), torch.zeros(nu.size, device=self.device)])
        mse = ((self._tahmin(uu, ii) - y) ** 2).mean()
        reg = (self.P(uu).pow(2).sum(-1) + self.Q(ii).pow(2).sum(-1)
               + self.bu(uu).squeeze(-1).pow(2) + self.bi(ii).squeeze(-1).pow(2)).mean()
        return mse, reg

    def _sira(self) -> np.ndarray:
        n = self.u.size
        if self.p is None:
            return self.rng.permutation(n)
        return self.rng.choice(n, size=n, replace=True, p=self.p)

    def initial_loss(self):
        return None

    def n_softmax_classes(self):
        return None

    def fit_epoch(self, epoch: int) -> float:
        self.modules.train()
        order, b = self._sira(), self.c["batch"]
        tot, n = 0.0, 0
        for s in range(0, order.size, b):
            k = order[s:s + b]
            mse, reg = self._batch_kaybi(self.u[k], self.i[k])
            self.opt.zero_grad()
            (mse + self.c["l2"] * reg).backward()
            self.opt.step()
            tot += float(mse.detach()) * k.size
            n += k.size
        return tot / max(n, 1)

    @torch.no_grad()
    def score_batch(self, cust_idx, item_idx):
        u = torch.as_tensor(np.asarray(cust_idx, dtype=np.int64), device=self.device)
        it_np = np.asarray(item_idx, dtype=np.int64)
        pu, bu = self.P(u), self.bu(u).squeeze(-1)
        Q, bi = self.Q.weight, self.bi.weight.squeeze(-1)
        if self.is_cold[it_np].any():                                # S2: [q ; b] cold satırları doldurulmuş kopya
            Q, bi = self._s2.al((self.Q.weight, self.bi.weight),
                                lambda: self.s2.doldur_sapmali(self.Q.weight, self.bi.weight.squeeze(-1)))
        out = np.empty((u.numel(), it_np.size), dtype=np.float32)
        adim = max(1, PARCA // max(u.numel(), 1))
        for s in range(0, it_np.size, adim):
            it = torch.as_tensor(it_np[s:s + adim], device=self.device)
            sk = self.mu + bu[:, None] + bi[it][None, :] + pu @ Q[it].T
            out[:, s:s + adim] = sk.cpu().numpy()
        return out

    def get_state(self):
        return copy.deepcopy(self.modules.state_dict())

    def set_state(self, state) -> None:
        self.modules.load_state_dict(copy.deepcopy(state))


def model_kur(veri, config, seed):
    return FunkSVD(veri, config, seed)
