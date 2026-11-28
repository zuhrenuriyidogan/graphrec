"""LightGCN (Bölüm 3, model 6; Kişi 1) -- ortak şablonun ModelArayuzu'na uyar.

Graf: müşteri + ürün düğümleri; kenarlar eğitim dönemindeki TEKİL (müşteri, ürün) çiftleri (yalnızca
`veri.train`, yani date < cut). Normalize komşuluk Â = D^-1/2 A D^-1/2. Son gömme = katman ortalaması
(E0 + ÂE0 + … + Â^K E0) / (K + 1). Kayıp BPR + L2 (yalnızca batch'teki ego gömmeleri). Cold ürünler
izole düğümdür (kenarı yok); S2 vektörü Aşama 10'da verilir (K40) -- o zamana kadar cold_support = "none".

K20: mini-batch; her epoch pozitif kenarlar yeniden karıştırılır; her adımda yeni negatif (sıcak ürünlerden
düzgün dağılımla; pozitifle çakışan bir kez yeniden çekilir).

Baz (Bölüm 3): d64, 2 katman, BPR, lr 1e-3, L2 1e-4. Varyantlar: 3 katman; d128; lr 3e-3; L2 1e-3.
Belgede LightGCN için batch boyutu yok; varsayılan 8192 (önceki projelerde 2048 çok yavaştı; tune'da 8192 ve
32768 için epoch süresi ölçülür). lr Bölüm 3'teki değerdir, değiştirilmez.
Cold ürünler (kenarı yok) skor olarak COLD_SKOR = -1e9 alır: rastgele başlangıç vektörüyle puanlanmazlar.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np
import polars as pl
import torch

warnings.filterwarnings("ignore", message="Sparse (CSR tensor support|invariant checks)")

BAZ = {"d": 64, "katman": 2, "lr": 1e-3, "l2": 1e-4, "batch": 8192, "init_std": 0.1}
COLD_SKOR = -1e9   # eğitimde hiç kenarı olmayan ürün: model puanlayamaz (K42); S2 gelince (Aşama 10) kaldırılır
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "katman3": {"katman": 3}, "d128": {"d": 128}, "lr3e-3": {"lr": 3e-3}, "l2_1e-3": {"l2": 1e-3}}
# Optuna arama alanı (Ekip kararları madde 10): baz ve Bölüm 3'teki 4 varyant alanın içinde.
ARAMA_ALANI = {"d": ("kat", [32, 64, 128]), "katman": ("kat", [1, 2, 3]), "lr": ("log", 3e-4, 1e-2),
               "l2": ("log", 1e-5, 1e-2)}


class LightGCN:
    epoch_based = True
    loss_type = "bpr"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        self.c = c
        self.device = torch.device(c.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_u, self.n_i = veri.n_customers, veri.n_items
        pairs = (veri.train.select(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))
                 .unique().sort("cust_idx", "item_idx"))   # unique() sıra korumaz: deterministik olsun (K27)
        self.u = pairs["cust_idx"].to_numpy()
        self.i = pairs["item_idx"].to_numpy()
        self.pos_keys = np.sort(self.u * self.n_i + self.i)
        self.warm_items = np.unique(self.i)
        self.is_cold = np.ones(self.n_i, dtype=bool)
        self.is_cold[self.warm_items] = False
        self.adj = self._norm_adj().to(self.device)
        self.emb = torch.nn.Embedding(self.n_u + self.n_i, c["d"]).to(self.device)
        torch.nn.init.normal_(self.emb.weight, std=c["init_std"])
        self.opt = torch.optim.Adam(self.emb.parameters(), lr=c["lr"])
        self._final = None

    def _norm_adj(self) -> torch.Tensor:
        n = self.n_u + self.n_i
        r = np.concatenate([self.u, self.n_u + self.i])
        col = np.concatenate([self.n_u + self.i, self.u])
        deg = np.bincount(r, minlength=n).astype(np.float64)
        dinv = np.zeros(n)
        dinv[deg > 0] = deg[deg > 0] ** -0.5
        val = dinv[r] * dinv[col]
        idx = torch.from_numpy(np.vstack([r, col]))
        return torch.sparse_coo_tensor(idx, torch.from_numpy(val).float(), (n, n)).coalesce().to_sparse_csr()

    def _propagate(self) -> torch.Tensor:
        e = self.emb.weight
        acc = e
        for _ in range(self.c["katman"]):
            e = torch.sparse.mm(self.adj, e)
            acc = acc + e
        return acc / (self.c["katman"] + 1)

    def _negatives(self, users: np.ndarray) -> np.ndarray:
        neg = self.warm_items[self.rng.integers(0, self.warm_items.size, users.size)]
        keys = users * self.n_i + neg
        hit = self.pos_keys[np.clip(np.searchsorted(self.pos_keys, keys), 0, self.pos_keys.size - 1)] == keys
        if hit.any():   # pozitifle çakışanları bir kez yeniden çek
            neg[hit] = self.warm_items[self.rng.integers(0, self.warm_items.size, int(hit.sum()))]
        return neg

    def _bpr(self, final, u, p, n):
        uu = torch.as_tensor(u, device=self.device)
        pp = torch.as_tensor(self.n_u + p, device=self.device)
        nn = torch.as_tensor(self.n_u + n, device=self.device)
        x = (final[uu] * final[pp]).sum(1) - (final[uu] * final[nn]).sum(1)
        loss = torch.nn.functional.softplus(-x).mean()
        ego = self.emb.weight
        reg = (ego[uu].pow(2).sum() + ego[pp].pow(2).sum() + ego[nn].pow(2).sum()) / (2 * len(u))
        return loss, reg

    # ---- ModelArayuzu ----
    def initial_loss(self) -> float:
        """K25: eğitimsiz BPR kaybı (ln 2 ≈ 0,693 beklenir); bir batch, güncelleme yok."""
        with torch.no_grad():
            k = self.rng.choice(self.u.size, min(self.c["batch"], self.u.size), replace=False)
            loss, _ = self._bpr(self._propagate(), self.u[k], self.i[k], self._negatives(self.u[k]))
        return float(loss)

    def n_softmax_classes(self):
        return None

    def fit_epoch(self, epoch: int) -> float:
        self._final = None
        order = self.rng.permutation(self.u.size)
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

    def _final_emb(self) -> torch.Tensor:
        if self._final is None:
            with torch.no_grad():
                self._final = self._propagate()
        return self._final

    def score_batch(self, cust_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        f = self._final_emb()
        uu = torch.as_tensor(np.asarray(cust_idx, dtype=np.int64), device=self.device)
        ii = torch.as_tensor(self.n_u + np.asarray(item_idx, dtype=np.int64), device=self.device)
        with torch.no_grad():
            s = (f[uu] @ f[ii].T).float().cpu().numpy()
        cold = self.is_cold[np.asarray(item_idx, dtype=np.int64)]
        if cold.any():
            s[:, cold] = COLD_SKOR
        return s

    def get_state(self):
        return copy.deepcopy(self.emb.state_dict())   # gerçek kopya (K28)

    def set_state(self, state) -> None:
        self.emb.load_state_dict(state)
        self._final = None


def model_kur(veri, config, seed):
    return LightGCN(veri, config, seed)
