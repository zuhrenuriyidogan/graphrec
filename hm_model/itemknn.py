"""ItemKNN -- komşuluk tabanlı klasik referans model (v1.8; kurallar kitabının Bölüm 3'ünde yok). CPU, scipy.

Benzerlik: tekil (müşteri, ürün) ikili matrisi X üzerinde kosinüs, büzmeli (shrink):
    sim(i, j) = |U_i ∩ U_j| / (sqrt(|U_i|·|U_j|) + shrink)
Öz-benzerlik (köşegen) ATILIR (standart ItemKNN; önceden yazılı karar, val sonucuna göre değiştirilmez. Tekrar
alımı R3/R4 referansları zaten ölçer). Her hedef ürün i için en benzer k komşu tutulur; eşit benzerlikte küçük
item_idx önce (deterministik, K27).
Skor: s(u, i) = Σ_{j ∈ geçmiş(u)} w_uj · sim_k(i, j); w_uj = exp(−yaş_uj/τ) (yaş = çiftin en son alımından kesime
gün, ALS ile aynı), τ None ise 1. Yalnızca `veri.train` (date < cut).
Epoch yok (ALS gibi): şablon fit_epoch'u bir kez çağırır, benzerlik orada hesaplanır. Cold ürünler: COLD_SKOR (K42).

Baz: k 100, shrink 10, τ 14.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp

BAZ = {"k": 100, "shrink": 10.0, "tau": 14.0}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "k50": {"k": 50}, "k200": {"k": 200}, "shrink0": {"shrink": 0.0},
              "tau_yok": {"tau": None}}
ARAMA_ALANI = {"k": ("kat", [20, 50, 100, 200, 400]), "shrink": ("kat", [0.0, 10.0, 50.0, 100.0]),
               "tau": ("kat", [7.0, 14.0, 28.0, 56.0, None])}
COLD_SKOR = -1e9
PARCA = 2048               # benzerlik hesabında bir parçadaki hedef ürün sayısı


def en_yakin_k(C: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Her satırda en büyük k değer (eşitlikte küçük sütun önce); geri kalanlar atılır."""
    C = C.tocsr()
    C.sort_indices()
    indptr, ind, val = C.indptr, C.indices, C.data
    rows, cols, vals = [], [], []
    for r in range(C.shape[0]):
        a, b = indptr[r], indptr[r + 1]
        if a == b:
            continue
        c, v = ind[a:b], val[a:b]
        if b - a > k:
            o = np.lexsort((c, -v))[:k]
            c, v = c[o], v[o]
        rows.append(np.full(c.size, r, dtype=np.int64))
        cols.append(c)
        vals.append(v)
    if not rows:
        return sp.csr_matrix(C.shape, dtype=np.float32)
    return sp.csr_matrix((np.concatenate(vals).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
                         shape=C.shape)


def benzerlik(X: sp.csr_matrix, k: int, shrink: float, hedefler: np.ndarray) -> sp.csr_matrix:
    """(n_i × n_i) matris S: S[i, j] = sim(i, j), j ∈ N_k(i), yalnızca `hedefler` satırları dolu, köşegen yok."""
    n_i = X.shape[1]
    Xb = X.copy()
    Xb.data = np.ones_like(Xb.data, dtype=np.float32)
    say = np.asarray(Xb.sum(axis=0)).ravel().astype(np.float64)
    XT = Xb.T.tocsr()
    parcalar = []
    for s in range(0, hedefler.size, PARCA):
        h = hedefler[s:s + PARCA]
        C = (XT[h] @ Xb).tocoo()                                   # ortak müşteri sayıları
        keep = C.col != h[C.row]                                   # köşegen atılır
        r, c, v = C.row[keep], C.col[keep], C.data[keep].astype(np.float64)
        v = v / (np.sqrt(say[h[r]] * say[c]) + shrink)
        parcalar.append((h[r], en_yakin_k(sp.csr_matrix((v, (r, c)), shape=(h.size, n_i)), k), h))
    rows, cols, vals = [], [], []
    for _, M, h in parcalar:
        M = M.tocoo()
        rows.append(h[M.row])
        cols.append(M.col)
        vals.append(M.data)
    if not rows:
        return sp.csr_matrix((n_i, n_i), dtype=np.float32)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(n_i, n_i), dtype=np.float32)


class ItemKNN:
    epoch_based = False
    loss_type = "none"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        self.c, self.seed = c, seed
        self.n_u, self.n_i = veri.n_customers, veri.n_items
        pairs = (veri.train.group_by(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))
                 .agg(pl.col("day_idx").min().alias("yas")).sort("cust_idx", "item_idx"))
        u, i = pairs["cust_idx"].to_numpy(), pairs["item_idx"].to_numpy()
        self.X = sp.csr_matrix((np.ones(u.size, dtype=np.float32), (u, i)), shape=(self.n_u, self.n_i))
        tau = c["tau"]
        w = np.ones(u.size) if tau is None else np.exp(-pairs["yas"].to_numpy().astype(np.float64) / float(tau))
        self.H = sp.csr_matrix((w.astype(np.float32), (u, i)), shape=(self.n_u, self.n_i))
        self.warm_items = np.unique(i)
        self.is_cold = np.ones(self.n_i, dtype=bool)
        self.is_cold[self.warm_items] = False
        self.ST = None                     # ST[j, i] = sim_k(i, j)
        self._onbellek = (None, None)

    def initial_loss(self):
        return None

    def n_softmax_classes(self):
        return None

    def fit_epoch(self, epoch: int):
        S = benzerlik(self.X, int(self.c["k"]), float(self.c["shrink"]), self.warm_items)
        self.ST = S.T.tocsr()
        self._onbellek = (None, None)
        return None

    def _sutunlar(self, it: np.ndarray) -> sp.csr_matrix:
        anahtar = (it.size, hash(it.tobytes()))
        if self._onbellek[0] != anahtar:
            self._onbellek = (anahtar, self.ST.tocsc()[:, it].tocsr())
        return self._onbellek[1]

    def score_batch(self, cust_idx, item_idx):
        cu = np.asarray(cust_idx, dtype=np.int64)
        it = np.asarray(item_idx, dtype=np.int64)
        if self.ST is None:
            s = np.zeros((cu.size, it.size), dtype=np.float32)
        else:
            s = (self.H[cu] @ self._sutunlar(it)).toarray().astype(np.float32)
        cold = self.is_cold[it]
        if cold.any():
            s[:, cold] = COLD_SKOR
        return s

    def get_state(self):
        return None if self.ST is None else {"ST": self.ST.copy()}

    def set_state(self, state) -> None:
        if state is not None:
            self.ST = state["ST"].copy()
            self._onbellek = (None, None)


def model_kur(veri, config, seed):
    return ItemKNN(veri, config, seed)
