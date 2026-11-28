"""LightFM-tarzı model (Bölüm 3, model 2; Kişi 4) -- ortak şablonun ModelArayuzu'na uyar. PyTorch.

İki kip (belgede ikisi de var):
- "hibrit": ürün vektörü = kimlik + ürün tipi + departman + bölüm + renk grubu + desen gömmelerinin TOPLAMI
  (Bölüm 3 notu). Eğitimde kimlik kısmı id_drop olasılığıyla düşürülür (K39); cold üründe kimlik kısmı
  yoktur, ürün yalnızca özellikleriyle temsil edilir: cold desteği S1 (doğal).
- "id": yalnızca kimlik gömmesi; cold ürün puanlanamaz (-1e9, K42), S2 Aşama 10'da: cold desteği S2.
Müşteri vektörü: kimlik gömmesi. Skor = <müşteri, ürün> + ürün sapması (kimlik + özellik sapmaları).
Kayıp BPR (K25: başlangıçta ln 2); mini-batch, her epoch karıştırma, her adımda yeni negatif (K20).
Eğitim yalnızca `veri.train` (date < cut) tekil (müşteri, ürün) çiftleri.

Baz: d64, lr 2e-3, L2 1e-4, id_drop 0,2. Varyantlar: d128; lr 5e-3; id_drop 0,5; L2 1e-5.
Belgede batch ve optimizer yok: batch 8192, Adam (params.json'a yazılır; ekip onayına açık).
Özellik sütunları item_static'teki *_idx (0 = bilinmiyor, K12).
"""

from __future__ import annotations

import copy

import numpy as np
import polars as pl
import torch

BAZ = {"kip": "hibrit", "d": 64, "lr": 2e-3, "l2": 1e-4, "id_drop": 0.2, "batch": 8192, "init_std": 0.01}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "d128": {"d": 128}, "lr5e-3": {"lr": 5e-3}, "id_drop0.5": {"id_drop": 0.5},
              "l2_1e-5": {"l2": 1e-5}}
# Optuna arama alanı (Ekip kararları madde 10; ayar hibrit kipte, id kipi aynı ayarı kullanır, madde 6).
ARAMA_ALANI = {"d": ("kat", [32, 64, 128]), "lr": ("log", 5e-4, 1e-2), "l2": ("log", 1e-6, 1e-3),
               "id_drop": ("float", 0.0, 0.6)}
OZELLIKLER = ["product_type_idx", "department_idx", "section_idx", "colour_group_idx", "graphical_appearance_idx"]
COLD_SKOR = -1e9


class LightFM:
    epoch_based = True
    loss_type = "bpr"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        if c["kip"] not in ("hibrit", "id"):
            raise ValueError("kip 'hibrit' ya da 'id' olmalı")
        self.c, self.hibrit = c, c["kip"] == "hibrit"
        self.device = torch.device(c.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_u, self.n_i = veri.n_customers, veri.n_items
        pairs = (veri.train.select(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))
                 .unique().sort("cust_idx", "item_idx"))                 # deterministik sıra (K27)
        self.u, self.i = pairs["cust_idx"].to_numpy(), pairs["item_idx"].to_numpy()
        self.pos_keys = np.sort(self.u * self.n_i + self.i)
        self.warm_items = np.unique(self.i)
        self.is_cold = np.ones(self.n_i, dtype=bool)
        self.is_cold[self.warm_items] = False
        st = veri.item_static.sort("item_idx")
        feats = np.stack([st[f].to_numpy().astype(np.int64) for f in OZELLIKLER], axis=1)   # (n_items, F)
        self.feats = torch.as_tensor(feats, device=self.device)
        d, std = c["d"], c["init_std"]

        def emb(n, dim):
            e = torch.nn.Embedding(n, dim).to(self.device)
            torch.nn.init.normal_(e.weight, std=std)
            return e

        self.user = emb(self.n_u, d)
        self.item_id = emb(self.n_i, d)
        self.item_id_b = emb(self.n_i, 1)
        params = [self.user, self.item_id, self.item_id_b]
        if self.hibrit:
            self.feat = torch.nn.ModuleList([emb(int(feats[:, k].max()) + 1, d) for k in range(len(OZELLIKLER))])
            self.feat_b = torch.nn.ModuleList([emb(int(feats[:, k].max()) + 1, 1) for k in range(len(OZELLIKLER))])
            params += [self.feat, self.feat_b]
        self.modules = torch.nn.ModuleList(params)
        self.opt = torch.optim.Adam(self.modules.parameters(), lr=c["lr"])
        self._item_cache = None

    # ---- ürün temsili ----
    def _item(self, items: torch.Tensor, keep_id: torch.Tensor | None = None):
        """keep_id: (B,) 0/1 -- kimlik kısmı tutulsun mu (id_drop / cold)."""
        v, b = self.item_id(items), self.item_id_b(items).squeeze(-1)
        if keep_id is not None:
            v, b = v * keep_id[:, None], b * keep_id
        if self.hibrit:
            f = self.feats[items]
            for k in range(len(OZELLIKLER)):
                v = v + self.feat[k](f[:, k])
                b = b + self.feat_b[k](f[:, k]).squeeze(-1)
        return v, b

    def _keep(self, items_np: np.ndarray, train: bool) -> torch.Tensor | None:
        if not self.hibrit:
            return None
        keep = ~self.is_cold[items_np]                                   # cold ürünün kimliği öğrenilmedi
        if train and self.c["id_drop"] > 0:
            keep &= self.rng.random(items_np.size) >= self.c["id_drop"]
        return torch.as_tensor(keep.astype(np.float32), device=self.device)

    def _negatives(self, users: np.ndarray) -> np.ndarray:
        neg = self.warm_items[self.rng.integers(0, self.warm_items.size, users.size)]
        keys = users * self.n_i + neg
        hit = self.pos_keys[np.clip(np.searchsorted(self.pos_keys, keys), 0, self.pos_keys.size - 1)] == keys
        if hit.any():
            neg[hit] = self.warm_items[self.rng.integers(0, self.warm_items.size, int(hit.sum()))]
        return neg

    def _bpr(self, u, p, n, train: bool):
        tu = torch.as_tensor(u, device=self.device)
        tp = torch.as_tensor(p, device=self.device)
        tn = torch.as_tensor(n, device=self.device)
        eu = self.user(tu)
        vp, bp = self._item(tp, self._keep(p, train))
        vn, bn = self._item(tn, self._keep(n, train))
        x = (eu * vp).sum(1) + bp - (eu * vn).sum(1) - bn
        loss = torch.nn.functional.softplus(-x).mean()
        reg = (eu.pow(2).sum() + vp.pow(2).sum() + vn.pow(2).sum()) / (2 * len(u))
        return loss, reg

    # ---- ModelArayuzu ----
    def initial_loss(self) -> float:
        with torch.no_grad():
            k = self.rng.choice(self.u.size, min(self.c["batch"], self.u.size), replace=False)
            loss, _ = self._bpr(self.u[k], self.i[k], self._negatives(self.u[k]), train=False)
        return float(loss)

    def n_softmax_classes(self):
        return None

    def fit_epoch(self, epoch: int) -> float:
        self._item_cache = None
        order = self.rng.permutation(self.u.size)
        tot, nb = 0.0, 0
        for s in range(0, order.size, self.c["batch"]):
            k = order[s:s + self.c["batch"]]
            loss, reg = self._bpr(self.u[k], self.i[k], self._negatives(self.u[k]), train=True)
            self.opt.zero_grad()
            (loss + self.c["l2"] * reg).backward()
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        return tot / max(nb, 1)

    def _all_items(self):
        if self._item_cache is None:
            with torch.no_grad():
                all_i = np.arange(self.n_i)
                self._item_cache = self._item(torch.as_tensor(all_i, device=self.device), self._keep(all_i, False))
        return self._item_cache

    def score_batch(self, cust_idx, item_idx):
        v, b = self._all_items()
        it = np.asarray(item_idx, dtype=np.int64)
        with torch.no_grad():
            eu = self.user(torch.as_tensor(np.asarray(cust_idx, dtype=np.int64), device=self.device))
            ti = torch.as_tensor(it, device=self.device)
            s = (eu @ v[ti].T + b[ti][None, :]).float().cpu().numpy()
        if not self.hibrit:
            cold = self.is_cold[it]
            if cold.any():
                s[:, cold] = COLD_SKOR
        return s

    def get_state(self):
        return copy.deepcopy(self.modules.state_dict())   # gerçek kopya (K28)

    def set_state(self, state) -> None:
        self.modules.load_state_dict(state)
        self._item_cache = None


def model_kur(veri, config, seed):
    return LightFM(veri, config, seed)
