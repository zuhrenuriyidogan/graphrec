"""MLP (NCF-tarzı) -- danışmanın istediği ek klasik model; Bölüm 3'teki 8 modelin dışında. Ortak şablonun
ModelArayuzu'na uyar. PyTorch.

Karşılaştırma için LightFM hibritle (model 2) aynı girdi ve eğitim düzeni; tek fark skor fonksiyonu:
- Müşteri vektörü: kimlik gömmesi (d).
- Ürün vektörü: kimlik + ürün tipi + departman + bölüm + renk grubu + desen gömmelerinin TOPLAMI (LightFM hibritle
  aynı; `item_static` `*_idx`, 0 = bilinmiyor, K12). Eğitimde kimlik kısmı id_drop olasılığıyla düşer (K39); cold
  üründe kimlik kısmı yoktur, ürün yalnızca özellikleriyle puanlanır: cold desteği S1.
- Skor = MLP([müşteri ; ürün]) + ürün sapması. MLP: katmanlar (ReLU + dropout), sonda tek çıktı. LightFM'deki iç
  çarpımın yerini öğrenilen doğrusal olmayan etkileşim alır (NCF'nin MLP kolu).
- Kayıp BPR (K25: başlangıçta ln 2; çıktı katmanı küçük başlatılır); mini-batch, her epoch karıştırma, her adımda
  yeni negatif (K20). Eğitim yalnızca `veri.train` (date < cut) tekil (müşteri, ürün) çiftleri.

Puanlama: ilk katman W·[u ; v] = W_u·u + W_v·v olarak ayrılır; W_v·v bütün ürünler için bir kez hesaplanır ve
ürünler parça parça işlenir (512 müşteri × 92 bin ürün × gizli boyut belleğe sığmaz).
Dropout yalnızca fit_epoch'ta açıktır; skor ve ilk kayıp eval kipinde (deterministik, K27).

Baz (LightFM hibritin baz ayarı + MLP katmanları): d64, katmanlar [128, 64], dropout 0,2, lr 2e-3, L2 1e-4,
id_drop 0,2, batch 8192, Adam.
Varyantlar (K31: baz + 4 + baz_tekrar): d128; lr 5e-3 (ikisi LightFM'le ortak); 3 katman [256, 128, 64];
dropout 0,5 (ikisi MLP'ye özgü). Ayarların durumu: AGENTS.md "Ekip kararları".
L2 (LightFM gibi) yalnızca batch'teki gömmelere uygulanır; MLP ağırlıklarını dropout düzenler.
"""

from __future__ import annotations

import copy
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministik cuBLAS (CUDA başlamadan önce)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

BAZ = {"d": 64, "katmanlar": [128, 64], "dropout": 0.2, "lr": 2e-3, "l2": 1e-4, "id_drop": 0.2, "batch": 8192,
       "init_std": 0.01}
# GPU'da gömme geri yayılımındaki atomik toplamalar aynı seed'le ~1e-7 fark üretir; deterministik algoritmalarla
# aynı seed birebir aynı sonucu verir (K32 eşiği gürültüden değil gerçek farktan gelsin; LightFM'de de baz = baz_tekrar).
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "d128": {"d": 128}, "lr5e-3": {"lr": 5e-3},
              "katman3": {"katmanlar": [256, 128, 64]}, "dropout0.5": {"dropout": 0.5}}
# Optuna arama alanı (Ekip kararları madde 10); katmanlar metin olarak örneklenir, ayar_coz listeye çevirir.
ARAMA_ALANI = {"d": ("kat", [32, 64, 128]), "katmanlar": ("kat", ["64-32", "128-64", "256-128", "256-128-64"]),
               "dropout": ("float", 0.0, 0.5), "lr": ("log", 5e-4, 1e-2), "l2": ("log", 1e-6, 1e-3),
               "id_drop": ("float", 0.0, 0.6)}


def ayar_coz(params: dict) -> dict:
    """Optuna parametreleri -> yapılandırma ('128-64' -> [128, 64])."""
    q = dict(params)
    if isinstance(q.get("katmanlar"), str):
        q["katmanlar"] = [int(x) for x in q["katmanlar"].split("-")]
    return q
OZELLIKLER = ["product_type_idx", "department_idx", "section_idx", "colour_group_idx", "graphical_appearance_idx"]
PARCA = 1 << 25            # puanlamada bir parçadaki (müşteri × ürün × ilk gizli boyut) eleman sayısı üst sınırı


class _Ag(torch.nn.Module):
    """[u ; v] -> skor. İlk katman iki parçalı (W_u, W_v); kalan katmanlar sıradan."""

    def __init__(self, d: int, katmanlar: list[int], dropout: float):
        super().__init__()
        h0 = katmanlar[0]
        self.wu = torch.nn.Linear(d, h0)
        self.wv = torch.nn.Linear(d, h0, bias=False)
        kat = []
        for a, b in zip(katmanlar[:-1], katmanlar[1:]):
            kat += [torch.nn.ReLU(), torch.nn.Dropout(dropout), torch.nn.Linear(a, b)]
        kat += [torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        self.gizli = torch.nn.Sequential(*kat)
        self.cikis = torch.nn.Linear(katmanlar[-1], 1)
        torch.nn.init.normal_(self.cikis.weight, std=1e-3)    # K25: başlangıç skorları ≈ 0 -> BPR ≈ ln 2
        torch.nn.init.zeros_(self.cikis.bias)

    def ciftler(self, eu: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
        """Eşleşmiş çiftler: eu, ev (B, d) -> (B,)."""
        return self.cikis(self.gizli(self.wu(eu) + self.wv(ev))).squeeze(-1)

    def matris(self, au: torch.Tensor, av: torch.Tensor) -> torch.Tensor:
        """Ön hesaplanmış ilk katman: au (B, h0) müşteri kısmı (bias dahil), av (I, h0) ürün kısmı -> (B, I)."""
        h = au[:, None, :] + av[None, :, :]
        b, i, h0 = h.shape
        return self.cikis(self.gizli(h.reshape(b * i, h0))).reshape(b, i)


class MLP:
    epoch_based = True
    loss_type = "bpr"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        self.c = c
        self.device = torch.device(c.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.use_deterministic_algorithms(True, warn_only=True)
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
        self.feat = torch.nn.ModuleList([emb(int(feats[:, k].max()) + 1, d) for k in range(len(OZELLIKLER))])
        self.feat_b = torch.nn.ModuleList([emb(int(feats[:, k].max()) + 1, 1) for k in range(len(OZELLIKLER))])
        self.ag = _Ag(d, list(c["katmanlar"]), c["dropout"]).to(self.device)
        self.modules = torch.nn.ModuleList([self.user, self.item_id, self.item_id_b, self.feat, self.feat_b, self.ag])
        self.opt = torch.optim.Adam(self.modules.parameters(), lr=c["lr"])
        self._item_cache = None

    # ---- ürün temsili (LightFM hibritle aynı) ----
    def _item(self, items: torch.Tensor, keep_id: torch.Tensor):
        """keep_id: (B,) 0/1 -- kimlik kısmı tutulsun mu (id_drop / cold)."""
        v = self.item_id(items) * keep_id[:, None]
        b = self.item_id_b(items).squeeze(-1) * keep_id
        f = self.feats[items]
        for k in range(len(OZELLIKLER)):
            v = v + self.feat[k](f[:, k])
            b = b + self.feat_b[k](f[:, k]).squeeze(-1)
        return v, b

    def _keep(self, items_np: np.ndarray, train: bool) -> torch.Tensor:
        keep = ~self.is_cold[items_np]                                   # cold ürünün kimliği öğrenilmedi
        if train and self.c["id_drop"] > 0:
            keep &= self.rng.random(items_np.size) >= self.c["id_drop"]
        return torch.as_tensor(keep.astype(np.float32), device=self.device)

    def _negatives(self, users: np.ndarray) -> np.ndarray:
        neg = self.warm_items[self.rng.integers(0, self.warm_items.size, users.size)]
        keys = users * self.n_i + neg
        hit = self.pos_keys[np.clip(np.searchsorted(self.pos_keys, keys), 0, self.pos_keys.size - 1)] == keys
        if hit.any():   # pozitifle çakışanları bir kez yeniden çek
            neg[hit] = self.warm_items[self.rng.integers(0, self.warm_items.size, int(hit.sum()))]
        return neg

    def _bpr(self, u, p, n, train: bool):
        tu = torch.as_tensor(u, device=self.device)
        tp = torch.as_tensor(p, device=self.device)
        tn = torch.as_tensor(n, device=self.device)
        eu = self.user(tu)
        vp, bp = self._item(tp, self._keep(p, train))
        vn, bn = self._item(tn, self._keep(n, train))
        x = self.ag.ciftler(eu, vp) + bp - self.ag.ciftler(eu, vn) - bn
        loss = torch.nn.functional.softplus(-x).mean()
        reg = (eu.pow(2).sum() + vp.pow(2).sum() + vn.pow(2).sum()) / (2 * len(u))
        return loss, reg

    # ---- ModelArayuzu ----
    def initial_loss(self) -> float:
        """K25: eğitimsiz BPR kaybı (ln 2 ≈ 0,693 beklenir); bir batch, güncelleme yok, dropout kapalı."""
        self.modules.eval()
        with torch.no_grad():
            k = self.rng.choice(self.u.size, min(self.c["batch"], self.u.size), replace=False)
            loss, _ = self._bpr(self.u[k], self.i[k], self._negatives(self.u[k]), train=False)
        return float(loss)

    def n_softmax_classes(self):
        return None

    def fit_epoch(self, epoch: int) -> float:
        self._item_cache = None
        self.modules.train()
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
        self.modules.eval()
        return tot / max(nb, 1)

    def _all_items(self):
        """Bütün ürünler için (ilk katmanın ürün kısmı W_v·v, ürün sapması); epoch ve set_state sonrası yenilenir."""
        if self._item_cache is None:
            self.modules.eval()
            with torch.no_grad():
                all_i = np.arange(self.n_i)
                v, b = self._item(torch.as_tensor(all_i, device=self.device), self._keep(all_i, False))
                self._item_cache = (self.ag.wv(v), b)
        return self._item_cache

    def score_batch(self, cust_idx, item_idx):
        av_all, b_all = self._all_items()
        it = torch.as_tensor(np.asarray(item_idx, dtype=np.int64), device=self.device)
        av, b = av_all[it], b_all[it]
        self.modules.eval()
        with torch.no_grad():
            au = self.ag.wu(self.user(torch.as_tensor(np.asarray(cust_idx, dtype=np.int64), device=self.device)))
            parca = max(1, PARCA // (au.shape[0] * au.shape[1]))
            s = torch.cat([self.ag.matris(au, av[j:j + parca]) for j in range(0, av.shape[0], parca)], dim=1)
            s = (s + b[None, :]).float().cpu().numpy()
        return s

    def get_state(self):
        return copy.deepcopy(self.modules.state_dict())   # gerçek kopya (K28)

    def set_state(self, state) -> None:
        self.modules.load_state_dict(state)
        self._item_cache = None


def model_kur(veri, config, seed):
    return MLP(veri, config, seed)
