"""GraphSAGE (Bölüm 3, model 7) -- ortak şablonun ModelArayuzu'na uyar. PyTorch (torch_geometric gerekmez).

Heterojen graf (Bölüm 3 notu): düğümler müşteri, ürün ve özellik (ürün tipi, departman, renk grubu, desen, bölüm,
giysi grubu; `item_static` `*_idx`, 0 = bilinmiyor -> kenar yok, K12). Kenarlar: müşteri-ürün (yalnızca eğitim
dönemindeki tekil çiftler, `veri.train`, date < cut) ve ürün-özellik (`item_static`).
- Katman (ortalama toplayıcı, tür başına ayrı ağırlık):
  h_c' = σ(W_c h_c + W_ci ort_{i∈N(c)} h_i)
  h_i' = σ(W_i h_i + W_ic ort_{c∈N(i)} h_c + W_if ort_{f∈F(i)} h_f)
  h_f' = σ(W_f h_f + W_fi ort_{i∈N(f)} h_i);  son katmanda σ yok (ReLU ara katmanlarda).
- Başlangıç: müşteri kimlik gömmesi; ürün kimlik gömmesi × keep (eğitimde id_drop ile düşer, K39; cold üründe 0);
  özellik düğümü gömmesi. Cold ürünün müşteri kenarı yoktur, temsili özellik kenarlarından gelir: cold desteği S1.
- Skor = <h_c, h_i>; kayıp BPR + L2 (batch'teki başlangıç gömmeleri), mini-batch, her epoch karıştırma, her adımda
  yeni negatif (K20); her adımda graf baştan yayılır (LightGCN gibi). K25: ilk kayıp ln 2.
- Tam veri (K51/K52) için de aynı kod: yayılım seyrek matris çarpımıdır, bellek düğüm sayısıyla doğrusal.
- Belirlenimcilik: deterministik algoritmalar (warn_only) ve geri yayılımda önceden kurulmuş Aᵀ; CPU'da aynı seed
  birebir aynı. GPU'da seyrek çarpım yüzünden küçük fark olabilir (Hücre 2b raporlar, K32 eşiği ölçer).

Zaman (K56 f-g, `hm_model/zaman.py`'deki ortak tanımlarla):
1. `tau`: eğitim birimleri exp(-yaş_gün/τ) ile orantılı olasılıkla, iadeli çekilir (K56 a). None: düz karıştırma.
2. `mevsim` = "ay": skora <A[ay], özellik gömmeleri toplamı> + Σ_k B_k[ay, özellik_k] eklenir (K56 b; özellik
   gömmesi = özellik düğümünün başlangıç gömmesi); eğitim birimi (müşteri, ürün, ay), tahminde ay = cut + 3 gün;
   A ve B_k L2'ye girer.
3. `readout` = "havuz": müşteri-ürün kenarlarının ortalaması exp(-yaş_gün/τ) ağırlıklı olur (LightGCN-zaman ile aynı
   tanım, K56 c); τ = None iken etkisizdir.
Baz zamanlıdır (K56 d-f, v1.5): Bölüm 3'ün bazı + tau 14, mevsim ay, readout havuz (`zaman.BAZ_ZAMAN`); ayarda
yalnızca tau {7, 14, 28, 56} aranır, mevsim ve readout her zaman açıktır. Kapalı seçenekler yalnızca birim testindedir.

Baz (Bölüm 3): d64, 2 katman, id_drop 0,2, BPR. Belgede olmayanlar (madde 12, LightGCN ile aynı): L2 1e-4, Adam
lr 1e-3, batch 8192. Varyantlar: id_drop 0,5; reg (L2) 1e-3; d128; 1 katman.
"""

from __future__ import annotations

import copy
import hashlib
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hm_model import zaman as Z

warnings.filterwarnings("ignore", message="Sparse (CSR tensor support|invariant checks)")

ZAMAN_DOSYA_SHA256 = "a8b518a6926b60710e37d6802c2a47f229ab51dd3e98ae172408c563ec1fed48"
if hashlib.sha256(Path(Z.__file__).read_bytes()).hexdigest() != ZAMAN_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/zaman.py değişmiş; ZAMAN_DOSYA_SHA256'yı güncelleyin (K56 g)")

OZELLIKLER = ["product_type_idx", "department_idx", "colour_group_idx", "graphical_appearance_idx", "section_idx",
              "garment_group_idx"]
BAZ = {"d": 64, "katman": 2, "id_drop": 0.2, "l2": 1e-4, "lr": 1e-3, "batch": 8192, "init_std": 0.1,
       **Z.BAZ_ZAMAN}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "id_drop0.5": {"id_drop": 0.5}, "l2_1e-3": {"l2": 1e-3}, "d128": {"d": 128},
              "katman1": {"katman": 1}}
# Optuna arama alanı (Ekip kararları madde 10): baz, Bölüm 3'teki 4 varyant ve zaman seçenekleri (K56 f) alanın içinde.
ARAMA_ALANI = {"d": ("kat", [32, 64, 128]), "katman": ("kat", [1, 2, 3]), "id_drop": ("float", 0.0, 0.6),
               "l2": ("log", 1e-5, 1e-2), "lr": ("log", 3e-4, 1e-2), "tau": ("kat", Z.TAU_ALANI)}


class _SpMM(torch.autograd.Function):
    """Y = A·X; geri yayılım önceden kurulmuş Aᵀ (CSR) ile: torch'un seyrek geri yayılımı paralel toplama yaptığı için aynı
    seed iki koşuda farklı sonuç veriyordu (CPU'da da); satır paralel CSR çarpımı belirlenimcidir."""

    @staticmethod
    def forward(ctx, A, AT, X):
        ctx.AT = AT
        return torch.sparse.mm(A, X)

    @staticmethod
    def backward(ctx, G):
        return None, None, torch.sparse.mm(ctx.AT, G)


class _Seyrek:
    """Ortalama matrisi ve transpozu (geri yayılım için)."""

    def __init__(self, r, c, val, n_r, n_c, dev):
        idx = torch.from_numpy(np.vstack([r, c]))
        v = torch.from_numpy(val).float()
        self.A = torch.sparse_coo_tensor(idx, v, (n_r, n_c)).coalesce().to_sparse_csr().to(dev)
        self.AT = torch.sparse_coo_tensor(idx.flip(0), v, (n_c, n_r)).coalesce().to_sparse_csr().to(dev)

    def __matmul__(self, X):
        return _SpMM.apply(self.A, self.AT, X)


def _ort_matris(r: np.ndarray, c: np.ndarray, lw: np.ndarray | None, n_r: int, n_c: int, dev) -> "_Seyrek":
    """Satır normalize seyrek matris (ortalama toplayıcı). lw: kenar log-ağırlığı (None = eşit); satır maksimumu
    çıkarılarak float64'te normalize edilir (eski kenarlar sıfıra inse de satır toplamı 1 kalır)."""
    if lw is None:
        w = np.ones(r.size)
    else:
        m = np.full(n_r, -np.inf)
        np.maximum.at(m, r, lw)
        w = np.exp(lw - m[r])
    s = np.bincount(r, weights=w, minlength=n_r)
    return _Seyrek(r, c, w / s[r], n_r, n_c, dev)


class _Katman(torch.nn.Module):
    def __init__(self, d: int):
        super().__init__()
        L = lambda: torch.nn.Linear(d, d, bias=False)  # noqa: E731
        self.c_self, self.c_i = L(), L()
        self.i_self, self.i_c, self.i_f = L(), L(), L()
        self.f_self, self.f_i = L(), L()

    def forward(self, hc, hi, hf, A_ci, A_ic, A_if, A_fi, son: bool):
        c = self.c_self(hc) + self.c_i(A_ci @ hi)
        i = self.i_self(hi) + self.i_c(A_ic @ hc) + self.i_f(A_if @ hf)
        f = self.f_self(hf) + self.f_i(A_fi @ hi)
        if not son:
            c, i, f = torch.relu(c), torch.relu(i), torch.relu(f)
        return c, i, f


class GraphSAGE:
    epoch_based = True
    loss_type = "bpr"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        Z.secenek_kontrolu(c)
        self.c = c
        self.device = torch.device(c.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        # Aynı seed: CPU'da birebir aynı (deterministik algoritmalar; ölçüldü: kapalıyken CPU'da da kayıplar farklı).
        # warn_only: CUDA'da seyrek çarpımın deterministik sürümü yoksa koşu durmaz (Hücre 2b farkı raporlar).
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_u, self.n_i = veri.n_customers, veri.n_items
        dev, d, std = self.device, c["d"], c["init_std"]
        pairs = (veri.train.group_by(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))
                 .agg(pl.col("day_idx").min().alias("yas")).sort("cust_idx", "item_idx"))   # deterministik (K27)
        pu, pi = pairs["cust_idx"].to_numpy(), pairs["item_idx"].to_numpy()
        self.pos_keys = np.sort(pu * self.n_i + pi)
        self.warm_items = np.unique(pi)
        self.is_cold = np.ones(self.n_i, dtype=bool)
        self.is_cold[self.warm_items] = False

        # ---- graf ----
        st = veri.item_static.sort("item_idx")
        feats = np.stack([st[f].to_numpy().astype(np.int64) for f in OZELLIKLER], axis=1)
        self.feats = torch.as_tensor(feats, device=dev)
        self.n_k = [int(feats[:, k].max()) + 1 for k in range(len(OZELLIKLER))]
        ofs = np.r_[0, np.cumsum(self.n_k)]
        fi, fk = np.nonzero(feats > 0)                                          # 0 = bilinmiyor: kenar yok (K12)
        fn = ofs[fk] + feats[fi, fk]
        n_f = int(ofs[-1])
        self.readout = c["readout"] == "havuz"
        lw = -pairs["yas"].to_numpy().astype(np.float64) / float(c["tau"]) \
            if (self.readout and c["tau"] is not None) else None
        self.A_ci = _ort_matris(pu, pi, lw, self.n_u, self.n_i, dev)
        self.A_ic = _ort_matris(pi, pu, lw, self.n_i, self.n_u, dev)
        self.A_if = _ort_matris(fi, fn, None, self.n_i, n_f, dev)
        self.A_fi = _ort_matris(fn, fi, None, n_f, self.n_i, dev)

        def emb(n, dim, s=std):
            e = torch.nn.Embedding(n, dim).to(dev)
            torch.nn.init.normal_(e.weight, std=s)
            return e

        self.user = emb(self.n_u, d)
        self.item_id = emb(self.n_i, d)
        self.feat = torch.nn.ModuleList([emb(n, d) for n in self.n_k])          # özellik düğümleri (tür başına)
        self.katmanlar = torch.nn.ModuleList([_Katman(d) for _ in range(c["katman"])]).to(dev)
        mods = [self.user, self.item_id, self.feat, self.katmanlar]

        # ---- eğitim birimleri ve zaman (K56) ----
        self.u, self.i = pu, pi
        self.mevsim = c["mevsim"] == "ay"
        if self.mevsim:
            self.u, self.i, self.ay, yas = Z.ay_birimleri(veri)
            w = None if c["tau"] is None else np.exp(-yas / float(c["tau"]))
            self.w = None if w is None else w / w.sum()
            self.hedef_ay = Z.hedef_ayi(veri.cut)
            self.ay_vec = emb(12, d, 0.01)                                      # A[ay]; küçük başlangıç (K25)
            self.ay_b = torch.nn.ModuleList([emb(12 * n, 1, 0.01) for n in self.n_k])   # B_k[ay, özellik]
            mods += [self.ay_vec, self.ay_b]
        else:
            self.w = Z.zaman_agirligi(veri, self.u, self.i, c["tau"])
        self.modules = torch.nn.ModuleList(mods)
        self.opt = torch.optim.Adam(self.modules.parameters(), lr=c["lr"])
        self._final = None

    # ---- yayılım ----
    def _keep(self, train: bool) -> torch.Tensor:
        keep = ~self.is_cold
        if train and self.c["id_drop"] > 0:
            keep = keep & (self.rng.random(self.n_i) >= self.c["id_drop"])
        return torch.as_tensor(keep.astype(np.float32), device=self.device)

    def _propagate(self, train: bool):
        hc = self.user.weight
        hi = self.item_id.weight * self._keep(train)[:, None]
        hf = torch.cat([e.weight for e in self.feat])
        n = len(self.katmanlar)
        for j, k in enumerate(self.katmanlar):
            hc, hi, hf = k(hc, hi, hf, self.A_ci, self.A_ic, self.A_if, self.A_fi, son=j == n - 1)
        return hc, hi

    def _negatives(self, users: np.ndarray) -> np.ndarray:
        neg = self.warm_items[self.rng.integers(0, self.warm_items.size, users.size)]
        keys = users * self.n_i + neg
        hit = self.pos_keys[np.clip(np.searchsorted(self.pos_keys, keys), 0, self.pos_keys.size - 1)] == keys
        if hit.any():   # pozitifle çakışanları bir kez yeniden çek
            neg[hit] = self.warm_items[self.rng.integers(0, self.warm_items.size, int(hit.sum()))]
        return neg

    def _mevsim(self, items: torch.Tensor, ay: torch.Tensor) -> torch.Tensor:
        return Z.ZamanKarisimi._mevsim(self, items, ay)                         # K56 g: ortak tanım

    def _bpr(self, k: np.ndarray, train: bool):
        hc, hi = self._propagate(train)
        u, p = self.u[k], self.i[k]
        n = self._negatives(u)
        tu, tp, tn = (torch.as_tensor(a, device=self.device) for a in (u, p, n))
        x = (hc[tu] * hi[tp]).sum(1) - (hc[tu] * hi[tn]).sum(1)
        reg = self.user(tu).pow(2).sum() + self.item_id(tp).pow(2).sum() + self.item_id(tn).pow(2).sum()
        if self.mevsim:
            ay = torch.as_tensor(self.ay[k], device=self.device)
            x = x + self._mevsim(tp, ay) - self._mevsim(tn, ay)
            reg = reg + self.ay_vec(ay).pow(2).sum() + Z.ZamanKarisimi._mevsim_l2(self, tp, ay) \
                + Z.ZamanKarisimi._mevsim_l2(self, tn, ay)
        loss = torch.nn.functional.softplus(-x).mean()
        return loss, reg / (2 * len(u))

    # ---- ModelArayuzu ----
    def initial_loss(self) -> float:
        """K25: eğitimsiz BPR kaybı (ln 2 ≈ 0,693 beklenir); bir batch, güncelleme yok."""
        with torch.no_grad():
            k = self.rng.choice(self.u.size, min(self.c["batch"], self.u.size), replace=False)
            loss, _ = self._bpr(k, train=False)
        return float(loss)

    def n_softmax_classes(self):
        return None

    def fit_epoch(self, epoch: int) -> float:
        self._final = None
        n = self.u.size
        order = self.rng.permutation(n) if self.w is None else self.rng.choice(n, size=n, replace=True, p=self.w)
        tot, nb = 0.0, 0
        for s in range(0, order.size, self.c["batch"]):
            loss, reg = self._bpr(order[s:s + self.c["batch"]], train=True)
            self.opt.zero_grad()
            (loss + self.c["l2"] * reg).backward()
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        return tot / max(nb, 1)

    def _final_emb(self):
        if self._final is None:
            with torch.no_grad():
                hc, hi = self._propagate(False)
                b = (self._mevsim(torch.arange(self.n_i, device=self.device),
                                  torch.tensor(self.hedef_ay, device=self.device)) if self.mevsim
                     else torch.zeros(self.n_i, device=self.device))
                self._final = (hc, hi, b)
        return self._final

    def score_batch(self, cust_idx, item_idx):
        hc, hi, b = self._final_emb()
        uu = torch.as_tensor(np.asarray(cust_idx, dtype=np.int64), device=self.device)
        ii = torch.as_tensor(np.asarray(item_idx, dtype=np.int64), device=self.device)
        with torch.no_grad():
            return (hc[uu] @ hi[ii].T + b[ii][None, :]).float().cpu().numpy()

    def get_state(self):
        return copy.deepcopy(self.modules.state_dict())   # gerçek kopya (K28)

    def set_state(self, state) -> None:
        self.modules.load_state_dict(state)
        self._final = None


def model_kur(veri, config, seed):
    return GraphSAGE(veri, config, seed)
