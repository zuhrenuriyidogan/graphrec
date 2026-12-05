"""MLP-zaman: zaman bilgili MLP (Ekip kararları madde 11, kural belgesi K55-K56; danışmanın "zamanı kullanın" isteği).

`hm_model/mlp.py` aynen kullanılır (aynı ürün temsili, MLP skoru, BPR, dropout, deterministik algoritmalar). Üstüne
LightFM-zaman'la aynı iki zaman sinyali eklenir (tanımlar `hm_model/lightfm_zaman.py` ile aynı):
1. Yakın dönem ağırlığı (`tau`): her epoch'ta (müşteri, ürün) çiftleri w = exp(-yaş_gün / τ) ile orantılı olasılıkla
   (iadeli) çekilir; yaş_gün = çiftin eğitimdeki EN SON alışverişinden kesime gün (ALS ile aynı, madde 3).
   tau = None: çiftler eskisi gibi karıştırılır.
2. Mevsim (`mevsim` = "ay"): skora s(ürün, ay) = <A[ay], f(ürün)> + Σ_k B_k[ay, özellik_k(ürün)] eklenir (MLP
   çıktısına toplanan, ürün sapması gibi bir terim). f(ürün) = özellik gömmelerinin toplamı; A ve B_k L2'ye girer.
   Eğitim birimi (müşteri, ürün, ay) üçlüsüdür: farklı aylarda alınan ürün her ayıyla ayrı görülür, τ ağırlığı o
   aydaki son alışverişe göre. Tahminde ay = hedef haftasının ortası (cut + 3 gün), yalnızca kesim tarihinden (K27,
   K55).
3. Pooled readout (`readout` = "havuz"): müşteri vektörü = kimlik gömmesi + müşterinin eğitimdeki son HAVUZ_L (50)
   tekil ürününün temsillerinin ağırlıklı ortalaması, ağırlık a_j ∝ exp(-yaş_j/τ) (aynı τ; τ yoksa eşit). Eğitimde
   (müşteri, pozitif ürün) için pozitif ürün havuzdan çıkarılır (yoksa model "geçmişimdeki ürün" ezberler);
   tahminde de aynı tanım: (müşteri, aday) skorunda aday havuzda yer almaz (geçmişteki adaylar ayrıca yeniden
   puanlanır; ürün kendi vektörüyle bonus almaz). Ağırlıklar log ölçeğinde tutulur (eski müşteride float32'de
   sıfıra inmez). Yeni parametre yoktur, ana modelin gömmeleri havuzlanır. Geçmiş yalnızca `veri.train`
   (K55). id kipinde de tanımlıdır (kimlik gömmeleri havuzlanır).
Baz: tau = None, mevsim = "yok", readout = "yok" (deneme 0-1 = zamansız model); bu ayarda model `mlp.py` ile birebir aynıdır (testli).
Optuna tau {7, 14, 28, 56, yok}, mevsim {yok, ay} ve readout {yok, havuz} içinden arar.
"""

from __future__ import annotations

import hashlib
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hm_model import mlp as _A

ANA_DOSYA_SHA256 = "bdce5919e50e48f953576f557b5d45bd2a01a7a88f4b173fb041a24e20e1601e"
if hashlib.sha256(Path(_A.__file__).read_bytes()).hexdigest() != ANA_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/mlp.py değişmiş; mlp_zaman bu sürüme göre yazıldı (madde 11)")

TAU_ALANI = [7.0, 14.0, 28.0, 56.0, None]
MEVSIM_ALANI = ["yok", "ay"]
HEDEF_ORTA_GUN = 3          # hedef haftası [cut, cut+6]; tahmin ayı = cut + 3 günün ayı
BAZ = {**_A.BAZ, "tau": None, "mevsim": "yok", "readout": "yok"}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}}
READOUT_ALANI = ["yok", "havuz"]
LOO_PARCA = 4096           # tahminde havuzdan çıkarmalı yeniden puanlanan çift sayısı (parça)
HAVUZ_L = 50                # pooled readout: müşterinin eğitimdeki son 50 tekil ürünü (SASRec'in dizi boyu)
ARAMA_ALANI = {**_A.ARAMA_ALANI, "tau": ("kat", TAU_ALANI), "mevsim": ("kat", MEVSIM_ALANI),
               "readout": ("kat", READOUT_ALANI)}
ayar_coz = _A.ayar_coz


def zaman_agirligi(veri, u: np.ndarray, i: np.ndarray, tau) -> np.ndarray | None:
    """(u, i) sırasındaki çiftler için exp(-yaş/τ); τ yoksa None."""
    if tau is None:
        return None
    yas = (veri.train.group_by(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))
           .agg(pl.col("day_idx").min().alias("yas")).sort("cust_idx", "item_idx"))
    if not (np.array_equal(yas["cust_idx"].to_numpy(), u) and np.array_equal(yas["item_idx"].to_numpy(), i)):
        raise AssertionError("DUR: yaş tablosu çift sırasıyla eşleşmiyor")
    w = np.exp(-yas["yas"].to_numpy().astype(np.float64) / float(tau))
    return w / w.sum()


def ay_birimleri(veri):
    """Mevsim açıkken eğitim birimleri: tekil (müşteri, ürün, ay) üçlüleri, (cust_idx, item_idx, ay) sırasıyla.
    Aynı ürün aynı müşteriye farklı aylarda alındıysa her ay ayrı birimdir (ör. Aralık ve Ağustos); yaş_gün =
    o aydaki son alışverişten kesime gün. Dönüş: u, i, ay (0..11), yaş_gün."""
    t = veri.train
    if (t["date"] >= veri.cut).any():
        raise AssertionError("DUR (K26): kesimden sonra tarihli eğitim olayı")
    b = (t.group_by(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64),
                    (pl.col("date").dt.month().cast(pl.Int64) - 1).alias("ay"))
         .agg(pl.col("day_idx").min().alias("yas")).sort("cust_idx", "item_idx", "ay"))
    return (b["cust_idx"].to_numpy(), b["item_idx"].to_numpy(), b["ay"].to_numpy(),
            b["yas"].to_numpy().astype(np.float64))


def gecmis_havuzu(veri, n_u: int, L: int, tau):
    """Pooled readout geçmişi: her müşterinin eğitimdeki son L tekil ürünü (en yeni önce; eşitlikte item_idx) ve
    log-ağırlıkları -yaş_gün/τ (τ yoksa 0). Yalnızca `veri.train` (date < cut; K55). Dönüş: H (n_u, L) ürün,
    LW (n_u, L) float64 log-ağırlık (dolgu -inf). Ağırlık log ölçeğinde tutulur: exp(-yaş/τ) float32'de eski
    müşterilerde sıfıra iner (τ=7, yaş > ~600 gün); normalize ederken satır maksimumu çıkarılır (_havuz)."""
    t = veri.train
    if (t["date"] >= veri.cut).any():
        raise AssertionError("DUR (K26): kesimden sonra tarihli eğitim olayı")
    g = (t.group_by(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))
         .agg(pl.col("day_idx").min().alias("yas")).sort("cust_idx", "yas", "item_idx")
         .with_columns(pl.int_range(pl.len()).over("cust_idx").alias("r")).filter(pl.col("r") < L))
    u, r = g["cust_idx"].to_numpy(), g["r"].to_numpy()
    H = np.zeros((n_u, L), dtype=np.int64)
    LW = np.full((n_u, L), -np.inf, dtype=np.float64)
    H[u, r] = g["item_idx"].to_numpy()
    yas = g["yas"].to_numpy().astype(np.float64)
    LW[u, r] = 0.0 if tau is None else -yas / float(tau)
    return H, LW


def havuz_agirligi(LW: np.ndarray, H: np.ndarray, cikar: np.ndarray | None) -> np.ndarray:
    """Normalize havuz ağırlıkları a_j ∝ exp(LW_j) (satır toplamı 1; geçmişi boş satır 0). cikar: o satırda bu ürün
    havuzdan çıkarılır (puanlanan ürün; eğitimde ve tahminde aynı tanım)."""
    L = LW.copy()
    if cikar is not None:
        L[H == cikar[:, None]] = -np.inf
    m = L.max(1, keepdims=True)
    W = np.exp(L - np.where(np.isfinite(m), m, 0.0))
    s = W.sum(1, keepdims=True)
    return np.divide(W, s, out=np.zeros_like(W), where=s > 0).astype(np.float32)


def hedef_ayi(cut) -> int:
    """Tahmin ayı (0..11): hedef haftasının ortası. Yalnızca kesim tarihinden (K27, K55)."""
    return (cut + timedelta(days=HEDEF_ORTA_GUN)).month - 1


class MLPZaman(_A.MLP):
    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        if c["mevsim"] not in MEVSIM_ALANI:
            raise ValueError(f"mevsim {MEVSIM_ALANI} içinden olmalı")
        if c["readout"] not in READOUT_ALANI:
            raise ValueError(f"readout {READOUT_ALANI} içinden olmalı")
        super().__init__(veri, c, seed)
        self.mevsim = self.c["mevsim"] == "ay"
        if self.mevsim:      # eğitim birimleri (müşteri, ürün, ay) üçlüleri; negatifler için pozitif çiftler aynı
            self.u, self.i, self.ay, yas = ay_birimleri(veri)
            w = None if self.c["tau"] is None else np.exp(-yas / float(self.c["tau"]))
            self.w = None if w is None else w / w.sum()
        else:
            self.w = zaman_agirligi(veri, self.u, self.i, self.c["tau"])
        if self.mevsim:                                               # ana modelin parametrelerinden SONRA kurulur
            self.hedef_ay = hedef_ayi(veri.cut)
            self.n_k = [int(self.feats[:, k].max()) + 1 for k in range(len(_A.OZELLIKLER))]
            d, std = self.c["d"], self.c["init_std"]

            def emb(n, dim):
                e = torch.nn.Embedding(n, dim).to(self.device)
                torch.nn.init.normal_(e.weight, std=std)
                return e

            self.ay_vec = emb(12, d)                                              # A[ay]
            self.ay_b = torch.nn.ModuleList([emb(12 * n, 1) for n in self.n_k])   # B_k[ay, özellik]
            self.modules = torch.nn.ModuleList(list(self.modules) + [self.ay_vec, self.ay_b])
            self.opt = torch.optim.Adam(self.modules.parameters(), lr=self.c["lr"])
        self.readout = self.c["readout"] == "havuz"        # yeni parametre yok: ana modelin gömmeleri havuzlanır
        if self.readout:
            self.H, self.LW = gecmis_havuzu(veri, self.n_u, HAVUZ_L, self.c["tau"])

    def _sira(self) -> np.ndarray:
        n = self.u.size
        return self.rng.permutation(n) if self.w is None else self.rng.choice(n, size=n, replace=True, p=self.w)

    def _mevsim(self, items: torch.Tensor, ay: torch.Tensor) -> torch.Tensor:
        """s(ürün, ay) = <A[ay], özellik toplamı> + Σ_k B_k[ay, özellik_k]. ay: (B,) ya da skaler tensör."""
        f = self.feats[items]
        fv = sum(self.feat[k](f[:, k]) for k in range(len(_A.OZELLIKLER)))
        a = self.ay_vec(ay)
        s = (fv * a).sum(-1) if a.dim() == 2 else fv @ a
        for k, n in enumerate(self.n_k):
            s = s + self.ay_b[k](ay * n + f[:, k]).squeeze(-1)
        return s

    def _mevsim_l2(self, items: torch.Tensor, ay: torch.Tensor) -> torch.Tensor:
        """B_k[ay, özellik] sapmalarının kare toplamı (12 kat parametre, seyrek: L2'ye girer)."""
        f = self.feats[items]
        return sum(self.ay_b[k](ay * n + f[:, k]).pow(2).sum() for k, n in enumerate(self.n_k))

    def _havuz(self, users: np.ndarray, cikar: np.ndarray | None = None) -> torch.Tensor:
        """Pooled readout: müşterinin son ürünlerinin ağırlıklı ortalaması Σ a_j·v_j, a_j ∝ exp(-yaş_j/τ).
        cikar: puanlanan ürün havuzdan çıkarılır. Eğitimde pozitif ürün (yoksa model "geçmişimdeki ürün" ezberler);
        tahminde de geçmişteki aday kendi havuzunda yer almaz (score_batch, _gecmis_adaylari): tanım eğitimle aynı."""
        H = self.H[users]
        W = havuz_agirligi(self.LW[users], H, cikar)
        th = torch.as_tensor(H.reshape(-1), device=self.device)
        v, _ = self._item(th, torch.ones(th.numel(), device=self.device))
        v = v.view(H.shape[0], H.shape[1], -1)
        return (v * torch.as_tensor(W, device=self.device)[..., None]).sum(1)

    def _gecmis_adaylari(self, cu: np.ndarray, it: np.ndarray):
        """Tahminde müşterinin havuzunda olan adaylar: (satır, aday sütunu, ürün). Bu çiftlerde skor, ürün havuzdan
        çıkarılarak yeniden hesaplanır (eğitimdeki tanımla aynı; ürün kendi vektörüyle bonus almaz)."""
        pos = np.full(self.n_i, -1, dtype=np.int64)
        pos[it] = np.arange(it.size)
        H = self.H[cu]
        ok = np.isfinite(self.LW[cu]) & (pos[H] >= 0)
        r, j = np.nonzero(ok)
        return r, pos[H[r, j]], H[r, j]

    def _bpr_k(self, k: np.ndarray, train: bool):
        """k: birim indisleri. Mevsim ve readout kapalıyken ana modelin _bpr'ı (birebir aynı)."""
        u, p, n = self.u[k], self.i[k], self._negatives(self.u[k])
        if not self.mevsim and not self.readout:
            return self._bpr(u, p, n, train=train)
        tu = torch.as_tensor(u, device=self.device)
        tp = torch.as_tensor(p, device=self.device)
        tn = torch.as_tensor(n, device=self.device)
        e_id = self.user(tu)
        eu = e_id + self._havuz(u, cikar=p) if self.readout else e_id
        vp, bp = self._item(tp, self._keep(p, train))
        vn, bn = self._item(tn, self._keep(n, train))
        x = self.ag.ciftler(eu, vp) + bp - self.ag.ciftler(eu, vn) - bn
        reg = e_id.pow(2).sum() + vp.pow(2).sum() + vn.pow(2).sum()
        if self.mevsim:
            ay = torch.as_tensor(self.ay[k], device=self.device)
            x = x + self._mevsim(tp, ay) - self._mevsim(tn, ay)
            reg = reg + self.ay_vec(ay).pow(2).sum() + self._mevsim_l2(tp, ay) + self._mevsim_l2(tn, ay)
        loss = torch.nn.functional.softplus(-x).mean()
        return loss, reg / (2 * len(u))

    def initial_loss(self) -> float:
        """K25: eğitimsiz BPR kaybı (ln 2 ≈ 0,693 beklenir); bir batch, güncelleme yok, dropout kapalı."""
        self.modules.eval()
        with torch.no_grad():
            k = self.rng.choice(self.u.size, min(self.c["batch"], self.u.size), replace=False)
            loss, _ = self._bpr_k(k, train=False)
        return float(loss)

    def fit_epoch(self, epoch: int) -> float:
        self._item_cache = None
        self.modules.train()
        order = self._sira()
        tot, nb = 0.0, 0
        for s in range(0, order.size, self.c["batch"]):
            loss, reg = self._bpr_k(order[s:s + self.c["batch"]], train=True)
            self.opt.zero_grad()
            (loss + self.c["l2"] * reg).backward()
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        self.modules.eval()
        return tot / max(nb, 1)

    def _all_items(self):
        if self._item_cache is None and self.mevsim:
            self.modules.eval()
            with torch.no_grad():
                all_i = np.arange(self.n_i)
                ti = torch.as_tensor(all_i, device=self.device)
                v, b = self._item(ti, self._keep(all_i, False))
                b = b + self._mevsim(ti, torch.tensor(self.hedef_ay, device=self.device))
                self._item_cache = (self.ag.wv(v), b)
        return super()._all_items()

    def score_batch(self, cust_idx, item_idx):
        if not self.readout:
            return super().score_batch(cust_idx, item_idx)
        av_all, b_all = self._all_items()
        it = torch.as_tensor(np.asarray(item_idx, dtype=np.int64), device=self.device)
        av, b = av_all[it], b_all[it]
        cu = np.asarray(cust_idx, dtype=np.int64)
        self.modules.eval()
        with torch.no_grad():
            e_id = self.user(torch.as_tensor(cu, device=self.device))
            au = self.ag.wu(e_id + self._havuz(cu))
            parca = max(1, _A.PARCA // (au.shape[0] * au.shape[1]))
            s = torch.cat([self.ag.matris(au, av[j:j + parca]) for j in range(0, av.shape[0], parca)], dim=1)
            s = s + b[None, :]
            r, c, h = self._gecmis_adaylari(cu, np.asarray(item_idx, dtype=np.int64))
            for a in range(0, r.size, LOO_PARCA):
                rr, cc, hh = r[a:a + LOO_PARCA], c[a:a + LOO_PARCA], h[a:a + LOO_PARCA]
                th = torch.as_tensor(hh, device=self.device)
                e = e_id[torch.as_tensor(rr, device=self.device)] + self._havuz(cu[rr], cikar=hh)
                x = self.ag.cikis(self.ag.gizli(self.ag.wu(e) + av_all[th])).squeeze(-1)
                s[torch.as_tensor(rr, device=self.device), torch.as_tensor(cc, device=self.device)] = x + b_all[th]
            s = s.float().cpu().numpy()
        return s


def model_kur(veri, config, seed):
    return MLPZaman(veri, config, seed)
