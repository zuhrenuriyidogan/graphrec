"""Two-Tower (Bölüm 3, model 8) -- ortak şablonun ModelArayuzu'na uyar. PyTorch.

Ürün kulesi (S1, K39): ürün tipi + departman + renk grubu + desen + bölüm + giysi grubu gömmeleri + fiyat bandı
gömmesi + göreli fiyat (log rel_price, doğrusal) + (kip "featid") kimlik gömmesi; toplam -> 2 katmanlı MLP -> L2
normalize. Eğitimde kimlik kısmı id_drop olasılığıyla düşer; cold üründe kimlik yoktur (yalnızca özellikler).
Fiyat bandı (Ekip kararları madde 12): pencerenin kendi `item_dyn.price_mean`'inin (K13, yalnızca eğitim dönemi)
10 eşit dilimi (ondalıklar bütün ürünler üzerinden, her pencerede yeniden). Göreli fiyat = log(`rel_price`).
Kullanıcı kulesi: müşterinin son 20 olayı (en yeni önce) AYNI ürün kulesinden geçer, yakın geçmiş ağırlıklı ortalama
(ağırlık γ^sıra, sıra 0 = en yeni) + geçmiş uzunluğu gömmesi (alışveriş günü sayısı kovaları 1, 2-4, 5-9, 10-19,
20+) -> 2 katmanlı MLP -> L2 normalize. Kullanıcı kimliği yoktur.
Skor = <u, v> / sıcaklık (Bölüm 3'teki "τ 0,1"; zamanın τ'suyla karışmasın diye `sicaklik`).
Kayıp: sampled softmax + logQ (K29 ile aynı örnekleyici: batch hedefleri + n_train^0,75 ile 4096 negatif); aynı ürünün
negatif kopyası maskelenir. K25 (madde 12): ilk kayıp sıcak havuzun tamamında softmax, beklenen ln(sıcak ürün).

Eğitim birimi tekil (müşteri, ürün) çifti (K56 f: çift tabanlı model). Puanlanan ürün kullanıcı kulesinin
geçmişinden ÇIKARILIR: eğitimde pozitif ürün (ezber olmaz), tahminde aday (geçmişteki aday kendi vektörüyle bonus
almaz); K56 (c)/(g) ile aynı tanım, `zaman.havuz_agirligi` (ürünün bütün tekrarları çıkar, öbür olaylar sıralarını
ve γ^sıra ağırlıklarını korur, ağırlıklar yeniden normalize edilir).

Zaman (K56 f-g, `hm_model/zaman.py`'deki ortak tanımlarla):
1. `tau`: birimler exp(-yaş_gün/τ) ile orantılı olasılıkla, iadeli çekilir (K56 a). None: düz karıştırma.
2. `mevsim` = "ay": skora <A[ay], özellik gömmeleri toplamı> + Σ_k B_k[ay, özellik_k] eklenir (K56 b); eğitim birimi
   (müşteri, ürün, ay), tahminde ay = cut + 3 gün. A ve B_k AdamW ağırlık sönümüyle düzenlenir.
3. `readout` = "havuz": kullanıcı kulesinin geçmişi K56 (c) havuzu olur: son 50 tekil ürün, ağırlık exp(-yaş/τ)
   (τ yoksa eşit). "yok": Bölüm 3'ün son 20 olayı ve γ ağırlığı.
Baz zamanlıdır (K56 d-f, v1.5): Bölüm 3'ün bazı + tau 14, mevsim ay, readout havuz (`zaman.BAZ_ZAMAN`); ayarda
yalnızca tau {7, 14, 28, 56} aranır, mevsim ve readout her zaman açıktır. Readout her zaman açık olduğu için
kullanıcı geçmişi hep K56 (c) havuzudur ve γ (son 20 olayın γ^sıra ağırlığı) kullanılmaz: γ ve Bölüm 3'ün iki γ
varyantı (0,95; 0,7) arama alanından çıkarıldı (etkisiz parametre aranmaz). Kapalı seçenekler yalnızca birim
testindedir (orada γ yolu da test edilir).

Baz (Bölüm 3): d64, sıcaklık 0,1, γ 0,85, id_drop 0,2, sampled softmax + logQ. Belgede olmayanlar (madde 12): AdamW
lr 1e-3, wd 0,01 (dizi modelleri tabanı), batch 2048. Varyantlar: sıcaklık 0,05; d128 (γ 0,95 ve γ 0,7 readout yüzünden etkisiz, yukarıda).
İki sürüm: kip "featid" (ayar bütçesi) ve "feat" (kimliksiz; ablation A2, featid'in seçtiği ayarla, bütçe dışı).
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hm_model import dizi as D
from hm_model import zaman as Z

ZAMAN_DOSYA_SHA256 = "a8b518a6926b60710e37d6802c2a47f229ab51dd3e98ae172408c563ec1fed48"
if hashlib.sha256(Path(Z.__file__).read_bytes()).hexdigest() != ZAMAN_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/zaman.py değişmiş; ZAMAN_DOSYA_SHA256'yı güncelleyin (K56 g)")

OZELLIKLER = ["product_type_idx", "department_idx", "colour_group_idx", "graphical_appearance_idx", "section_idx",
              "garment_group_idx"]
FIYAT_BANDI = 10
GECMIS = 20
GUN_KOVALARI = [1, 2, 5, 10, 20]       # alışveriş günü sayısı kovaları (şablonun HIST_BUCKETS'ı); 0 = geçmişsiz
BAZ = {"kip": "featid", "d": 64, "sicaklik": 0.1, "gamma": 0.85, "id_drop": 0.2, "lr": 1e-3, "wd": 0.01,
       "batch": 2048, "init_std": 0.05, **Z.BAZ_ZAMAN}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "sicaklik0.05": {"sicaklik": 0.05}, "d128": {"d": 128}}
# Optuna arama alanı (Ekip kararları madde 10): baz ve Bölüm 3'ün etkili varyantları alanın içinde; zaman (K56 d, v1.5)
# yalnızca τ'nun değeri. γ yok: readout her zaman açık, γ kullanılmaz.
ARAMA_ALANI = {"d": ("kat", [32, 64, 128]), "sicaklik": ("log", 0.03, 0.3), "id_drop": ("float", 0.0, 0.6),
               "lr": ("log", 3e-4, 3e-3), "tau": ("kat", Z.TAU_ALANI)}


class _Kule(torch.nn.Module):
    def __init__(self, d_in: int, d: int):
        super().__init__()
        self.ag = torch.nn.Sequential(torch.nn.Linear(d_in, d), torch.nn.ReLU(), torch.nn.Linear(d, d))
        torch.nn.init.normal_(self.ag[2].weight, std=1e-3)   # K25: başlangıçta çıktılar ≈ sapma, skorlar ≈ eşit

    def forward(self, x):
        return torch.nn.functional.normalize(self.ag(x), dim=-1)


class TwoTower:
    epoch_based = True
    loss_type = "softmax"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        if c["kip"] not in ("featid", "feat"):
            raise ValueError("kip 'featid' ya da 'feat' olmalı")
        Z.secenek_kontrolu(c)
        self.c = c
        self.device = torch.device(c.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_u, self.n_i = veri.n_customers, veri.n_items
        self.D = D.Diziler(veri)                    # K29 örnekleyicisi (negatifler, logQ, sıcak havuz)
        self.is_cold = self.D.is_cold
        dev, d, std = self.device, c["d"], c["init_std"]

        # ---- ürün girdileri (item_static + bu pencerenin item_dyn'i, K13/K14) ----
        st = veri.item_static.sort("item_idx")
        feats = np.stack([st[f].to_numpy().astype(np.int64) for f in OZELLIKLER], axis=1)
        dyn = veri.item_dyn.sort("item_idx")
        fiyat = dyn["price_mean"].to_numpy().astype(np.float64)
        sinir = np.quantile(fiyat, np.arange(1, FIYAT_BANDI) / FIYAT_BANDI)
        self.feats = torch.as_tensor(feats, device=dev)
        self.band = torch.as_tensor(np.searchsorted(sinir, fiyat, side="right"), device=dev)
        self.rel = torch.as_tensor(np.log(dyn["rel_price"].to_numpy().astype(np.float64)), dtype=torch.float32,
                                   device=dev)[:, None]

        def emb(n, dim):
            e = torch.nn.Embedding(n, dim).to(dev)
            torch.nn.init.normal_(e.weight, std=std)
            return e

        self.n_k = [int(feats[:, k].max()) + 1 for k in range(len(OZELLIKLER))]
        self.feat = torch.nn.ModuleList([emb(n, d) for n in self.n_k])
        self.band_emb = emb(FIYAT_BANDI, d)
        self.rel_lin = torch.nn.Linear(1, d, bias=False).to(dev)
        self.item_id = emb(self.n_i, d)
        self.len_emb = emb(len(GUN_KOVALARI) + 1, d)
        self.urun_kule = _Kule(d, d).to(dev)
        self.kul_kule = _Kule(2 * d, d).to(dev)
        mods = [self.feat, self.band_emb, self.rel_lin, self.item_id, self.len_emb, self.urun_kule, self.kul_kule]

        # ---- eğitim birimleri ve zaman (K56) ----
        pairs = (veri.train.select(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))
                 .unique().sort("cust_idx", "item_idx"))                       # deterministik sıra (K27)
        self.u, self.i = pairs["cust_idx"].to_numpy(), pairs["item_idx"].to_numpy()
        self.mevsim = c["mevsim"] == "ay"
        if self.mevsim:
            self.u, self.i, self.ay, yas = Z.ay_birimleri(veri)
            w = None if c["tau"] is None else np.exp(-yas / float(c["tau"]))
            self.w = None if w is None else w / w.sum()
            self.hedef_ay = Z.hedef_ayi(veri.cut)
            self.ay_vec = emb(12, d)                                            # A[ay]
            self.ay_b = torch.nn.ModuleList([emb(12 * n, 1) for n in self.n_k]) # B_k[ay, özellik]
            mods += [self.ay_vec, self.ay_b]
        else:
            self.w = Z.zaman_agirligi(veri, self.u, self.i, c["tau"])
        self.readout = c["readout"] == "havuz"
        if self.readout:
            self.H, self.LW = Z.gecmis_havuzu(veri, self.n_u, Z.HAVUZ_L, c["tau"])
        else:
            self.H, self.LW = self._son_olaylar(veri, GECMIS, c["gamma"])
        gun = veri.train.group_by(pl.col("cust_idx").cast(pl.Int64)).agg(pl.col("date").n_unique().alias("g"))
        ng = np.zeros(self.n_u, dtype=np.int64)
        ng[gun["cust_idx"].to_numpy()] = gun["g"].to_numpy()
        self.kova = np.searchsorted(GUN_KOVALARI, ng, side="right")             # 0 = geçmişsiz, 1..5
        self.modules = torch.nn.ModuleList(mods)
        self.opt = torch.optim.AdamW(self.modules.parameters(), lr=c["lr"], weight_decay=c["wd"])
        self._item_cache = None

    @staticmethod
    def _son_olaylar(veri, L: int, gamma: float):
        """Bölüm 3 kullanıcı girdisi: son L olay (en yeni önce: date, ord_key azalan) ve log-ağırlık sıra·log γ."""
        g = (veri.train.select(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64), "date", "ord_key")
             .sort(["cust_idx", "date", "ord_key", "item_idx"], descending=[False, True, True, False])
             .with_columns(pl.int_range(pl.len()).over("cust_idx").alias("r")).filter(pl.col("r") < L))
        u, r = g["cust_idx"].to_numpy(), g["r"].to_numpy()
        H = np.zeros((veri.n_customers, L), dtype=np.int64)
        LW = np.full((veri.n_customers, L), -np.inf)
        H[u, r] = g["item_idx"].to_numpy()
        LW[u, r] = r * np.log(gamma)
        return H, LW

    # ---- kuleler ----
    def _item(self, items: torch.Tensor, keep_id: torch.Tensor):
        """Ürün kulesi çıktısı (normalize) ve sapmasız özellik toplamı (mevsim için ortak tanım)."""
        f = self.feats[items]
        x = sum(self.feat[k](f[:, k]) for k in range(len(OZELLIKLER)))
        x = x + self.band_emb(self.band[items]) + self.rel_lin(self.rel[items])
        if self.c["kip"] == "featid":
            x = x + self.item_id(items) * keep_id[:, None]
        return self.urun_kule(x), None

    def _keep(self, items_np: np.ndarray, train: bool) -> torch.Tensor:
        keep = ~self.is_cold[items_np]
        if train and self.c["id_drop"] > 0:
            keep &= self.rng.random(items_np.size) >= self.c["id_drop"]
        return torch.as_tensor(keep.astype(np.float32), device=self.device)

    def _kullanici(self, users: np.ndarray, cikar: np.ndarray | None) -> torch.Tensor:
        H = self.H[users]
        W = torch.as_tensor(Z.havuz_agirligi(self.LW[users], H, cikar), device=self.device)
        th = torch.as_tensor(H.reshape(-1), device=self.device)
        v, _ = self._item(th, torch.ones(th.numel(), device=self.device))       # geçmiş ürünleri sıcak
        pool = (v.view(H.shape[0], H.shape[1], -1) * W[..., None]).sum(1)
        ln = self.len_emb(torch.as_tensor(self.kova[users], device=self.device))
        return self.kul_kule(torch.cat([pool, ln], dim=-1))

    def _mevsim_ay(self, items: torch.Tensor, ay: torch.Tensor) -> torch.Tensor:
        return Z.ZamanKarisimi._mevsim(self, items, ay)                         # K56 g: ortak tanım

    # ---- kayıp ----
    def _kayip(self, k: np.ndarray, train: bool, tam: bool = False) -> torch.Tensor:
        u, p = self.u[k], self.i[k]
        uv = self._kullanici(u, cikar=p)
        if tam:
            aday, etiket = self.D.warm, self.D.warm_pos[p]
        else:
            ut, etiket = np.unique(p, return_inverse=True)
            aday = np.concatenate([ut, self.D.negatifler(self.rng)])
        ta = torch.as_tensor(aday, device=self.device)
        v, _ = self._item(ta, self._keep(aday, train))
        logit = uv @ v.T / self.c["sicaklik"]
        if not tam:
            logit = logit - torch.as_tensor(self.D.logq[aday], dtype=logit.dtype, device=self.device)[None, :]
        if self.mevsim:
            ay = torch.as_tensor(self.ay[k], device=self.device)
            M = torch.stack([self._mevsim_ay(ta, torch.tensor(a, device=self.device)) for a in range(12)])
            logit = logit + M[ay]
        kopya = torch.as_tensor((aday[None, :] == p[:, None]) & (np.arange(aday.size)[None, :] != etiket[:, None]),
                                device=self.device)
        logit = logit.masked_fill(kopya, float("-inf"))
        return torch.nn.functional.cross_entropy(logit, torch.as_tensor(etiket, device=self.device))

    # ---- ModelArayuzu ----
    def initial_loss(self) -> float:
        """K25 (madde 12): eğitimsiz model, sıcak havuzun tamamında softmax (≈ ln(sıcak ürün sayısı))."""
        self.modules.eval()
        with torch.no_grad():
            k = self.rng.choice(self.u.size, min(512, self.u.size), replace=False)
            loss = self._kayip(k, train=False, tam=True)
        return float(loss)

    def n_softmax_classes(self) -> int:
        return int(self.D.warm.size)

    def fit_epoch(self, epoch: int) -> float:
        self._item_cache = None
        self.modules.train()
        n = self.u.size
        order = self.rng.permutation(n) if self.w is None else self.rng.choice(n, size=n, replace=True, p=self.w)
        tot, nb = 0.0, 0
        for s in range(0, order.size, self.c["batch"]):
            loss = self._kayip(order[s:s + self.c["batch"]], train=True)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        self.modules.eval()
        return tot / max(nb, 1)

    def _all_items(self):
        if self._item_cache is None:
            self.modules.eval()
            with torch.no_grad():
                all_i = np.arange(self.n_i)
                ti = torch.as_tensor(all_i, device=self.device)
                v, _ = self._item(ti, self._keep(all_i, False))
                b = (self._mevsim_ay(ti, torch.tensor(self.hedef_ay, device=self.device)) if self.mevsim
                     else torch.zeros(self.n_i, device=self.device))
                self._item_cache = (v, b)
        return self._item_cache

    def score_batch(self, cust_idx, item_idx):
        v_all, b_all = self._all_items()
        it = np.asarray(item_idx, dtype=np.int64)
        tit = torch.as_tensor(it, device=self.device)
        cu = np.asarray(cust_idx, dtype=np.int64)
        self.modules.eval()
        with torch.no_grad():
            s = self._kullanici(cu, None) @ v_all[tit].T / self.c["sicaklik"] + b_all[tit][None, :]
            r, col, h = Z.ZamanKarisimi._gecmis_adaylari(self, cu, it)          # geçmişteki adaylar: kendisi çıkarılır
            for a in range(0, r.size, Z.LOO_PARCA):
                rr, cc, hh = r[a:a + Z.LOO_PARCA], col[a:a + Z.LOO_PARCA], h[a:a + Z.LOO_PARCA]
                th = torch.as_tensor(hh, device=self.device)
                uu = self._kullanici(cu[rr], cikar=hh)
                s[torch.as_tensor(rr, device=self.device), torch.as_tensor(cc, device=self.device)] = \
                    (uu * v_all[th]).sum(1) / self.c["sicaklik"] + b_all[th]
            s = s.float().cpu().numpy()
        return s

    def get_state(self):
        return copy.deepcopy(self.modules.state_dict())   # gerçek kopya (K28)

    def set_state(self, state) -> None:
        self.modules.load_state_dict(state)
        self._item_cache = None


def model_kur(veri, config, seed):
    return TwoTower(veri, config, seed)
