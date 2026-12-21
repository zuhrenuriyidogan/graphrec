"""Two-Tower (Bölüm 3, model 8) -- ortak şablonun ModelArayuzu'na uyar. PyTorch.

Ürün kulesi (S1, K39): ürün tipi + departman + renk grubu + desen + bölüm + giysi grubu gömmeleri + fiyat bandı
gömmesi + göreli fiyat (log rel_price, doğrusal) + (kip "featid") kimlik gömmesi; toplam -> 2 katmanlı MLP -> L2
normalize. Eğitimde kimlik kısmı id_drop olasılığıyla düşer; cold üründe kimlik yoktur (yalnızca özellikler).
Fiyat bandı (Ekip kararları madde 12): pencerenin kendi `item_dyn.price_mean`'inin (K13, yalnızca eğitim dönemi)
10 eşit dilimi (ondalıklar bütün ürünler üzerinden, her pencerede yeniden). Göreli fiyat = log(`rel_price`).
Kullanıcı kulesi: müşterinin son 50 tekil ürünü AYNI ürün kulesinden geçer, ÖĞRENİLEN ağırlıklı ortalaması alınır
(`readout.py`) + geçmiş uzunluğu gömmesi (alışveriş günü sayısı kovaları 0, 1, 2-4, 5-9, 10-19, 20+) -> 2 katmanlı MLP ->
L2 normalize. Kullanıcı kimliği yoktur.
Skor = <u, v> / sıcaklık (Bölüm 3'teki "τ 0,1"; zamanın τ'suyla karışmasın diye `sicaklik`).
Kayıp: sampled softmax + logQ (K29 ile aynı örnekleyici: batch hedefleri + n_train^0,75 ile 4096 negatif); aynı ürünün
negatif kopyası maskelenir. K25 (madde 12): ilk kayıp sıcak havuzun tamamında softmax, beklenen ln(sıcak ürün).

Zaman ve readout (`zaman.py`): eğitim birimi (müşteri, ürün, ay), exp(-yaş_gün/τ) ile örneklenir (K56 a); skora mevsim
terimi eklenir (K56 b; AdamW ağırlık sönümüyle düzenlenir), tahminde ay = cut + 3 gün. Eğitimde kullanıcı kulesi
(havuz ve geçmiş uzunluğu) yalnızca birimin alışveriş gününden ÖNCEKİ günleri görür; tahminde kesimden öncesini.
Puanlanan ürün havuzdan çıkarılır. Bölüm 3'ün γ^sıra ağırlığı kullanılmaz, ağırlıklar öğrenilir: γ yoktur.

Baz (Bölüm 3): d64, sıcaklık 0,1, id_drop 0,2, sampled softmax + logQ, τ 14. Belgede olmayanlar (madde 12): AdamW lr 1e-3,
wd 0,01, batch 2048. Varyantlar: sıcaklık 0,05; d128. Ayarda τ {7, 14, 28, 56} da aranır.
İki sürüm: kip "featid" (ayar bütçesi) ve "feat" (kimliksiz; ablation A2, featid'in seçtiği ayarla, bütçe dışı).
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from hm_model import dizi as D
from hm_model import readout as R
from hm_model import zaman as Z

BAGIMLI = {"readout.py": "42bd683ffa3537c78027ecc9b1fb342907e98879734f3162ec5080185fc960ee", "dizi.py": "6b3ae2fa9da3463ce701c8f1d611e005a9f04f4abf38865d2756eae45a34fa5a", "zaman.py": "95b1fb1d28f82907aba2fed32f1cae0bc0f7244d130378d0726b4d115f593c8f"}
R.surum_kontrolu(BAGIMLI)

OZELLIKLER = ["product_type_idx", "department_idx", "colour_group_idx", "graphical_appearance_idx", "section_idx",
              "garment_group_idx"]
FIYAT_BANDI = 10
GUN_KOVALARI = [1, 2, 5, 10, 20]       # alışveriş günü sayısı kovaları (şablonun HIST_BUCKETS'ı); 0 = geçmişsiz
BAZ = {"kip": "featid", "d": 64, "sicaklik": 0.1, "id_drop": 0.2, "lr": 1e-3, "wd": 0.01,
       "batch": 2048, "init_std": 0.05, **Z.BAZ_ZAMAN}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "sicaklik0.05": {"sicaklik": 0.05}, "d128": {"d": 128}}
# Optuna arama alanı (Ekip kararları madde 10): baz ve Bölüm 3'ün etkili varyantları alanın içinde ve τ.
ARAMA_ALANI = {"d": ("kat", [32, 64, 128]), "sicaklik": ("log", 0.03, 0.3), "id_drop": ("float", 0.0, 0.6),
               "lr": ("log", 3e-4, 3e-3), "tau": ("kat", Z.TAU_ALANI)}


class _Kule(torch.nn.Module):
    def __init__(self, d_in: int, d: int):
        super().__init__()
        self.ag = torch.nn.Sequential(torch.nn.Linear(d_in, d), torch.nn.ReLU(), torch.nn.Linear(d, d))
        torch.nn.init.normal_(self.ag[2].weight, std=1e-3)   # K25: başlangıçta çıktılar ≈ sapma, skorlar ≈ eşit

    def forward(self, x):
        return torch.nn.functional.normalize(self.ag(x), dim=-1)


class TwoTower(Z.AgirlikliSira):
    epoch_based = True
    loss_type = "softmax"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        if c["kip"] not in ("featid", "feat"):
            raise ValueError("kip 'featid' ya da 'feat' olmalı")
        Z.ayar_kontrolu(c)
        self.c = c
        self.device = torch.device(c.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.use_deterministic_algorithms(True, warn_only=True)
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

        # ---- eğitim birimleri, mevsim ve readout ----
        self.u, self.i, self.ay, yas = Z.ay_birimleri(veri)
        self.w = Z.ornekleme_agirligi(yas, c["tau"])
        self.hedef_ay = Z.hedef_ayi(veri.cut)
        mods += Z.mevsim_kur(self, emb)
        self.gecmis = Z.Gecmis(veri, self.u, yas, self.D)
        self.dikkat = R.DikkatHavuz(d).to(dev)
        mods.append(self.dikkat)
        self.modules = torch.nn.ModuleList(mods)
        self.opt = torch.optim.AdamW(self.modules.parameters(), lr=c["lr"], weight_decay=c["wd"])
        self._item_cache = None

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

    def _kullanici(self, H: np.ndarray, K: np.ndarray, gun: np.ndarray) -> torch.Tensor:
        """H, K: havuzdaki ürünler ve yaş kovaları; gun: sorgu anından önceki alışveriş günü sayısı."""
        th = torch.as_tensor(H.reshape(-1), device=self.device)
        v, _ = self._item(th, torch.ones(th.numel(), device=self.device))       # geçmiş ürünleri sıcak
        ln = self.len_emb(torch.as_tensor(np.searchsorted(GUN_KOVALARI, gun, side="right"), device=self.device))
        return self.kul_kule(torch.cat([self.dikkat(v.view(*H.shape, -1), K), ln], dim=-1))

    # ---- kayıp ----
    def _kayip(self, k: np.ndarray, train: bool, tam: bool = False) -> torch.Tensor:
        p = self.i[k]
        H, K = self.gecmis.egitim(k, p)
        gun = self.gecmis.gun_e[k]
        uv = self._kullanici(H, K, gun)
        if tam:
            aday, etiket = self.D.warm, self.D.warm_pos[p]
        else:
            ut, etiket = np.unique(p, return_inverse=True)
            aday = np.concatenate([ut, self.D.negatifler(self.rng)])
        ta = torch.as_tensor(aday, device=self.device)
        v, _ = self._item(ta, self._keep(aday, train))
        logit = uv @ v.T
        r, Kc, say, sutun = Z.ortak_adaylar(H, K, aday)   # havuzdaki aday kendisi çıkarılmış kullanıcıyla puanlanır
        bas = np.r_[0, np.cumsum(say)]
        for a in range(0, r.size, Z.LOO_PARCA):          # kullanıcı vektörü (satır, yuva) başına bir kez
            s = slice(a, a + Z.LOO_PARCA)
            uv_s = self._kullanici(H[r[s]], Kc[s], gun[r[s]])
            tek = torch.as_tensor(np.repeat(np.arange(uv_s.shape[0]), say[s]), device=self.device)
            tr = torch.as_tensor(np.repeat(r[s], say[s]), device=self.device)
            tc = torch.as_tensor(sutun[bas[a]:bas[min(a + Z.LOO_PARCA, r.size)]], device=self.device)
            logit = logit.index_put((tr, tc), (uv_s[tek] * v[tc]).sum(1))
        logit = logit / self.c["sicaklik"]
        if not tam:
            logit = logit - torch.as_tensor(self.D.logq[aday], dtype=logit.dtype, device=self.device)[None, :]
        M = torch.stack([Z.mevsim_skoru(self, ta, torch.tensor(a, device=self.device)) for a in range(12)])
        logit = logit + M[torch.as_tensor(self.ay[k], device=self.device)]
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
        order = self._sira()
        tot, nb = 0.0, 0
        for s in range(0, order.size, self.c["batch"]):
            loss = self._kayip(order[s:s + self.c["batch"]], train=True)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        self.modules.eval()
        print(self.dikkat.ozet(), flush=True)
        return tot / max(nb, 1)

    def _all_items(self):
        if self._item_cache is None:
            self.modules.eval()
            with torch.no_grad():
                all_i = np.arange(self.n_i)
                ti = torch.as_tensor(all_i, device=self.device)
                v, _ = self._item(ti, self._keep(all_i, False))
                self._item_cache = (v, Z.mevsim_skoru(self, ti, torch.tensor(self.hedef_ay, device=self.device)))
        return self._item_cache

    def score_batch(self, cust_idx, item_idx):
        v_all, b_all = self._all_items()
        it = np.asarray(item_idx, dtype=np.int64)
        tit = torch.as_tensor(it, device=self.device)
        cu = np.asarray(cust_idx, dtype=np.int64)
        self.modules.eval()
        with torch.no_grad():
            s = self._kullanici(*self.gecmis.tahmin(cu), self.gecmis.gun_t[cu]) @ v_all[tit].T / self.c["sicaklik"] \
                + b_all[tit][None, :]
            for r, c, h in self.gecmis.adaylar(cu, it):                         # geçmişteki adaylar: kendisi çıkarılır
                th = torch.as_tensor(h, device=self.device)
                uu = self._kullanici(*self.gecmis.tahmin(cu[r], h), self.gecmis.gun_t[cu[r]])
                s[torch.as_tensor(r, device=self.device), torch.as_tensor(c, device=self.device)] = \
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
