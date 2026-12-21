"""LightGCN-dikkat: LightGCN (`lightgcn.py`) + yakın dönem örneklemesi + öğrenilen pooled readout ve katman ağırlıkları.

1. Pooled readout (`readout.py`): müşteri = yayılımdan çıkan müşteri vektörü + son 50 tekil ürünün yayılımdan çıkan
   vektörlerinin ÖĞRENİLEN ağırlıklı ortalaması.
2. Katman birleştirme: son gömme = Σ_k α_k E_k, α = softmax(s), s öğrenilir (katman + 1 parametre). s = 0'dan başlar,
   yani ilk değer LightGCN'in sabit 1 / (katman + 1) ortalamasıdır.
Graf `lightgcn.py`'nin grafıdır (kenarlar eşit). BPR'a giren çiftler exp(-yaş_gün/τ) ile örneklenir (`zaman.py`, K56 a);
ayarda LightGCN'in alanına τ eklenir. Ürün özelliği olmadığı için mevsim yoktur.
3. Cold ürün (tahmin grafında izole düğüm): S2 (K40, `cold_s2.py`): yayılımdan çıkan ürün vektörü en yakın 20 sıcak
   ürünün yayılım vektörlerinden doldurulur. Yalnızca puanlanan ürünlerde cold varsa (tam havuz); eğitimi etkilemez.
4. Zamansal grafta eğitimin görmediği ürünler (21 Aralık 2026 düzeltmesi, `DEGISIKLIKLER_v1.8.md` §15): ilk satışı
   kesimden önceki son 7 günde olan ürün hiçbir haftada pozitif ya da negatif olamaz, kimlik gömmesi hiç
   güncellenmez. Tahminde cold gibi: müşteri kenarları tahmin grafından çıkarılır, vektörü S2 ile doldurulur (S2
   komşu havuzuna da girmez). Bu ürünler müşteri geçmişinde (readout havuzu) de bulunabildiği için, varsa dolgu
   bütün puanlamalarda (T1 dahil) kullanılır. Eğitim değişmez (haftalık graflarda bu ürünlerin kenarı yoktur);
   standart grafta hiçbir şey değişmez.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from hm_model import cold_s2 as S2
from hm_model import lightgcn as _A
from hm_model import readout as R
from hm_model import zaman as Z

BAGIMLI = {"cold_s2.py": "2a303057110eb7b80956ef252b51842bdfb7b4269424cf2fd0e3c0c325359de0", "readout.py": "42bd683ffa3537c78027ecc9b1fb342907e98879734f3162ec5080185fc960ee", "dizi.py": "6b3ae2fa9da3463ce701c8f1d611e005a9f04f4abf38865d2756eae45a34fa5a", "zaman.py": "95b1fb1d28f82907aba2fed32f1cae0bc0f7244d130378d0726b4d115f593c8f", "lightgcn.py": "7f147ec58c2ebffb250c90299cc2842aa4c3d6fc73b4b9d9e5faca345e323996"}
R.surum_kontrolu(BAGIMLI)

BAZ = {**_A.BAZ, "tau": Z.BAZ_ZAMAN["tau"], "readout": Z.BAZ_ZAMAN["readout"], "graf": "zamansal"}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}}
ARAMA_ALANI = {**_A.ARAMA_ALANI, "tau": ("kat", Z.TAU_ALANI)}


SON_HAFTA_GUN = 7           # H_1 başlangıcı: ilk satışı bundan yakın ürün zamansal eğitimde hiç geçmez


def son_hafta_urunleri(hg) -> np.ndarray:
    """Zamansal grafta hiçbir haftada pozitif ya da negatif olamayan ürünler (ilk satış ≤ 7 gün). Yalnızca eğitim
    verisinden (K27). Eğitim birimlerinde görünürse DUR (`zaman.py` kuralı değişmiş demektir)."""
    s = np.sort(hg.urun_sira[hg.urun_ilk <= SON_HAFTA_GUN])
    if np.isin(s, hg.i).any() or np.isin(s, hg.kenarlar(1)[1]).any():
        raise AssertionError("DUR: son haftanın ürünleri zamansal eğitimde görünüyor; son_hafta_urunleri güncellenmeli")
    return s


class _SimSpMM(torch.autograd.Function):
    """Y = A·X, A simetrik (normalize komşuluk: (r, c) ve (c, r) girdileri aynı çarpım). Geri yayılım Aᵀ = A ile aynı
    satır paralel CSR çarpımıdır: torch'un seyrek geri yayılımı paralel toplama yaptığı için aynı seed iki koşuda
    farklı sonuç veriyordu (CPU'da ölçüldü: skor farkı 4,5e-8; GraphSAGE'deki `_SpMM` ile aynı çözüm)."""

    @staticmethod
    def forward(ctx, A, X):
        ctx.A = A
        return torch.sparse.mm(A, X)

    @staticmethod
    def backward(ctx, G):
        return None, torch.sparse.mm(ctx.A, G)


class LightGCNDikkat(Z.AgirlikliSira, _A.LightGCN):
    def __init__(self, veri, config: dict, seed: int):
        # Aynı seed birebir aynı (CPU'da ölçüldü); warn_only: CUDA'da deterministik sürümü olmayan işlem koşuyu
        # durdurmaz, Hücre 2b farkı raporlar.
        torch.use_deterministic_algorithms(True, warn_only=True)
        c = {**BAZ, **config}
        Z.ayar_kontrolu(c)
        if c["graf"] not in Z.GRAF_KIPLERI:
            raise ValueError(f"graf {Z.GRAF_KIPLERI} içinden olmalı")
        super().__init__(veri, c, seed)                                 # self.adj: bütün eğitim kenarları (tahmin grafı)
        self._kenarsiz = np.zeros(self.n_i, dtype=bool)                  # tahmin grafında kenarı olmayan ürünler (§15)
        if c["graf"] == "standart":
            self.hg = None
            self.u, self.i, yas = Z.cift_birimleri(veri)               # ana modelin çiftleri, aynı sırada
            self.gecmis = Z.Gecmis(veri, self.u, yas)
        else:                                                           # zamansal (v1.8): birim (müşteri, ürün, hafta)
            S = Z.D.Diziler(veri)
            self.hg = Z.HaftalikGraf(veri, S)
            self.u, self.i, yas = self.hg.u, self.hg.i, self.hg.yas
            self.gecmis = Z.Gecmis(veri, self.u[:0], yas[:0], S)       # yalnızca tahmin havuzları
        # eğitimin görmediği ürünler (zamansal): tahminde cold gibi, S2 ile (§15)
        self.id_egitilmedi = self.is_cold.copy()
        if self.hg is not None:
            son = son_hafta_urunleri(self.hg)
            self.id_egitilmedi[son] = self._kenarsiz[son] = True
            if son.size:
                self.adj = self._adj_kur(*np.divmod(self.pos_keys, self.n_i))
        self.w = Z.ornekleme_agirligi(yas, c["tau"])
        self.dikkat = R.DikkatHavuz(c["d"]).to(self.device)
        self.katman_s = torch.nn.Parameter(torch.zeros(c["katman"] + 1, device=self.device))
        self.modules = torch.nn.ModuleDict({"emb": self.emb, "dikkat": self.dikkat,
                                            "katman": torch.nn.ParameterList([self.katman_s])})
        self.opt = torch.optim.Adam(self.modules.parameters(), lr=c["lr"])
        self.s2, self._s2 = S2.S2(veri.item_static, self.id_egitilmedi), S2.Onbellek()   # K40 komşu havuzu: eğitilmiş sıcaklar

    def _adj_kur(self, u: np.ndarray, i: np.ndarray) -> torch.Tensor:
        """Verilen kenarların normalize komşuluğu (`lightgcn._norm_adj`'ın formülü). Eğitimin görmediği ürünlerin
        kenarları çıkarılır (tahmin grafı ve `aciklama.py` kenar silmesi aynı grafı görür; haftalık graflarda yoktur)."""
        k = ~self._kenarsiz[i]
        u, i = u[k], i[k]
        n = self.n_u + self.n_i
        r = np.concatenate([u, self.n_u + i])
        col = np.concatenate([self.n_u + i, u])
        deg = np.bincount(r, minlength=n).astype(np.float64)
        dinv = np.zeros(n)
        dinv[deg > 0] = deg[deg > 0] ** -0.5
        idx = torch.from_numpy(np.vstack([r, col]))
        val = torch.from_numpy(dinv[r] * dinv[col]).float()
        return torch.sparse_coo_tensor(idx, val, (n, n)).coalesce().to_sparse_csr().to(self.device)

    def _propagate(self, adj: torch.Tensor | None = None) -> torch.Tensor:
        adj = self.adj if adj is None else adj
        a = torch.softmax(self.katman_s, 0)
        e = self.emb.weight
        acc = a[0] * e
        for k in range(self.c["katman"]):
            e = _SimSpMM.apply(adj, e)
            acc = acc + a[k + 1] * e
        return acc

    def _parcalar(self, order: np.ndarray):
        """(birimler, komşuluk) parçaları: standartta tek parça ve bütün graf; zamansalda hafta parçaları."""
        if self.hg is None:
            yield order, self.adj
            return
        son, adj = None, None
        for p in self.hg.parcalar(order, self.c["batch"], self.rng):
            h = int(self.hg.hafta[p[0]])
            if h != son:
                son, adj = h, self._adj_kur(*self.hg.kenarlar(h))
            yield p, adj

    def _bpr_k(self, k: np.ndarray, adj: torch.Tensor | None = None):
        final = self._propagate(adj)
        hc, hi = final[:self.n_u], final[self.n_u:]
        u, p = self.u[k], self.i[k]
        n = self._negatives(u) if self.hg is None else self.hg.negatifler(self.rng, k)
        tu, tp, tn = (torch.as_tensor(x, device=self.device) for x in (u, p, n))
        H, K = (self.gecmis if self.hg is None else self.hg).egitim(k, p)
        eu = hc[tu] + Z.havuzla(self.dikkat, hi, H, K)
        r, Kr = Z.satir_adaylari(H, K, n)                 # negatif havuzdaysa o da çıkarılarak puanlanır
        eun = eu
        if r.size:
            tr = torch.as_tensor(r, device=self.device)
            eun = eu.index_put((tr,), hc[tu[tr]] + Z.havuzla(self.dikkat, hi, H[r], Kr))
        x = (eu * hi[tp]).sum(1) - (eun * hi[tn]).sum(1)
        ego = self.emb.weight
        reg = (ego[tu].pow(2).sum() + ego[self.n_u + tp].pow(2).sum() + ego[self.n_u + tn].pow(2).sum()) / (2 * len(u))
        return torch.nn.functional.softplus(-x).mean(), reg

    def initial_loss(self) -> float:
        """K25: eğitimsiz BPR kaybı (ln 2 ≈ 0,693 beklenir)."""
        with torch.no_grad():
            k = self.rng.choice(self.u.size, min(self.c["batch"], self.u.size), replace=False)
            top = [(float(self._bpr_k(p, adj)[0]), p.size) for p, adj in self._parcalar(k)]
            return sum(x * n for x, n in top) / sum(n for _, n in top)

    def fit_epoch(self, epoch: int) -> float:
        self._final = None
        order = self._sira()
        tot, nb = 0.0, 0
        for parca, adj in self._parcalar(order):
            for s in range(0, parca.size, self.c["batch"]):
                loss, reg = self._bpr_k(parca[s:s + self.c["batch"]], adj)
                self.opt.zero_grad()
                (loss + self.c["l2"] * reg).backward()
                self.opt.step()
                tot += float(loss.detach())
                nb += 1
        alfa = " ".join(f"{x:.3f}" for x in torch.softmax(self.katman_s.detach(), 0).tolist())
        print(f"{self.dikkat.ozet()} | katman ağırlıkları ({self.katman_s.numel()}): {alfa}", flush=True)
        return tot / max(nb, 1)

    def tahmin_tablosu(self, f: torch.Tensor) -> torch.Tensor:
        """Yayılım tablosu (müşteri + ürün satırları); eğitimin görmediği ürün varsa (§15) ürün satırları S2 ile
        doldurulmuş kopya. `aciklama.py` kenar silmesinde de aynısı kullanılır."""
        if not self._kenarsiz.any():
            return f
        return torch.cat([f[:self.n_u], self.s2.doldur(f[self.n_u:])])

    def score_batch(self, cust_idx, item_idx):
        f = self._final_emb()
        it = np.asarray(item_idx, dtype=np.int64)
        if self._kenarsiz.any():                                     # §15: geçmişte de olabilirler, dolgu hep
            f = self._s2.al((f,), lambda: self.tahmin_tablosu(f))
            hi = f[self.n_u:]
        else:
            hi = f[self.n_u:]
            if self.is_cold[it].any():                               # S2: cold satırlar doldurulmuş kopya
                hi = self._s2.al((f,), lambda: self.s2.doldur(f[self.n_u:]))
        with torch.no_grad():
            s = Z.graf_puanla(self.dikkat, self.gecmis, f[:self.n_u], hi, None,
                              np.asarray(cust_idx, dtype=np.int64), it).float().cpu().numpy()
        return s

    def get_state(self):
        return copy.deepcopy(self.modules.state_dict())                # gerçek kopya (K28)

    def set_state(self, state) -> None:
        self.modules.load_state_dict(state)
        self._final = None


def model_kur(veri, config, seed):
    return LightGCNDikkat(veri, config, seed)
