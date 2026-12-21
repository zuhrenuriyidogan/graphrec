"""GraphSAGE-dikkat: öğrenilen readout'lu GraphSAGE (Bölüm 3, model 7) -- ortak şablonun ModelArayuzu'na uyar. PyTorch (torch_geometric gerekmez).

Heterojen graf (Bölüm 3 notu): düğümler müşteri, ürün ve özellik (ürün tipi, departman, renk grubu, desen, bölüm,
giysi grubu; `item_static` `*_idx`, 0 = bilinmiyor -> kenar yok, K12). Kenarlar: müşteri-ürün (yalnızca eğitim
dönemindeki tekil çiftler, `veri.train`, date < cut) ve ürün-özellik (`item_static`).
- Katman (ortalama toplayıcı, tür başına ayrı ağırlık):
  h_c' = σ(W_c h_c + W_ci ort_{i∈N(c)} h_i)
  h_i' = σ(W_i h_i + W_ic ort_{c∈N(i)} h_c + W_if ort_{f∈F(i)} h_f)
  h_f' = σ(W_f h_f + W_fi ort_{i∈N(f)} h_i);  son katmanda σ yok (ReLU ara katmanlarda).
- Başlangıç: müşteri kimlik gömmesi; ürün kimlik gömmesi × keep (eğitimde id_drop ile düşer, K39; cold üründe 0);
  özellik düğümü gömmesi. Cold ürünün müşteri kenarı yoktur, temsili özellik kenarlarından gelir: cold desteği S1.
- Zamansal grafta eğitimin görmediği ürünler (21 Aralık 2026 düzeltmesi, `DEGISIKLIKLER_v1.8.md` §15): ilk satışı
  kesimden önceki son 7 günde (H_1 içinde) olan ürün hiçbir haftada pozitif ya da negatif olamaz (`zaman.py`:
  birim i > 7·hafta, negatif ilk satış > 7h, hafta ≥ 1); kimlik gömmesi hiç güncellenmez. Tahminde bu ürünler
  cold gibi puanlanır: kimlik 0 (`id_egitilmedi`), müşteri kenarları tahmin grafından çıkarılır, temsil yalnızca
  özellik kenarlarından (S1). Bu ürünler hiçbir haftalık grafta, havuzda ya da negatifte yoktur; eğitimdeki tek
  etki: özellik düğümlerinin ortalamasına eğitilmemiş rastgele kimlik yerine 0 girer (cold ürünlerde olduğu gibi).
  Standart grafta hiçbir şey değişmez.
- Skor = <h_c, h_i>; kayıp BPR + L2 (batch'teki başlangıç gömmeleri), mini-batch, her epoch karıştırma, her adımda
  yeni negatif (K20); her adımda graf baştan yayılır (LightGCN gibi). K25: ilk kayıp ln 2.
- Tam veri (K51/K52) için de aynı kod: yayılım seyrek matris çarpımıdır, bellek düğüm sayısıyla doğrusal.
- Belirlenimcilik: deterministik algoritmalar (warn_only) ve geri yayılımda önceden kurulmuş Aᵀ; CPU'da aynı seed
  birebir aynı. GPU'da seyrek çarpım yüzünden küçük fark olabilir (Hücre 2b raporlar, K32 eşiği ölçer).

Zaman ve readout (`zaman.py`, `readout.py`):
1. `tau`: eğitim birimleri exp(-yaş_gün/τ) ile orantılı olasılıkla, iadeli çekilir (K56 a).
2. Mevsim: skora <A[ay], özellik gömmeleri toplamı> + Σ_k B_k[ay, özellik_k] eklenir (K56 b; özellik gömmesi = özellik
   düğümünün başlangıç gömmesi); eğitim birimi (müşteri, ürün, ay), tahminde ay = cut + 3 gün; A ve B_k L2'ye girer.
3. Pooled readout: müşteri = son katmanın müşteri vektörü + son 50 tekil ürünün son katman vektörlerinin ÖĞRENİLEN
   ağırlıklı ortalaması. Graftaki komşu ortalamaları eşit ağırlıklıdır.
Baz: Bölüm 3'ün bazı + τ 14. Ayarda τ {7, 14, 28, 56} aranır.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np
import torch

from hm_model import readout as R
from hm_model import zaman as Z

warnings.filterwarnings("ignore", message="Sparse (CSR tensor support|invariant checks)")

BAGIMLI = {"readout.py": "42bd683ffa3537c78027ecc9b1fb342907e98879734f3162ec5080185fc960ee", "dizi.py": "6b3ae2fa9da3463ce701c8f1d611e005a9f04f4abf38865d2756eae45a34fa5a", "zaman.py": "95b1fb1d28f82907aba2fed32f1cae0bc0f7244d130378d0726b4d115f593c8f"}
R.surum_kontrolu(BAGIMLI)

OZELLIKLER = ["product_type_idx", "department_idx", "colour_group_idx", "graphical_appearance_idx", "section_idx",
              "garment_group_idx"]
BAZ = {"d": 64, "katman": 2, "id_drop": 0.2, "l2": 1e-4, "lr": 1e-3, "batch": 8192, "init_std": 0.1,
       **Z.BAZ_ZAMAN, "graf": "zamansal"}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "id_drop0.5": {"id_drop": 0.5}, "l2_1e-3": {"l2": 1e-3}, "d128": {"d": 128},
              "katman1": {"katman": 1}}
# Optuna arama alanı (Ekip kararları madde 10): baz, Bölüm 3'teki 4 varyant ve zaman seçenekleri (K56 f) alanın içinde.
ARAMA_ALANI = {"d": ("kat", [32, 64, 128]), "katman": ("kat", [1, 2, 3]), "id_drop": ("float", 0.0, 0.6),
               "l2": ("log", 1e-5, 1e-2), "lr": ("log", 3e-4, 1e-2), "tau": ("kat", Z.TAU_ALANI)}


SON_HAFTA_GUN = 7           # H_1 başlangıcı: ilk satışı bundan yakın ürün zamansal eğitimde hiç geçmez


def son_hafta_urunleri(hg) -> np.ndarray:
    """Zamansal grafta hiçbir haftada pozitif ya da negatif olamayan ürünler (ilk satış ≤ 7 gün). Yalnızca eğitim
    verisinden (K27). Eğitim birimlerinde görünürse DUR (`zaman.py` kuralı değişmiş demektir)."""
    s = np.sort(hg.urun_sira[hg.urun_ilk <= SON_HAFTA_GUN])
    if np.isin(s, hg.i).any() or np.isin(s, hg.kenarlar(1)[1]).any():
        raise AssertionError("DUR: son haftanın ürünleri zamansal eğitimde görünüyor; son_hafta_urunleri güncellenmeli")
    return s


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


def _ort_matris(r: np.ndarray, c: np.ndarray, n_r: int, n_c: int, dev) -> "_Seyrek":
    """Satır normalize seyrek matris (eşit ağırlıklı ortalama toplayıcı)."""
    return _Seyrek(r, c, 1.0 / np.bincount(r, minlength=n_r)[r], n_r, n_c, dev)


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


class GraphSAGEDikkat(Z.AgirlikliSira):
    epoch_based = True
    loss_type = "bpr"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        Z.ayar_kontrolu(c)
        if c["graf"] not in Z.GRAF_KIPLERI:
            raise ValueError(f"graf {Z.GRAF_KIPLERI} içinden olmalı")
        self.c = c
        self.device = torch.device(c.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        # Aynı seed: CPU'da birebir aynı (deterministik algoritmalar; ölçüldü: kapalıyken CPU'da da kayıplar farklı).
        # warn_only: CUDA'da seyrek çarpımın deterministik sürümü yoksa koşu durmaz (Hücre 2b farkı raporlar).
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_u, self.n_i = veri.n_customers, veri.n_items
        dev, d, std = self.device, c["d"], c["init_std"]
        pu, pi, _ = Z.cift_birimleri(veri)                                      # deterministik sıra (K27)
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
        self.A_ci = _ort_matris(pu, pi, self.n_u, self.n_i, dev)
        self.A_ic = _ort_matris(pi, pu, self.n_i, self.n_u, dev)
        self.A_if = _ort_matris(fi, fn, self.n_i, n_f, dev)
        self.A_fi = _ort_matris(fn, fi, n_f, self.n_i, dev)

        def emb(n, dim, s=std):
            e = torch.nn.Embedding(n, dim).to(dev)
            torch.nn.init.normal_(e.weight, std=s)
            return e

        self.user = emb(self.n_u, d)
        self.item_id = emb(self.n_i, d)
        self.feat = torch.nn.ModuleList([emb(n, d) for n in self.n_k])          # özellik düğümleri (tür başına)
        self.katmanlar = torch.nn.ModuleList([_Katman(d) for _ in range(c["katman"])]).to(dev)
        mods = [self.user, self.item_id, self.feat, self.katmanlar]

        # ---- eğitim birimleri, mevsim ve readout ----
        if c["graf"] == "standart":
            self.hg = None
            self.u, self.i, self.ay, yas = Z.ay_birimleri(veri)
            self.gecmis = Z.Gecmis(veri, self.u, yas)
        else:                                                                   # zamansal (v1.8): (müşteri, ürün, hafta)
            S = Z.D.Diziler(veri)
            self.hg = Z.HaftalikGraf(veri, S)
            self.u, self.i, self.ay, yas = self.hg.u, self.hg.i, self.hg.ay, self.hg.yas
            self.gecmis = Z.Gecmis(veri, self.u[:0], yas[:0], S)               # yalnızca tahmin havuzları
        # eğitimin görmediği ürünler (zamansal): kimlik 0, tahmin grafında müşteri kenarı yok (§15)
        self.id_egitilmedi = self.is_cold.copy()
        self._kenarsiz = np.zeros(self.n_i, dtype=bool)
        if self.hg is not None:
            son = son_hafta_urunleri(self.hg)
            self.id_egitilmedi[son] = self._kenarsiz[son] = True
            if son.size:
                self.A_ci, self.A_ic = self._ci_kur(pu, pi)
        self.w = Z.ornekleme_agirligi(yas, c["tau"])
        self.hedef_ay = Z.hedef_ayi(veri.cut)
        mods += Z.mevsim_kur(self, lambda n, dim: emb(n, dim, 0.01))            # küçük başlangıç (K25)
        self.dikkat = R.DikkatHavuz(d).to(dev)
        mods.append(self.dikkat)
        self.modules = torch.nn.ModuleList(mods)
        self.opt = torch.optim.Adam(self.modules.parameters(), lr=c["lr"])
        self._final = None

    # ---- yayılım ----
    def _keep(self, train: bool) -> torch.Tensor:
        keep = ~self.id_egitilmedi
        if train and self.c["id_drop"] > 0:
            keep = keep & (self.rng.random(self.n_i) >= self.c["id_drop"])
        return torch.as_tensor(keep.astype(np.float32), device=self.device)

    def _propagate(self, train: bool, A: tuple | None = None):
        A_ci, A_ic = (self.A_ci, self.A_ic) if A is None else A
        hc = self.user.weight
        hi = self.item_id.weight * self._keep(train)[:, None]
        hf = torch.cat([e.weight for e in self.feat])
        n = len(self.katmanlar)
        for j, k in enumerate(self.katmanlar):
            hc, hi, hf = k(hc, hi, hf, A_ci, A_ic, self.A_if, self.A_fi, son=j == n - 1)
        return hc, hi

    def _negatives(self, users: np.ndarray) -> np.ndarray:
        neg = self.warm_items[self.rng.integers(0, self.warm_items.size, users.size)]
        keys = users * self.n_i + neg
        hit = self.pos_keys[np.clip(np.searchsorted(self.pos_keys, keys), 0, self.pos_keys.size - 1)] == keys
        if hit.any():   # pozitifle çakışanları bir kez yeniden çek
            neg[hit] = self.warm_items[self.rng.integers(0, self.warm_items.size, int(hit.sum()))]
        return neg

    def _ci_kur(self, u: np.ndarray, i: np.ndarray) -> tuple:
        """Verilen müşteri-ürün kenarlarının ortalama matrisleri (A_ci, A_ic). Eğitimin görmediği ürünlerin kenarları
        çıkarılır (tahmin grafı ve `aciklama.py` kenar silmesi aynı grafı görür; haftalık graflarda bu kenarlar yoktur)."""
        k = ~self._kenarsiz[i]
        u, i = u[k], i[k]
        return (_ort_matris(u, i, self.n_u, self.n_i, self.device), _ort_matris(i, u, self.n_i, self.n_u, self.device))

    def _parcalar(self, order: np.ndarray):
        """(birimler, A) parçaları: standartta tek parça ve bütün graf; zamansalda hafta parçaları."""
        if self.hg is None:
            yield order, None
            return
        son, A = None, None
        for p in self.hg.parcalar(order, self.c["batch"], self.rng):
            h = int(self.hg.hafta[p[0]])
            if h != son:
                son, A = h, self._ci_kur(*self.hg.kenarlar(h))
            yield p, A

    def _bpr(self, k: np.ndarray, train: bool, A: tuple | None = None):
        hc, hi = self._propagate(train, A)
        u, p = self.u[k], self.i[k]
        n = self._negatives(u) if self.hg is None else self.hg.negatifler(self.rng, k)
        tu, tp, tn, ay = (torch.as_tensor(a, device=self.device) for a in (u, p, n, self.ay[k]))
        H, K = (self.gecmis if self.hg is None else self.hg).egitim(k, p)
        eu = hc[tu] + Z.havuzla(self.dikkat, hi, H, K)
        r, Kr = Z.satir_adaylari(H, K, n)                 # negatif havuzdaysa o da çıkarılarak puanlanır
        eun = eu
        if r.size:
            tr = torch.as_tensor(r, device=self.device)
            eun = eu.index_put((tr,), hc[tu[tr]] + Z.havuzla(self.dikkat, hi, H[r], Kr))
        x = (eu * hi[tp]).sum(1) - (eun * hi[tn]).sum(1) + Z.mevsim_skoru(self, tp, ay) - Z.mevsim_skoru(self, tn, ay)
        reg = self.user(tu).pow(2).sum() + self.item_id(tp).pow(2).sum() + self.item_id(tn).pow(2).sum() \
            + Z.mevsim_l2(self, tp, tn, ay)
        return torch.nn.functional.softplus(-x).mean(), reg / (2 * len(u))

    # ---- ModelArayuzu ----
    def initial_loss(self) -> float:
        """K25: eğitimsiz BPR kaybı (ln 2 ≈ 0,693 beklenir); bir batch, güncelleme yok."""
        with torch.no_grad():
            k = self.rng.choice(self.u.size, min(self.c["batch"], self.u.size), replace=False)
            top = [(float(self._bpr(p, False, A)[0]), p.size) for p, A in self._parcalar(k)]
        return sum(x * n for x, n in top) / sum(n for _, n in top)

    def n_softmax_classes(self):
        return None

    def fit_epoch(self, epoch: int) -> float:
        self._final = None
        order = self._sira()
        tot, nb = 0.0, 0
        for parca, A in self._parcalar(order):
            for s in range(0, parca.size, self.c["batch"]):
                loss, reg = self._bpr(parca[s:s + self.c["batch"]], True, A)
                self.opt.zero_grad()
                (loss + self.c["l2"] * reg).backward()
                self.opt.step()
                tot += float(loss.detach())
                nb += 1
        print(self.dikkat.ozet(), flush=True)
        return tot / max(nb, 1)

    def _final_emb(self):
        if self._final is None:
            with torch.no_grad():
                hc, hi = self._propagate(False)
                b = Z.mevsim_skoru(self, torch.arange(self.n_i, device=self.device),
                                   torch.tensor(self.hedef_ay, device=self.device))
                self._final = (hc, hi, b)
        return self._final

    def score_batch(self, cust_idx, item_idx):
        hc, hi, b = self._final_emb()
        with torch.no_grad():
            return Z.graf_puanla(self.dikkat, self.gecmis, hc, hi, b, np.asarray(cust_idx, dtype=np.int64),
                                 np.asarray(item_idx, dtype=np.int64)).float().cpu().numpy()

    def get_state(self):
        return copy.deepcopy(self.modules.state_dict())   # gerçek kopya (K28)

    def set_state(self, state) -> None:
        self.modules.load_state_dict(state)
        self._final = None


def model_kur(veri, config, seed):
    return GraphSAGEDikkat(veri, config, seed)
