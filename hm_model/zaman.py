"""Çift tabanlı modellerin (LightFM, MLP, LightGCN, GraphSAGE, Two-Tower) ortak zaman kodu (K55-K56; madde 11, 14).

Her şey yalnızca eğitim döneminden (`veri.train`, date < cut) ve sorgu anının takvim tarihinden gelir (K55).
1. Yakın dönem örneklemesi (`tau`, K56 a): her epoch'ta eğitim birimleri exp(-yaş_gün/τ) ile orantılı olasılıkla, iadeli
   çekilir; yaş_gün = birimin son alışverişinden kesime gün. τ yalnızca buradadır (readout'ta yoktur); ayarda aranır.
2. Mevsim (K56 b; ürün özelliği kullanan modellerde): skora <A[ay], özellik toplamı> + Σ_k B_k[ay, özellik_k] eklenir.
   Eğitim birimi (müşteri, ürün, ay); tahminde ay = cut + 3 günün ayı.
3. Öğrenilen pooled readout (`hm_model/readout.py`): `Gecmis` havuzun içeriğini kurar. Eğitimde birimin alışveriş gününden
   ÖNCEKİ günlerin, tahminde kesimden önceki son 50 tekil ürün; puanlanan ürün çıkarılır. Aynı sepetin ve sonraki
   günlerin ürünleri girmez: girseydi ağırlıklar "aynı sepette alınmış" bilgisini öğrenirdi, tahminde bu bilgi yoktur.

`ZamanKarisimi` üçünü LightFM ve MLP'ye ekler; LightGCN, GraphSAGE ve Two-Tower parçaları doğrudan kullanır.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl
import torch

from hm_model import dizi as D
from hm_model import readout as R

TAU_ALANI = [7.0, 14.0, 28.0, 56.0]
BAZ_ZAMAN = {"tau": 14.0, "mevsim": "ay", "readout": "dikkat"}     # mevsim ve readout seçenek değil, kayıttır
HEDEF_ORTA_GUN = 3          # hedef haftası [cut, cut+6]; tahmin ayı = cut + 3 günün ayı
LOO_PARCA = 4096            # tahminde havuzdan çıkarmalı yeniden puanlanan çift sayısı (parça)
PARCA = 20000               # havuz kurulurken bir seferde işlenen sorgu


def ayar_kontrolu(c: dict) -> None:
    """Eski sürümün seçenekleri (formüllü havuz, kapalı bileşen) sessizce yeni modelle koşulmasın."""
    if c["readout"] != "dikkat" or c.get("mevsim", "ay") != "ay" or not c["tau"] or c["tau"] <= 0:
        raise ValueError("readout 'dikkat', mevsim 'ay' ve tau > 0 olmalı")


# ---------------- eğitim birimleri ----------------
def _k26(veri) -> None:
    if (veri.train["date"] >= veri.cut).any():
        raise AssertionError("DUR (K26): kesimden sonra tarihli eğitim olayı")


def cift_birimleri(veri):
    """Tekil (müşteri, ürün) çiftleri, (cust_idx, item_idx) sırasıyla. Dönüş: u, i, yaş_gün."""
    _k26(veri)
    t = (veri.train.group_by(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))
         .agg(pl.col("day_idx").min().cast(pl.Int64).alias("yas")).sort("cust_idx", "item_idx"))
    return tuple(t[c].to_numpy() for c in ("cust_idx", "item_idx", "yas"))


def ay_birimleri(veri):
    """Mevsimli modellerde tekil (müşteri, ürün, ay) üçlüleri: aynı ürün farklı aylarda alındıysa her ay ayrı birimdir,
    yaş_gün o aydaki son alışverişe göredir. Dönüş: u, i, ay (0..11), yaş_gün."""
    _k26(veri)
    t = (veri.train.group_by(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64),
                             (pl.col("date").dt.month().cast(pl.Int64) - 1).alias("ay"))
         .agg(pl.col("day_idx").min().cast(pl.Int64).alias("yas")).sort("cust_idx", "item_idx", "ay"))
    return tuple(t[c].to_numpy() for c in ("cust_idx", "item_idx", "ay", "yas"))


def ornekleme_agirligi(yas: np.ndarray, tau: float) -> np.ndarray:
    w = np.exp(-yas.astype(np.float64) / float(tau))
    return w / w.sum()


def hedef_ayi(cut) -> int:
    """Tahmin ayı (0..11): hedef haftasının ortası. Yalnızca kesim tarihinden (K27, K55)."""
    return (cut + timedelta(days=HEDEF_ORTA_GUN)).month - 1


class AgirlikliSira:
    def _sira(self) -> np.ndarray:
        """Bir epoch'un birimleri: `self.w` ile ağırlıklı, iadeli, birim sayısı kadar (K56 a)."""
        n = self.u.size
        return self.rng.choice(n, size=n, replace=True, p=self.w)


# ---------------- havuzun içeriği ----------------
class Gecmis:
    """Çift tabanlı modellerde havuzdaki ürünler ve yaş kovaları (u, yas: modelin eğitim birimleri)."""

    def __init__(self, veri, u: np.ndarray, yas: np.ndarray, diziler: D.Diziler | None = None):
        S = diziler or D.Diziler(veri)
        bas = S.bofs[:-1]
        bcust, bgun = S.cust[bas], S.gun[bas]
        M = int(S.cut_gun) + 1
        anahtar, aranan = bcust * M + bgun, u * M + (S.cut_gun - yas)        # sepetler (müşteri, gün) sıralı
        self.sepet = np.searchsorted(anahtar, aranan)                        # birim -> sorgu anı olan sepet
        if not np.array_equal(anahtar[np.minimum(self.sepet, anahtar.size - 1)], aranan):
            raise AssertionError("DUR: eğitim biriminin alışveriş günü sepetlerde yok")
        c = np.arange(S.n_u)
        ilk = np.searchsorted(bcust, c)
        self.gun_e = self.sepet - ilk[u]                                     # birimden önceki alışveriş günü sayısı
        self.gun_t = np.searchsorted(bcust, c, side="right") - ilk           # kesimden önceki alışveriş günü sayısı
        self.n_i = S.n_i
        self.H_e, self.K_e = self._kur(S, bcust, bas, bgun)                  # sepet başına bir havuz
        self.H_t, self.K_t = self._kur(S, c, S.cofs[c + 1], np.full(c.size, S.cut_gun))

    @staticmethod
    def _kur(S, cust, e, T):
        H = np.zeros((cust.size, R.HAVUZ_L), dtype=np.int32)
        K = np.full((cust.size, R.HAVUZ_L), -1, dtype=np.int8)
        for a in range(0, cust.size, PARCA):
            s = slice(a, a + PARCA)
            H[s], K[s] = S.havuz(cust[s], e[s], T[s])
        return H, K

    @staticmethod
    def _cikar(H, K, cikar):
        H = H.astype(np.int64)
        return H, (K if cikar is None else np.where(H == cikar[:, None], np.int8(-1), K))

    def egitim(self, k: np.ndarray, cikar: np.ndarray):
        """Eğitim birimleri k: (H, kova), pozitif ürün `cikar` çıkarılmış."""
        s = self.sepet[k]
        return self._cikar(self.H_e[s], self.K_e[s], cikar)

    def tahmin(self, cust: np.ndarray, cikar: np.ndarray | None = None):
        return self._cikar(self.H_t[cust], self.K_t[cust], cikar)

    def adaylar(self, cu: np.ndarray, it: np.ndarray):
        """Müşterinin havuzunda da bulunan adaylar, parça parça: (satır, aday sütunu, ürün). Bunlar kendileri havuzdan
        çıkarılarak yeniden puanlanır."""
        pos = np.full(self.n_i, -1, dtype=np.int64)
        pos[it] = np.arange(it.size)
        H, K = self.tahmin(cu)
        r, j = np.nonzero((K >= 0) & (pos[H] >= 0))
        h = H[r, j]
        for a in range(0, r.size, LOO_PARCA):
            s = slice(a, a + LOO_PARCA)
            yield r[s], pos[h[s]], h[s]


def havuzla(dikkat: R.DikkatHavuz, E: torch.Tensor, H: np.ndarray, K: np.ndarray) -> torch.Tensor:
    """E: bütün ürünlerin vektörleri (n_i, d) -> havuz (Q, d)."""
    return dikkat(torch.nn.functional.embedding(torch.as_tensor(H, device=E.device), E), K)


def graf_puanla(dikkat, gecmis: Gecmis, hc: torch.Tensor, hi: torch.Tensor, b: torch.Tensor | None,
                cu: np.ndarray, it: np.ndarray) -> torch.Tensor:
    """Graf modellerinde tahmin: <hc_u + havuz, hi> + b."""
    t = lambda a: torch.as_tensor(a, device=hi.device)  # noqa: E731
    s = (hc[t(cu)] + havuzla(dikkat, hi, *gecmis.tahmin(cu))) @ hi[t(it)].T
    for r, c, h in gecmis.adaylar(cu, it):
        e = hc[t(cu[r])] + havuzla(dikkat, hi, *gecmis.tahmin(cu[r], h))
        s[t(r), t(c)] = (e * hi[t(h)]).sum(1)
    return s if b is None else s + b[t(it)][None, :]


# ---------------- mevsim (K56 b): `feats`, `feat`, `n_k`, `ay_vec`, `ay_b` alanları olan modeller ----------------
def mevsim_kur(m, emb) -> list:
    """A[ay] ve B_k[ay, özellik] tabloları. emb(n, dim) -> Embedding."""
    m.ay_vec = emb(12, m.c["d"])
    m.ay_b = torch.nn.ModuleList([emb(12 * n, 1) for n in m.n_k])
    return [m.ay_vec, m.ay_b]


def mevsim_skoru(m, items: torch.Tensor, ay: torch.Tensor) -> torch.Tensor:
    """s(ürün, ay) = <A[ay], özellik toplamı> + Σ_k B_k[ay, özellik_k]. ay: (B,) ya da skaler tensör."""
    f = m.feats[items]
    fv = sum(m.feat[k](f[:, k]) for k in range(len(m.n_k)))
    a = m.ay_vec(ay)
    s = (fv * a).sum(-1) if a.dim() == 2 else fv @ a
    for k, n in enumerate(m.n_k):
        s = s + m.ay_b[k](ay * n + f[:, k]).squeeze(-1)
    return s


def mevsim_l2(m, tp: torch.Tensor, tn: torch.Tensor, ay: torch.Tensor) -> torch.Tensor:
    def b(items):
        f = m.feats[items]
        return sum(m.ay_b[k](ay * n + f[:, k]).pow(2).sum() for k, n in enumerate(m.n_k))
    return m.ay_vec(ay).pow(2).sum() + b(tp) + b(tn)


class ZamanKarisimi(AgirlikliSira):
    """LightFM ve MLP'ye yakın dönem örneklemesi, mevsim ve öğrenilen readout ekler. Sınıf tanımında ana modelden ÖNCE
    yazılır: `class X(ZamanKarisimi, AnaModel)`. Modele özgü kancalar: `_cift`, `_havuz_keep`, `_kip`."""

    def _cift(self, eu: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Eşleşmiş (müşteri, ürün) çiftlerinin sapmasız skoru, (B,)."""
        raise NotImplementedError

    def _havuz_keep(self, n: int):
        """Havuzdaki ürünlerde `_item`'a verilecek keep (kimlik kısmı tutulur)."""
        return None

    def _kip(self, egitim: bool) -> None:
        """Eğitim / değerlendirme kipi (dropout'lu modellerde)."""

    def _zaman_kur(self, veri, mevsim: bool) -> None:
        """Ana modelin __init__'inden SONRA çağrılır (ana modelin parametreleri ve RNG sırası değişmez)."""
        self.mevsim = mevsim
        ek = []
        if mevsim:
            self.u, self.i, self.ay, yas = ay_birimleri(veri)
            self.hedef_ay = hedef_ayi(veri.cut)
            self.n_k = [int(self.feats[:, k].max()) + 1 for k in range(self.feats.shape[1])]

            def emb(n, dim):
                e = torch.nn.Embedding(n, dim).to(self.device)
                torch.nn.init.normal_(e.weight, std=self.c["init_std"])
                return e

            ek += mevsim_kur(self, emb)
        else:
            self.u, self.i, yas = cift_birimleri(veri)
        self.w = ornekleme_agirligi(yas, self.c["tau"])
        self.gecmis = Gecmis(veri, self.u, yas)
        self.dikkat = R.DikkatHavuz(self.c["d"]).to(self.device)
        self.modules = torch.nn.ModuleList(list(self.modules) + ek + [self.dikkat])
        self.opt = torch.optim.Adam(self.modules.parameters(), lr=self.c["lr"])

    def _havuz(self, H: np.ndarray, K: np.ndarray) -> torch.Tensor:
        v, _ = self._item(torch.as_tensor(H.reshape(-1), device=self.device), self._havuz_keep(H.size))
        return self.dikkat(v.view(*H.shape, -1), K)

    def _hedef_sapma(self, b: torch.Tensor, ti: torch.Tensor) -> torch.Tensor:
        """Tahminde ürün sapması + hedef ayının mevsim terimi."""
        return b + mevsim_skoru(self, ti, torch.tensor(self.hedef_ay, device=self.device)) if self.mevsim else b

    def _loo_duzelt(self, s: torch.Tensor, e_id: torch.Tensor, cu: np.ndarray, it: np.ndarray, cift_skoru) -> None:
        """Geçmişteki adayları ürün havuzdan çıkarılarak yeniden puanlar (s yerinde değişir). cift_skoru(e, th):
        müşteri vektörleri e ve ürünler th için sapmalı çift skoru."""
        for r, c, h in self.gecmis.adaylar(cu, it):
            tr, tc, th = (torch.as_tensor(a, device=self.device) for a in (r, c, h))
            s[tr, tc] = cift_skoru(e_id[tr] + self._havuz(*self.gecmis.tahmin(cu[r], h)), th)

    def _bpr_k(self, k: np.ndarray, train: bool):
        """k: birim indisleri. Dönüş: BPR kaybı, L2 terimi."""
        u, p = self.u[k], self.i[k]
        n = self._negatives(u)
        tu, tp, tn = (torch.as_tensor(a, device=self.device) for a in (u, p, n))
        e_id = self.user(tu)
        eu = e_id + self._havuz(*self.gecmis.egitim(k, p))
        vp, bp = self._item(tp, self._keep(p, train))
        vn, bn = self._item(tn, self._keep(n, train))
        x = self._cift(eu, vp) + bp - self._cift(eu, vn) - bn
        reg = e_id.pow(2).sum() + vp.pow(2).sum() + vn.pow(2).sum()
        if self.mevsim:
            ay = torch.as_tensor(self.ay[k], device=self.device)
            x = x + mevsim_skoru(self, tp, ay) - mevsim_skoru(self, tn, ay)
            reg = reg + mevsim_l2(self, tp, tn, ay)
        return torch.nn.functional.softplus(-x).mean(), reg / (2 * len(u))

    def initial_loss(self) -> float:
        """K25: eğitimsiz BPR kaybı (ln 2 ≈ 0,693 beklenir); bir batch, güncelleme yok."""
        self._kip(False)
        with torch.no_grad():
            k = self.rng.choice(self.u.size, min(self.c["batch"], self.u.size), replace=False)
            return float(self._bpr_k(k, train=False)[0])

    def fit_epoch(self, epoch: int) -> float:
        self._item_cache = None
        self._kip(True)
        order = self._sira()
        tot, nb = 0.0, 0
        for s in range(0, order.size, self.c["batch"]):
            loss, reg = self._bpr_k(order[s:s + self.c["batch"]], train=True)
            self.opt.zero_grad()
            (loss + self.c["l2"] * reg).backward()
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        self._kip(False)
        print(self.dikkat.ozet(), flush=True)
        return tot / max(nb, 1)
