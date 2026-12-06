"""Zaman bileşenlerinin ortak kodu (Ekip kararları madde 11, kural belgesi K55-K56).

Bütün zaman modelleri (`lightfm_zaman.py`, `mlp_zaman.py`, `lightgcn_zaman.py`) ve zamanı kullanacak yeni modeller
bu dosyayı kullanır; tanımlar tek yerdedir. Her şey yalnızca eğitim döneminden (`veri.train`, date < cut) ve sorgu
anında bilinen takvim tarihinden gelir (K14, K26, K27, K55).

1. Yakın dönem ağırlığı (`tau`): her epoch'ta eğitim birimleri w = exp(-yaş_gün / τ) ile orantılı olasılıkla
   (iadeli, birim sayısı kadar) çekilir; yaş_gün = birimin eğitimdeki EN SON alışverişinden kesime gün (`day_idx`'in
   en küçüğü; ALS ile aynı tanım, madde 3). tau = None (yalnızca testlerde): düz karıştırma (`rng.permutation`). -> `zaman_agirligi`,
   `AgirlikliSira`.
2. Mevsim (`mevsim` = "ay"; yalnızca ürün özelliği kullanan modellerde): skora s(ürün, ay) = <A[ay], f(ürün)> +
   Σ_k B_k[ay, özellik_k(ürün)] eklenir; f(ürün) = özellik gömmelerinin toplamı (kimlik hariç), A ve B_k L2'ye girer.
   Eğitim birimi (müşteri, ürün, ay) üçlüsüdür (farklı aylarda alınan ürün her ayıyla ayrı birim; τ ağırlığı o
   aydaki son alışverişe göre); tahminde ay = hedef haftasının ortası (cut + 3 gün). -> `ay_birimleri`, `hedef_ayi`.
3. Pooled readout (`readout` = "havuz"): müşteri vektörü = kimlik gömmesi + son HAVUZ_L (50) tekil ürünün
   temsillerinin ağırlıklı ortalaması, a_j ∝ exp(-yaş_j/τ) (τ yoksa eşit). Puanlanan ürün havuzdan çıkarılır:
   eğitimde pozitif ürün (ezber olmaz), tahminde aday (geçmişteki aday kendi vektörüyle bonus almaz); tanım her
   yerde aynıdır. Ağırlıklar log ölçeğinde (eski müşteride float32'de sıfıra inmez). Yeni parametre yoktur.
   -> `gecmis_havuzu`, `havuz_agirligi`, `ZamanKarisimi._havuz`, `ZamanKarisimi._loo_duzelt`.

`ZamanKarisimi`, BPR'lı ve ürün özellikli ana modellere (LightFM, MLP) üç bileşeni ekler. Ana modelden beklenen:
`c`, `u`, `i`, `rng`, `device`, `n_u`, `n_i`, `feats`, `feat`, `user`, `modules`, `opt`, `_item`, `_keep`,
`_negatives`, `_bpr`. Modele özgü kısımlar üç kancadır: `_cift` (çift skoru), `_havuz_keep` (havuzda ürün
temsili), `_kip` (eğitim / değerlendirme kipi). Bileşenler kapalıyken model ana modelle birebir aynıdır (testli).

Baz ve arama alanı (K56 d, v1.5): `BAZ_ZAMAN` = τ 14 + mevsim ay + readout havuz; ayarda τ ∈ `TAU_ALANI` = {7, 14,
28, 56}, mevsim ve readout her zaman açık. Bütün zamanlı modeller (LightFM-zaman, MLP-zaman, LightGCN-zaman,
GraphSAGE, Two-Tower) bu iki sabiti kullanır.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl
import torch

# K56 d (v1.5): baz zamanlıdır ve sonuç her zaman zamanlıdır. Ayarda yalnızca τ'nun değeri aranır (τ = yok alanda
# yok); mevsim (özellikli modellerde) ve readout her zaman açıktır. Kapalı seçenekler kodda kalır (yalnızca birim
# testleri için: kapalıyken ana modelle birebir aynılık).
TAU_ALANI = [7.0, 14.0, 28.0, 56.0]
BAZ_ZAMAN = {"tau": 14.0, "mevsim": "ay", "readout": "havuz"}
MEVSIM_ALANI = ["yok", "ay"]
READOUT_ALANI = ["yok", "havuz"]
HEDEF_ORTA_GUN = 3          # hedef haftası [cut, cut+6]; tahmin ayı = cut + 3 günün ayı
HAVUZ_L = 50                # pooled readout: müşterinin eğitimdeki son 50 tekil ürünü (SASRec'in dizi boyu)
LOO_PARCA = 4096            # tahminde havuzdan çıkarmalı yeniden puanlanan çift sayısı (parça)


def _k26(veri) -> None:
    if (veri.train["date"] >= veri.cut).any():
        raise AssertionError("DUR (K26): kesimden sonra tarihli eğitim olayı")


def zaman_agirligi(veri, u: np.ndarray, i: np.ndarray, tau) -> np.ndarray | None:
    """(u, i) sırasındaki tekil çiftler için normalize exp(-yaş/τ); τ yoksa None."""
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
    _k26(veri)
    b = (veri.train.group_by(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64),
                             (pl.col("date").dt.month().cast(pl.Int64) - 1).alias("ay"))
         .agg(pl.col("day_idx").min().alias("yas")).sort("cust_idx", "item_idx", "ay"))
    return (b["cust_idx"].to_numpy(), b["item_idx"].to_numpy(), b["ay"].to_numpy(),
            b["yas"].to_numpy().astype(np.float64))


def gecmis_havuzu(veri, n_u: int, L: int, tau):
    """Pooled readout geçmişi: her müşterinin eğitimdeki son L tekil ürünü (en yeni önce; eşitlikte item_idx) ve
    log-ağırlıkları -yaş_gün/τ (τ yoksa 0). Dönüş: H (n_u, L) ürün, LW (n_u, L) float64 log-ağırlık (dolgu -inf).
    Ağırlık log ölçeğinde tutulur: exp(-yaş/τ) float32'de eski müşterilerde sıfıra iner (τ=7, yaş > ~600 gün)."""
    _k26(veri)
    g = (veri.train.group_by(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))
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
    havuzdan çıkarılır (puanlanan ürün; eğitimde ve tahminde aynı tanım). Satır maksimumu çıkarılarak normalize
    edilir (ortalama ölçekten bağımsızdır)."""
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


def secenek_kontrolu(c: dict, mevsim: bool = True) -> None:
    """Ayardaki zaman seçenekleri geçerli mi (yanlış yazım sessizce "kapalı" sayılmasın)."""
    if mevsim and c["mevsim"] not in MEVSIM_ALANI:
        raise ValueError(f"mevsim {MEVSIM_ALANI} içinden olmalı")
    if c["readout"] not in READOUT_ALANI:
        raise ValueError(f"readout {READOUT_ALANI} içinden olmalı")


class AgirlikliSira:
    """Yakın dönem ağırlığı: `self.w` None ise düz karıştırma, değilse ağırlıklı iadeli çekim (birim sayısı kadar)."""

    def _sira(self) -> np.ndarray:
        n = self.u.size
        return self.rng.permutation(n) if self.w is None else self.rng.choice(n, size=n, replace=True, p=self.w)


class ZamanKarisimi(AgirlikliSira):
    """BPR'lı, ürün özellikli ana modellere (LightFM, MLP) τ, mevsim ve pooled readout ekler (modül belgesine bakın).
    Sınıf tanımında ana modelden ÖNCE yazılır: `class XZaman(ZamanKarisimi, X)`."""

    # ---- modele özgü kancalar ----
    def _cift(self, eu: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Eşleşmiş (müşteri, ürün) çiftlerinin sapmasız skoru, (B,)."""
        raise NotImplementedError

    def _havuz_keep(self, n: int):
        """Havuzdaki ürün temsillerinde `_item`'a verilecek keep (kimlik kısmı tutulur)."""
        return None

    def _kip(self, egitim: bool) -> None:
        """Eğitim / değerlendirme kipi (dropout'lu modellerde)."""

    # ---- kurulum ----
    def _zaman_kur(self, veri, mevsim_tanimli: bool) -> None:
        """Ana modelin __init__'inden SONRA çağrılır (ana modelin parametreleri ve RNG sırası değişmez)."""
        self.mevsim = self.c["mevsim"] == "ay" and mevsim_tanimli
        if self.mevsim:      # eğitim birimleri (müşteri, ürün, ay) üçlüleri; negatifler için pozitif çiftler aynı
            self.u, self.i, self.ay, yas = ay_birimleri(veri)
            w = None if self.c["tau"] is None else np.exp(-yas / float(self.c["tau"]))
            self.w = None if w is None else w / w.sum()
        else:
            self.w = zaman_agirligi(veri, self.u, self.i, self.c["tau"])
        if self.mevsim:
            self.hedef_ay = hedef_ayi(veri.cut)
            self.n_k = [int(self.feats[:, k].max()) + 1 for k in range(self.feats.shape[1])]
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

    # ---- mevsim ----
    def _mevsim(self, items: torch.Tensor, ay: torch.Tensor) -> torch.Tensor:
        """s(ürün, ay) = <A[ay], özellik toplamı> + Σ_k B_k[ay, özellik_k]. ay: (B,) ya da skaler tensör."""
        f = self.feats[items]
        fv = sum(self.feat[k](f[:, k]) for k in range(len(self.n_k)))
        a = self.ay_vec(ay)
        s = (fv * a).sum(-1) if a.dim() == 2 else fv @ a
        for k, n in enumerate(self.n_k):
            s = s + self.ay_b[k](ay * n + f[:, k]).squeeze(-1)
        return s

    def _mevsim_l2(self, items: torch.Tensor, ay: torch.Tensor) -> torch.Tensor:
        """B_k[ay, özellik] sapmalarının kare toplamı (12 kat parametre, seyrek: L2'ye girer)."""
        f = self.feats[items]
        return sum(self.ay_b[k](ay * n + f[:, k]).pow(2).sum() for k, n in enumerate(self.n_k))

    def _mevsim_onbellek(self, v: torch.Tensor, b: torch.Tensor, ti: torch.Tensor) -> torch.Tensor:
        """Tahminde ürün sapmasına hedef ayının mevsim terimi eklenir."""
        return b + self._mevsim(ti, torch.tensor(self.hedef_ay, device=self.device))

    # ---- pooled readout ----
    def _havuz(self, users: np.ndarray, cikar: np.ndarray | None = None) -> torch.Tensor:
        """Müşterinin son ürünlerinin ağırlıklı ortalaması Σ a_j·v_j, a_j ∝ exp(-yaş_j/τ); cikar: puanlanan ürün
        havuzdan çıkarılır (eğitimde pozitif, tahminde aday)."""
        H = self.H[users]
        W = havuz_agirligi(self.LW[users], H, cikar)
        th = torch.as_tensor(H.reshape(-1), device=self.device)
        v, _ = self._item(th, self._havuz_keep(th.numel()))
        v = v.view(H.shape[0], H.shape[1], -1)
        return (v * torch.as_tensor(W, device=self.device)[..., None]).sum(1)

    def _gecmis_adaylari(self, cu: np.ndarray, it: np.ndarray):
        """Tahminde müşterinin havuzunda olan adaylar: (satır, aday sütunu, ürün)."""
        pos = np.full(self.n_i, -1, dtype=np.int64)
        pos[it] = np.arange(it.size)
        H = self.H[cu]
        ok = np.isfinite(self.LW[cu]) & (pos[H] >= 0)
        r, j = np.nonzero(ok)
        return r, pos[H[r, j]], H[r, j]

    def _loo_duzelt(self, s: torch.Tensor, e_id: torch.Tensor, cu: np.ndarray, it: np.ndarray, cift_skoru) -> None:
        """Geçmişteki adayları ürün havuzdan çıkarılarak yeniden puanlar (s yerinde değişir). cift_skoru(e, th):
        müşteri vektörleri e ve ürünler th için sapmalı çift skoru."""
        r, c, h = self._gecmis_adaylari(cu, it)
        for a in range(0, r.size, LOO_PARCA):
            rr, cc, hh = r[a:a + LOO_PARCA], c[a:a + LOO_PARCA], h[a:a + LOO_PARCA]
            th = torch.as_tensor(hh, device=self.device)
            trr = torch.as_tensor(rr, device=self.device)
            e = e_id[trr] + self._havuz(cu[rr], cikar=hh)
            s[trr, torch.as_tensor(cc, device=self.device)] = cift_skoru(e, th)

    # ---- eğitim ----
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
        x = self._cift(eu, vp) + bp - self._cift(eu, vn) - bn
        reg = e_id.pow(2).sum() + vp.pow(2).sum() + vn.pow(2).sum()
        if self.mevsim:
            ay = torch.as_tensor(self.ay[k], device=self.device)
            x = x + self._mevsim(tp, ay) - self._mevsim(tn, ay)
            reg = reg + self.ay_vec(ay).pow(2).sum() + self._mevsim_l2(tp, ay) + self._mevsim_l2(tn, ay)
        loss = torch.nn.functional.softplus(-x).mean()
        return loss, reg / (2 * len(u))

    def initial_loss(self) -> float:
        """K25: eğitimsiz BPR kaybı (ln 2 ≈ 0,693 beklenir); bir batch, güncelleme yok."""
        self._kip(False)
        with torch.no_grad():
            k = self.rng.choice(self.u.size, min(self.c["batch"], self.u.size), replace=False)
            loss, _ = self._bpr_k(k, train=False)
        return float(loss)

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
        return tot / max(nb, 1)
