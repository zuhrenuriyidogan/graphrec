"""Eğitim sonrası karışım katmanı: skor' = skor/σ + β·pop(i) + γ·h(u,i)   (DEGISIKLIKLER §21)

h(u,i): müşterinin kesimden ÖNCE aldığı ürünler için > 0, diğerlerinde 0.
pop(i): log1p(son 14 gün satışı) / en büyüğü. σ: modelin ham skorunun standart sapması.
İsteğe bağlı W: son W günde hiç satılmayan ürünler önerilmez (müşterinin kendi ürünleri elenmez).

Mevcut hiçbir dosyayı değiştirmez; puanlama paketin puanlayıcısıyla yapılır (K18). Görev maskeleri
puanlayıcıdan gelir: next_distinct yalnız son sepeti, new_item bütün geçmişi çıkarır (K8).
Yalnız veri.train (date < cut) ve veri.item_dyn kullanılır (K55).
"""
from __future__ import annotations

import numpy as np
import polars as pl

BICIMLER = ("ikili", "yakinlik14", "yakinlik56", "sayi")
SIGMA_MUSTERI = 512
TABAN_K = 20


def pop_vektoru(item_dyn: pl.DataFrame, n_items: int) -> np.ndarray:
    n = np.zeros(n_items, dtype=np.float64)
    n[item_dyn["item_idx"].to_numpy()] = item_dyn["n_last14"].fill_null(0).to_numpy()
    p = np.log1p(n)
    return p / p.max() if p.max() > 0 else p


def satis_maskesi(item_dyn: pl.DataFrame, n_items: int, w: int) -> np.ndarray:
    n = np.zeros(n_items, dtype=np.float64)
    n[item_dyn["item_idx"].to_numpy()] = item_dyn[f"n_last{w}"].fill_null(0).to_numpy()
    return n > 0


def gecmis_tablosu(train: pl.DataFrame) -> pl.DataFrame:
    """(cust_idx, item_idx) başına: yas = son alımdan kesime gün, n_gun = alındığı farklı gün sayısı."""
    return (train.group_by("cust_idx", "item_idx")
            .agg(pl.col("day_idx").min().alias("yas"), pl.col("day_idx").n_unique().alias("n_gun"))
            .with_columns(pl.col("cust_idx").cast(pl.Int32), pl.col("item_idx").cast(pl.Int32))
            .sort("cust_idx", "item_idx"))


def h_degeri(yas: np.ndarray, n_gun: np.ndarray, bicim: str) -> np.ndarray:
    """ikili: 1. yakinlikT: exp(-yas/T). sayi: log2(1 + n_gun)."""
    yas, n_gun = np.asarray(yas, np.float64), np.asarray(n_gun, np.float64)
    if bicim == "ikili":
        return np.ones_like(yas)
    if bicim.startswith("yakinlik"):
        return np.exp(-yas / float(bicim[len("yakinlik"):]))
    if bicim == "sayi":
        return np.log2(1.0 + n_gun)
    raise ValueError(f"bilinmeyen biçim: {bicim}")


def sigma_olc(model, veri, batch: int = 128) -> float:
    """Model, pencere ve seed başına tek sabit: ilk 512 eğitim müşterisinin, son 14 günde satılan ürünlerdeki
    ham skorlarının standart sapması. Hedeflere bakmaz."""
    if getattr(model, "sabit_sigma", None) is not None:
        return float(model.sabit_sigma)
    cu = np.unique(veri.train["cust_idx"].to_numpy())[:SIGMA_MUSTERI].astype(np.int64)
    ref = np.flatnonzero(satis_maskesi(veri.item_dyn, veri.n_items, 14)).astype(np.int64)
    parca = [np.asarray(model.score_batch(cu[a:a + batch], ref), dtype=np.float64) for a in range(0, cu.size, batch)]
    s = float(np.std(np.concatenate(parca)))
    if not np.isfinite(s) or s <= 0:
        raise ValueError("DUR: σ sıfır ya da sonlu değil")
    return s


class Modelsiz:
    """Kontrol: model skoru yok. skor' = β·pop + γ·h. Modelin katkısı bu kontrole göre ölçülür."""
    sabit_sigma = 1.0
    device = "cpu"

    def score_batch(self, cust_idx, item_idx) -> np.ndarray:
        return np.zeros((len(cust_idx), len(item_idx)))


class GecmisKarisim:
    """`sablon.tahmin` / `sablon.tam_puanla` için model sarmalayıcısı; eğitim metotları alttaki modele gider."""

    def __init__(self, model, veri, beta: float = 0.0, gamma: float = 0.0, bicim: str = "ikili",
                 W: int | None = None, sigma: float | None = None):
        if gamma < 0 or beta < 0:
            raise ValueError("beta ve gamma negatif olamaz")
        if bicim not in BICIMLER:
            raise ValueError(f"bicim {BICIMLER} içinden olmalı")
        self.m, self.veri = model, veri
        self.beta, self.gamma, self.bicim, self.W, self._sigma = float(beta), float(gamma), bicim, W, sigma
        self.pop = pop_vektoru(veri.item_dyn, veri.n_items)
        self.satan = None if W is None else satis_maskesi(veri.item_dyn, veri.n_items, W)
        g = gecmis_tablosu(veri.train)
        self.g_urun = g["item_idx"].to_numpy()
        self.g_h = h_degeri(g["yas"].to_numpy(), g["n_gun"].to_numpy(), bicim)
        self.g_ofs = np.searchsorted(g["cust_idx"].to_numpy(), np.arange(veri.n_customers + 1))

    def __getattr__(self, ad):
        if ad == "m":
            raise AttributeError(ad)
        return getattr(self.m, ad)

    @property
    def sigma(self) -> float:
        if self._sigma is None:              # ilk puanlamada: eğitim ya da set_state sonrasında
            self._sigma = sigma_olc(self.m, self.veri)
        return self._sigma

    def set_state(self, state):
        self._sigma = None
        self.m.set_state(state)

    def fit_epoch(self, epoch):
        self._sigma = None
        return self.m.fit_epoch(epoch)

    def score_batch(self, cust_idx, item_idx) -> np.ndarray:
        cu, it = np.asarray(cust_idx, np.int64), np.asarray(item_idx, np.int64)
        s = np.asarray(self.m.score_batch(cu, it), dtype=np.float64) / self.sigma
        s = s + self.beta * self.pop[it][None, :]
        sutun = np.full(self.veri.n_items, -1, np.int64)
        sutun[it] = np.arange(it.size)
        satirlar, sutunlar, degerler = [], [], []
        for r, c in enumerate(cu):
            a, b = self.g_ofs[c], self.g_ofs[c + 1]
            j = sutun[self.g_urun[a:b]]
            var = j >= 0
            satirlar.append(np.full(int(var.sum()), r))
            sutunlar.append(j[var])
            degerler.append(self.g_h[a:b][var])
        r = np.concatenate(satirlar)
        j = np.concatenate(sutunlar)
        h = np.concatenate(degerler)
        if self.satan is not None:           # W filtresi: geçmiş ürünler korunur
            korunan = s[r, j].copy()
            s[:, ~self.satan[it]] = -1e12
            s[r, j] = korunan
        s[r, j] += self.gamma * h
        return s


# ---------------------------------------------------------------------------------------------
# Izgara: taban skor müşteri başına bir kez hesaplanır. γ ≥ 0 olduğundan birleşik top-10,
# (tabanın top-20'si) ∪ (geçmiş ürünler) kümesinin içindedir; ızgara bu küçük aday kümesinde koşulur.
# ---------------------------------------------------------------------------------------------
def adaylar(model, veri, wd, tk, musteriler: np.ndarray, betalar, Wler=(None,), batch: int = 256, sigma=None):
    """Dönüş: {(beta, W): DataFrame[cust_idx, item_idx, x, yas, n_gun]} (x = skor/σ + β·pop; yas null = geçmişte yok).
    next_distinct / sıcak havuz."""
    items = wd.pools["warm"].to_numpy().astype(np.int64)
    musteriler = np.asarray(musteriler, np.int64)
    masked = wd.masked_dict("next_distinct", musteriler.tolist())
    pop = pop_vektoru(veri.item_dyn, veri.n_items)[items]
    satan = {W: None if W is None else satis_maskesi(veri.item_dyn, veri.n_items, W)[items] for W in Wler}
    sigma = sigma_olc(model, veri) if sigma is None else sigma
    sutun = np.full(veri.n_items, -1, np.int64)
    sutun[items] = np.arange(items.size)
    son = wd.last_basket.select(pl.col("cust_idx").cast(pl.Int32), pl.col("item_idx").cast(pl.Int32))
    hist = (gecmis_tablosu(veri.train).filter(pl.col("cust_idx").is_in(musteriler.astype(np.int32)))
            .join(son, on=["cust_idx", "item_idx"], how="anti"))
    hist = hist.filter(pl.Series(sutun[hist["item_idx"].to_numpy()] >= 0))
    out = {(b, W): [] for b in betalar for W in Wler}
    for a in range(0, musteriler.size, batch):
        cu = musteriler[a:a + batch]
        s = np.asarray(model.score_batch(cu, items), dtype=np.float64) / sigma
        hp = hist.filter(pl.col("cust_idx").is_in(cu.astype(np.int32))).sort("cust_idx", "item_idx")
        satir_of = {int(c): r for r, c in enumerate(cu)}
        r = np.fromiter((satir_of[c] for c in hp["cust_idx"].to_list()), np.int64, hp.height)
        j = sutun[hp["item_idx"].to_numpy()]
        for b in betalar:
            x = s + b * pop[None, :]
            for W in Wler:
                y = x
                if W is not None:
                    y = x.copy()
                    y[:, ~satan[W]] = -1e12
                top = tk.topk_from_matrix(cu, y, items, "next_distinct", masked).select(
                    pl.col("cust_idx").cast(pl.Int32), pl.col("item_idx").cast(pl.Int32))
                t_r = np.fromiter((satir_of[c] for c in top["cust_idx"].to_list()), np.int64, top.height)
                t_j = sutun[top["item_idx"].to_numpy()]
                kendi = hp.with_columns(pl.Series("x", x[r, j]))
                diger = (top.with_columns(pl.Series("x", x[t_r, t_j]))
                         .join(hp, on=["cust_idx", "item_idx"], how="anti")
                         .with_columns(pl.lit(None, hp.schema["yas"]).alias("yas"),
                                       pl.lit(None, hp.schema["n_gun"]).alias("n_gun")))
                cols = ["cust_idx", "item_idx", "x", "yas", "n_gun"]
                out[(b, W)].append(pl.concat([kendi.select(cols), diger.select(cols)]))
    return {k: pl.concat(v) for k, v in out.items()}


def sirala(aday: pl.DataFrame, gamma: float, bicim: str, tie_key_expr) -> pl.DataFrame:
    """Aday tablosundan top-20 (cust_idx, rank, item_idx); eşitlikte K17 tie_key."""
    var = aday["yas"].is_not_null().to_numpy()
    h = np.zeros(aday.height)
    h[var] = h_degeri(aday["yas"].to_numpy()[var], aday["n_gun"].to_numpy()[var], bicim)
    return (aday.with_columns(pl.Series("y", aday["x"].to_numpy() + gamma * h), tie_key_expr())
            .sort(["cust_idx", "y", "tie_key"], descending=[False, True, False])
            .with_columns(pl.int_range(1, pl.len() + 1).over("cust_idx").cast(pl.Int32).alias("rank"))
            .filter(pl.col("rank") <= TABAN_K)
            .select("cust_idx", "rank", "item_idx"))
