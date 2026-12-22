"""ALS (Bölüm 3, model 1; Kişi 4) -- ortak şablonun ModelArayuzu'na uyar. CPU'da koşar (`implicit`).

Girdi: tekil (müşteri, ürün) çiftleri, yalnızca eğitim dönemi (`veri.train`, date < cut).
Güven: c = 1 + α·w, w = exp(−yaş_gün / τ) (Bölüm 3 notu); τ yoksa w = 1.
yaş_gün = çiftin eğitimdeki EN SON alışverişinden kesime kadar geçen gün (`day_idx`'in en küçüğü). Belge
"yaş_gün"ü tanımlamıyor; bu seçim ekip onayına açıktır (README §6).
Epoch yok: iterasyon sayısı ayar parametresidir (K21); şablon fit_epoch'u bir kez çağırır.
Cold ürünler (eğitimde hiç alınmamış): S2 (K40, `cold_s2.py`): ürün vektörü özellik uzayındaki en yakın 20 sıcak
ürünün vektörlerinden; yalnızca puanlanan ürünlerde cold varsa (tam havuz) kurulur, eğitimi etkilemez.

Baz: f128, reg 0,1, α 10, 3 iterasyon, τ 28 gün. Varyantlar: τ 14; τ yok; f256; α 40.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp

from hm_model import cold_s2 as S2

try:
    from implicit.cpu.als import AlternatingLeastSquares
except ImportError as e:  # Kaggle'da: !pip install -q implicit
    raise ImportError("ALS için `implicit` gerekli: pip install implicit") from e

BAGIMLI = {"cold_s2.py": "2a303057110eb7b80956ef252b51842bdfb7b4269424cf2fd0e3c0c325359de0"}
S2.surum_kontrolu(BAGIMLI)

BAZ = {"factors": 128, "reg": 0.1, "alpha": 10.0, "iterations": 3, "tau": 28.0, "num_threads": 0}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "tau14": {"tau": 14.0}, "tau_yok": {"tau": None}, "f256": {"factors": 256},
              "alpha40": {"alpha": 40.0}}
# Optuna arama alanı (Ekip kararları madde 10): baz ve Bölüm 3'teki 4 varyant alanın içinde.
ARAMA_ALANI = {"factors": ("kat", [64, 128, 256]), "reg": ("log", 0.01, 1.0), "alpha": ("log", 1.0, 100.0),
               "iterations": ("kat", [3, 5, 10]), "tau": ("kat", [7.0, 14.0, 28.0, 56.0, None])}


class ALS:
    epoch_based = False
    loss_type = "none"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        self.c = c
        self.seed = seed
        self.n_u, self.n_i = veri.n_customers, veri.n_items
        pairs = (veri.train.group_by("cust_idx", "item_idx").agg(pl.col("day_idx").min().alias("yas"))
                 .sort("cust_idx", "item_idx"))                       # deterministik sıra
        tau = c["tau"]
        w = np.ones(pairs.height) if tau is None else np.exp(-pairs["yas"].to_numpy() / float(tau))
        # implicit (0.7.3) verilen değeri alpha ile çarpıp doğrudan güven sayar: 1 + α·w burada kurulur, alpha = 1.
        conf = 1.0 + float(c["alpha"]) * w
        self.ui = sp.csr_matrix((conf.astype(np.float32), (pairs["cust_idx"].to_numpy(), pairs["item_idx"].to_numpy())),
                                shape=(self.n_u, self.n_i))
        self.is_cold = np.ones(self.n_i, dtype=bool)
        self.is_cold[np.unique(pairs["item_idx"].to_numpy())] = False
        self.s2, self._s2 = S2.S2(veri.item_static, self.is_cold), S2.Onbellek()   # K40 komşu havuzu: eğitim sıcakları
        self.model = AlternatingLeastSquares(factors=c["factors"], regularization=c["reg"], alpha=1.0,
                                             iterations=c["iterations"], random_state=seed,
                                             num_threads=c["num_threads"], calculate_training_loss=False)

    def initial_loss(self):
        return None

    def n_softmax_classes(self):
        return None

    def fit_epoch(self, epoch: int):
        self.model.fit(self.ui, show_progress=False)
        return None

    def score_batch(self, cust_idx, item_idx):
        u = self.model.user_factors[np.asarray(cust_idx, dtype=np.int64)]
        it = np.asarray(item_idx, dtype=np.int64)
        V = self.model.item_factors
        if self.is_cold[it].any():                                   # S2: cold satırlar doldurulmuş kopya
            V = self._s2.al((V,), lambda: self.s2.doldur(self.model.item_factors))
        return u @ V[it].T

    def get_state(self):
        return {"user_factors": self.model.user_factors.copy(), "item_factors": self.model.item_factors.copy()}

    def set_state(self, state) -> None:
        if state is not None:
            self.model.user_factors = state["user_factors"].copy()
            self.model.item_factors = state["item_factors"].copy()


def model_kur(veri, config, seed):
    return ALS(veri, config, seed)
