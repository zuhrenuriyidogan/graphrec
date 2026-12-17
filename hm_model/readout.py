"""Öğrenilen pooled readout (attention): bütün modellerin ortak havuz ağırlıkları (Ekip kararları madde 14, kural belgesi v1.7).

    l_j = qᵀ tanh(W v_j) + b[yaş_kovası_j]        a = softmax(l)        havuz = Σ_j a_j v_j
    müşteri temsili = modelin müşteri vektörü + havuz   (Two-Tower: havuz kullanıcı kulesinin girdisi)

v_j: müşterinin son HAVUZ_L (50) tekil ürününün model içindeki vektörü. W (d×d), q (d) ve b (8 yaş kovası) modelle
birlikte, aynı kayıptan öğrenilir: d = 64'te 4096 + 64 + 8 = 4168, d = 128'de 16520 parametre. b sıfırdan başlar:
yakın alışverişin daha önemli olduğu modele verilmez, veriden öğrenilir. Formül (exp(-yaş/τ)) yoktur.

Havuzun içeriği (sızıntı yok): yalnızca sorgu anından ÖNCEKİ günlerin ürünleri, yaş sorgu anına göre. Sorgu anı
eğitimde tahmin edilen alışverişin günü, tahminde kesimdir (K55). Puanlanan ürün havuzdan çıkarılır, kalan ağırlıklar
yeniden normalize edilir. Havuz boşsa havuz vektörü 0'dır. Havuzu `dizi.py` (dizi modelleri) ve `zaman.py` (çift tabanlı
modeller) kurar; bu dosya yalnızca ağırlıkları öğrenir.

Dosya sırası: readout.py -> dizi.py -> zaman.py -> modeller. Her model, kullandığı ortak dosyaların sha256'sını
`BAGIMLI` sözlüğünde taşır (`surum_kontrolu`): ortak kod değişirse koşu kaydındaki model sha256'sı da değişir. Sözlükleri
`kaggle_pasteable/uret_model_defterleri.py` günceller.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

HAVUZ_L = 50                                               # müşterinin son 50 tekil ürünü
KOVA_SINIR = np.array([7, 14, 28, 56, 112, 224, 364])      # gün; son kova: 365 ve üstü
KOVA_AD = ["1-7", "8-14", "15-28", "29-56", "57-112", "113-224", "225-364", "365+"]
N_KOVA = len(KOVA_AD)
MASKE = -1e9


def surum_kontrolu(bagimli: dict) -> None:
    for ad, beklenen in bagimli.items():
        if hashlib.sha256((Path(__file__).parent / ad).read_bytes()).hexdigest() != beklenen:
            raise SystemExit(f"DUR: hm_model/{ad} değişmiş; python kaggle_pasteable/uret_model_defterleri.py . ile güncelleyin")


def yas_kovasi(yas: np.ndarray) -> np.ndarray:
    """yaş_gün -> kova (int8); dolgu (-1) -1 kalır. Sorgu anından önce olmayan ürün (yaş 0) sızıntıdır: DUR."""
    if (yas == 0).any() or (yas < -1).any():
        raise AssertionError("DUR (K55): havuzda sorgu anından önce olmayan ürün var")
    return np.where(yas > 0, np.searchsorted(KOVA_SINIR, yas, side="left"), -1).astype(np.int8)


class DikkatHavuz(torch.nn.Module):
    """Öğrenilen havuz ağırlıkları. `kova` -1 olan yerler dolgu ya da havuzdan çıkarılmış üründür."""

    def __init__(self, d: int):
        super().__init__()
        self.W = torch.nn.Linear(d, d, bias=False)
        self.q = torch.nn.Parameter(torch.empty(d).normal_(std=0.1))
        self.b = torch.nn.Parameter(torch.zeros(N_KOVA))

    def logit(self, V: torch.Tensor, kova: torch.Tensor) -> torch.Tensor:
        lo = torch.tanh(self.W(V)) @ self.q + self.b[kova.clamp(min=0)]
        return lo.masked_fill(kova < 0, MASKE)

    @staticmethod
    def normalize(lo: torch.Tensor) -> torch.Tensor:
        """Maskeli logit -> ağırlık; satır toplamı 1, havuzu boş satırda 0."""
        return torch.softmax(lo, dim=1) * (lo > MASKE / 2)

    def agirlik(self, V: torch.Tensor, kova: torch.Tensor) -> torch.Tensor:
        return self.normalize(self.logit(V, kova))

    def forward(self, V: torch.Tensor, kova: np.ndarray | torch.Tensor) -> torch.Tensor:
        """V (Q, L, d), kova (Q, L) -> havuz (Q, d)."""
        kova = torch.as_tensor(kova, device=V.device).long()
        return (self.agirlik(V, kova)[..., None] * V).sum(1)

    def n_parametre(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def ozet(self) -> str:
        """Log satırı: ağırlık sayısı ve yaş kovalarının öğrenilen göreli ağırlığı (ürün terimi hariç; toplam 1)."""
        w = torch.softmax(self.b.detach().float().cpu(), 0).tolist()
        return f"    readout: {self.n_parametre()} öğrenilen ağırlık | yaş (gün): " + "  ".join(
            f"{a}={x:.3f}" for a, x in zip(KOVA_AD, w))
