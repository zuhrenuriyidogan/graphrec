"""S2 cold-start (K40): ID'ye bağlı modellerde eğitimde hiç satılmamış (cold) ürünün vektörü.

    cold ürün c için: N_k(c) = özellik uzayında c'ye en yakın k = 20 SICAK ürün
    w = softmax(sim(c, j) / 0,1), j ∈ N_k(c)          v_c = Σ_j w_j v_j
    ardından ‖v_c‖, komşuların ortalama normuna (1/k Σ_j ‖v_j‖) eşitlenir.

Komşu havuzu yalnızca modelin EĞİTİM dönemindeki sıcak ürünleridir (`is_cold` modelin kendi `veri.train`'inden; hedef
penceresinde satılmış ürün komşu olamaz, K40). Özellikler yalnızca `item_static`'ten (K12): ürünün davranışsal hiçbir
istatistiği kullanılmaz (K14). Bu yüzden S2 vektörü hedef penceresinin hiçbir bilgisine bakmaz (K27 testinde değişmez).

Kural belgesinin açık bıraktığı ve burada sabitlenen seçimler (DEGISIKLIKLER_v1.8 eki "S2 ve T2"; ekip onayına açık):
- Özellik uzayı: `item_static`'in 11 kategorik `*_idx` sütununun (K12) one-hot vektörü; benzerlik kosinüs. 0
  ("bilinmiyor") eşleşme sayılmaz ve vektöre girmez: sim = ortak bilinen değer sayısı / sqrt(n_bilinen_c · n_bilinen_j).
  Bilinen özelliği olmayan üründe sim = 0 (komşular yalnızca eşitlik anahtarıyla seçilir, ağırlıklar eşit olur).
- Eşit benzerlikte K17'nin anahtarı: tie_key(item_idx) = (item_idx × 2654435761) mod 2³², küçük olan önce. Seçim
  tamamen tam sayı işlemleriyle yapılır: aynı girdi her makinede aynı komşuları verir.
- Puanı yalnızca bir vektör çarpımı olmayan modellerde "ürün vektörü" skora doğrusal giren ürün tarafının tamamıdır:
  ürün sapması olan modelde [v_i ; b_i] (FunkSVD, LightFM id), ItemKNN'de benzerlik matrisinin i sütunu. Model
  dosyaları bunu kendi `score_batch`'inde kurar; bu dosya yalnızca komşuları ve doldurmayı verir.

Maliyet: komşular pencere ve sıcak kümesi başına bir kez hesaplanır ve süreç içinde önbellekte tutulur (aynı oturumdaki
Optuna denemeleri yeniden hesaplamaz). Ölçüm (gerçek boyutlu sentetik özellikler, Mac CPU): hm-v1 boyutunda (≈ 13 bin cold
× 92 bin sıcak) ≈ 23 sn, smoke boyutunda (≈ 60 bin cold) ≈ 57 sn; doldurma d = 128'de 1 sn'nin altında. Kaggle CPU'sunda
daha yavaş olabilir. Eğitime etkisi yoktur: yalnızca puanlanan ürünlerde cold varken (tam havuz T3, K27 testi) çalışır;
erken durdurma örneği sıcak havuzdadır. Sıcak havuzda (T1) cold ürün olmadığı için ana tablonun hiçbir sayısı değişmez.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

K_KOMSU = 20                     # K40
SICAKLIK = 0.1                   # K40
# K12'nin kategorik sütunları (hm_pipeline/config.py ITEM_CATEGORICAL_COLUMNS ile aynı sıra; Kaggle'da hm_pipeline yok)
OZELLIKLER = ["product_type_idx", "product_group_idx", "graphical_appearance_idx", "colour_group_idx",
              "perceived_colour_value_idx", "perceived_colour_master_idx", "department_idx", "index_idx",
              "index_group_idx", "section_idx", "garment_group_idx"]
PARCA = 128                      # komşu aramasında bir seferde işlenen cold ürün (bellek: PARCA × sıcak × 8 bayt)
_KESIR = 1 << 20                 # benzerliğin tam sayı anahtarı (sim değerleri arasındaki en küçük fark ≫ 2⁻²⁰)
_ONBELLEK: OrderedDict = OrderedDict()   # aynı süreçteki koşular (Optuna denemeleri) komşuları yeniden hesaplamasın
_ONBELLEK_BOY = 4


def surum_kontrolu(bagimli: dict) -> None:
    """`readout.surum_kontrolu`'nun torch'suz eşi (ALS, FunkSVD, ItemKNN readout kullanmaz)."""
    for ad, beklenen in bagimli.items():
        if hashlib.sha256((Path(__file__).parent / ad).read_bytes()).hexdigest() != beklenen:
            raise SystemExit(f"DUR: hm_model/{ad} değişmiş; python kaggle_pasteable/uret_model_defterleri.py . ile güncelleyin")


def tie_key(item_idx: np.ndarray) -> np.ndarray:
    """K17: (item_idx × 2654435761) mod 2³² (tek sayı çarpanı: 2³² altında birebir)."""
    return (np.asarray(item_idx, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(1 << 32)


def ozellik_matrisi(item_static, n_items: int) -> np.ndarray:
    """(n_items, 11) int64, satır = item_idx; eksik sütun DUR (sessizce daha az özellikle çalışılmaz)."""
    eksik = [f for f in OZELLIKLER if f not in item_static.columns]
    if eksik:
        raise AssertionError(f"DUR (K40): item_static'te S2 özellikleri yok: {eksik}")
    st = item_static.sort("item_idx")
    if st.height != n_items or not np.array_equal(st["item_idx"].to_numpy(), np.arange(n_items)):
        raise AssertionError("DUR (K40): item_static item_idx 0..n-1 değil")
    return np.stack([st[f].to_numpy().astype(np.int64) for f in OZELLIKLER], axis=1)


def komsular(F: np.ndarray, is_cold: np.ndarray, k: int = K_KOMSU, sicaklik: float = SICAKLIK):
    """F (n_items, n_f) özellik kodları (0 = bilinmiyor), is_cold (n_items,). Dönüş: cold (n_c,) item_idx,
    komsu (n_c, k) sıcak item_idx (benzerlik azalan, eşitlikte tie_key artan), agirlik (n_c, k) float64 (satır
    toplamı 1)."""
    is_cold = np.asarray(is_cold, dtype=bool)
    cold, warm = np.flatnonzero(is_cold), np.flatnonzero(~is_cold)
    if warm.size == 0:
        raise AssertionError("DUR (K40): sıcak ürün yok, S2 komşusu seçilemez")
    k = min(k, warm.size)
    if cold.size == 0:
        return cold, np.zeros((0, k), dtype=np.int64), np.zeros((0, k))
    n_bil = (F > 0).sum(1).astype(np.float64)
    nw = n_bil[warm]
    ters_tk = (np.uint64((1 << 32) - 1) - tie_key(warm)).astype(np.int64)    # büyük = önce (küçük tie_key)
    # özellik başına one-hot (değer, sıcak ürün) tablosu; satır 0 (bilinmiyor) sıfır: eşleşme sayılmaz
    oh = []
    for f in range(F.shape[1]):
        o = np.zeros((int(F[:, f].max()) + 1, warm.size), dtype=np.uint8)
        o[F[warm, f], np.arange(warm.size)] = 1
        o[0] = 0
        oh.append(o)
    komsu = np.empty((cold.size, k), dtype=np.int64)
    sim_k = np.empty((cold.size, k))
    for a in range(0, cold.size, PARCA):
        c = cold[a:a + PARCA]
        es = np.zeros((c.size, warm.size), dtype=np.uint8)                   # ortak bilinen değer sayısı
        for f in range(F.shape[1]):
            es += oh[f][F[c, f]]
        payda = np.sqrt(n_bil[c][:, None] * nw[None, :])
        sim = np.divide(es, payda, out=np.zeros(es.shape), where=payda > 0)
        anahtar = (np.rint(sim * _KESIR).astype(np.int64) << 32) | ters_tk[None, :]     # tekil: tie_key birebir
        sec = np.argpartition(-anahtar, k - 1, axis=1)[:, :k]
        sira = np.argsort(-np.take_along_axis(anahtar, sec, 1), axis=1)
        sec = np.take_along_axis(sec, sira, 1)
        komsu[a:a + c.size] = warm[sec]
        sim_k[a:a + c.size] = np.take_along_axis(sim, sec, 1)
    z = sim_k / sicaklik
    w = np.exp(z - z.max(1, keepdims=True))
    return cold, komsu, w / w.sum(1, keepdims=True)


class S2:
    """Bir modelin (pencere, sıcak kümesi) S2 komşuları; `doldur` ürün vektör tablosunun cold satırlarını yazar.
    Komşular ilk gerektiğinde (tam havuz puanlaması) hesaplanır; eğitim süresine eklenmez."""

    def __init__(self, item_static, is_cold: np.ndarray, k: int = K_KOMSU, sicaklik: float = SICAKLIK):
        self.is_cold = np.asarray(is_cold, dtype=bool).copy()
        self.n_items = self.is_cold.size
        self._st = item_static.select([c for c in ["item_idx", *OZELLIKLER] if c in item_static.columns])
        self.F = None                                  # ilk cold puanlamasında (eksik sütun orada DUR)
        self.k, self.sicaklik = k, sicaklik
        self._komsu = None

    def _hazirla(self):
        if self._komsu is None:
            self.F = ozellik_matrisi(self._st, self.n_items)
            h = hashlib.sha256()
            for x in (self.F, self.is_cold, np.array([self.k], dtype=np.int64), np.array([self.sicaklik])):
                h.update(np.ascontiguousarray(x).tobytes())
            anahtar = h.hexdigest()
            if anahtar not in _ONBELLEK:
                _ONBELLEK[anahtar] = komsular(self.F, self.is_cold, self.k, self.sicaklik)
                while len(_ONBELLEK) > _ONBELLEK_BOY:
                    _ONBELLEK.popitem(last=False)
            _ONBELLEK.move_to_end(anahtar)
            self._komsu = _ONBELLEK[anahtar]
        return self._komsu

    @property
    def cold(self) -> np.ndarray:
        return self._hazirla()[0]

    def komsu_agirlik(self):
        """(cold, komsu, agirlik): denetim ve testler için."""
        return self._hazirla()

    def doldur(self, X):
        """X: (n, d) ürün vektör tablosu, n ≥ n_items (fazla satırlar, ör. PAD/MASK jetonu, dokunulmadan kalır);
        numpy dizisi ya da torch tensörü. Dönüş aynı türde KOPYA: cold satırlar S2 vektörü, öbür satırlar aynen."""
        cold, komsu, agirlik = self._hazirla()
        if X.shape[0] < self.n_items:
            raise ValueError(f"S2: tablo {X.shape[0]} satır, en az {self.n_items} olmalı")
        if cold.size == 0:
            return X.clone() if hasattr(X, "clone") else X.copy()
        if hasattr(X, "clone"):                                                # torch
            import torch
            Y = X.detach().clone()
            V = Y[torch.as_tensor(komsu, device=Y.device)]                     # (n_c, k, d)
            w = torch.as_tensor(agirlik, dtype=Y.dtype, device=Y.device)
            v = (w[..., None] * V).sum(1)
            hedef = V.norm(dim=-1).mean(1)
            simdi = v.norm(dim=-1)
            olcek = torch.where(simdi > 0, hedef / simdi.clamp(min=torch.finfo(Y.dtype).tiny), torch.zeros_like(simdi))
            Y[torch.as_tensor(cold, device=Y.device)] = v * olcek[:, None]
            return Y
        Y = np.array(X, copy=True)
        V = Y[komsu].astype(np.float64)
        v = (agirlik[..., None] * V).sum(1)
        hedef = np.linalg.norm(V, axis=-1).mean(1)
        simdi = np.linalg.norm(v, axis=-1)
        olcek = np.divide(hedef, simdi, out=np.zeros_like(simdi), where=simdi > 0)
        Y[cold] = (v * olcek[:, None]).astype(Y.dtype)
        return Y

    def doldur_sapmali(self, V, b):
        """Ürün tarafı [v_i ; b_i] olan modeller (skor = <x_u, v_i> + b_i): ikisi tek vektör olarak doldurulur (norm
        eşitlemesi birleşik vektörde). V (n, d), b (n,) -> (V', b')."""
        if hasattr(V, "clone"):
            import torch
            Z = self.doldur(torch.cat([V, b.reshape(-1, 1).to(V.dtype)], 1))
        else:
            Z = self.doldur(np.concatenate([V, np.asarray(b).reshape(-1, 1).astype(V.dtype)], 1))
        return Z[:, :-1], Z[:, -1]


class Onbellek:
    """Doldurulmuş tablonun önbelleği: kaynak tablolar aynı (aynı nesne, torch'ta aynı `_version`) kaldıkça yeniden
    hesaplanmaz. Optimizer adımı ve load_state_dict torch parametresinin `_version`'ını artırır; numpy tablosu
    değişince modeller yeni nesne atar (ALS, ItemKNN)."""

    def __init__(self):
        self._kaynak, self._imza, self._deger = None, None, None

    @staticmethod
    def _imza_al(x):
        return (id(x), getattr(x, "_version", None), tuple(x.shape))

    def al(self, kaynaklar: tuple, hesapla):
        imza = tuple(self._imza_al(x) for x in kaynaklar)
        if self._imza != imza:
            self._kaynak, self._imza, self._deger = kaynaklar, imza, hesapla()   # kaynaklar tutulur: id tekil kalır
        return self._deger
