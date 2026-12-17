"""Dizi modellerinin ortak kodu (SASRec, BERT4Rec, SR-GNN; kural belgesi K29, K30, K55, K56 c, f, g).

Dizi modelleri zamanı alışveriş sırasıyla ve öğrenilen pooled readout ile kullanır (`hm_model/readout.py`, madde 14):
girdi müşterinin eğitimdeki (date < cut) olayları, gün sepetlerine göre sıralı (`date`, sepet içinde `ord_key`; K4).
Mevsim ve τ yoktur.
- Pooled readout (`havuz`, `havuz_logit`): müşteri temsili = kodlayıcı çıktısı + son 50 tekil ürünün ürün gömmelerinin
  ÖĞRENİLEN ağırlıklı ortalaması. Sorgu anı T: tahminde kesim; eğitimde tahmin edilen sepetin günü (SASRec ve SR-GNN'de
  sonraki sepet, BERT4Rec'te maskelenen sepet) ve havuz yalnızca o sepetten ÖNCEKİ olaylardan (önek; sonraki olaylar
  sızmaz). yaş = T - ürünün o önekteki son alışveriş günü. Puanlanan her aday havuzdan çıkarılır (eğitimde bütün aday
  sütunları, tahminde her aday), ağırlıklar o ürün çıkarılarak yeniden normalize edilir. Çift tabanlı modellerin
  havuzu da (`zaman.Gecmis`) buradaki `havuz` ile kurulur.

- Dizi: `veri.train` açıkça (cust_idx, date, ord_key, item_idx) sırasıyla dizilir (polars `unique()` sıra korumaz;
  K27 belirlenimci olsun). Gün sepeti = aynı müşterinin aynı günkü olayları (K3 birleştirmesinden sonra tekil ürün).
- Hedef (K29): bir gün sepetinin SON pozisyonunda (gün sonu), müşterinin SONRAKİ alışveriş gününün sepetinden rastgele
  bir ürün; her adımda yeniden çekilir. Kayıp yalnızca gün sonu pozisyonlarında: sepet içindeki ürünler birbirini
  hedef olarak görmez (K30).
- Kayıp (K29): popülerlik ağırlıklı sampled softmax. Aday sınıflar = batch'teki tekil hedefler + eğitim sayısının
  0,75 kuvvetiyle orantılı (iadeli) örneklenmiş 4096 negatif; her logit'ten log(q_j · 4096) çıkarılır (logQ;
  batch hedeflerine de). Hedef sepetindeki öbür ürünler (ve hedefin negatiflerdeki kopyaları) o satırda maskelenir:
  aynı sepetin ürünü yanlış negatif olmaz (K30). `tam=True`: bütün sıcak ürünler üzerinde tam softmax (logQ yok).
- K25 (Ekip kararları madde 12): `ilk_kayip` eğitimsiz modelin sıcak havuzun tamamı üzerindeki tam softmax kaybıdır,
  beklenen ln(sıcak ürün sayısı). Sampled softmax + logQ'nun sıfır skordaki değeri pakete göre değişir (smoke ≈ 9,0,
  hm-v1 ≈ 9,4; ne ln(4096 + B) ne ln(havuz) ±%10 içinde); K25'in metni "softmax için ln(havuz)" der.
- Cold ürün (eğitimde hiç satılmamış) puanlanamaz: COLD_SKOR (S2 Aşama 10'da, K40); cold_support = "none".
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministik cuBLAS (CUDA başlamadan önce)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from hm_model import readout as R  # noqa: E402

N_NEG = 4096          # K29
POP_US = 0.75         # K29
COLD_SKOR = -1e9      # eğitimde satılmamış ürün: ID'ye bağlı model puanlayamaz (K42); S2 gelince kaldırılır


class Diziler:
    """Eğitim olaylarının dizi düzeni, hedef çekimi ve K29 kaybı."""

    def __init__(self, veri):
        if (veri.train["date"] >= veri.cut).any():
            raise AssertionError("DUR (K26): kesimden sonra tarihli eğitim olayı")
        ev = (veri.train.select(pl.col("cust_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64),
                                pl.col("date").cast(pl.Int32).alias("gun"), "ord_key")
              .sort("cust_idx", "gun", "ord_key", "item_idx"))
        self.n_u, self.n_i = veri.n_customers, veri.n_items
        cust = ev["cust_idx"].to_numpy()
        gun = ev["gun"].to_numpy()
        self.item = ev["item_idx"].to_numpy()
        self.gun = gun.astype(np.int64)                                       # olayın günü (1970'ten gün)
        self.cust = cust                                                       # olayın müşterisi
        self.cut_gun = int(pl.Series([veri.cut]).cast(pl.Date).cast(pl.Int32)[0])   # tahminde sorgu anı (K55)
        E = self.item.size
        self.cofs = np.searchsorted(cust, np.arange(self.n_u + 1))          # müşteri c: olaylar [cofs[c], cofs[c+1])
        yeni = np.r_[True, (cust[1:] != cust[:-1]) | (gun[1:] != gun[:-1])]
        self.bas = np.cumsum(yeni) - 1                                         # olayın sepeti
        self.bofs = np.r_[np.flatnonzero(yeni), E]                             # sepet b: olaylar [bofs[b], bofs[b+1])
        nb = self.bofs.size - 1
        bcust = cust[self.bofs[:-1]]
        ayni = np.r_[bcust[1:] == bcust[:-1], False]
        self.sonraki = np.where(ayni, np.arange(nb) + 1, -1)                  # müşterinin sonraki alışveriş günü
        self.gun_sonu = np.r_[yeni[1:], True]                                  # sepetin son olayı
        self.hedefli = self.gun_sonu & (self.sonraki[self.bas] >= 0)           # K29: kayıp pozisyonu
        self.hedefli_cum = np.r_[0, np.cumsum(self.hedefli)]
        n = np.bincount(self.item, minlength=self.n_i).astype(np.float64)     # eğitim sayısı (n_train)
        self.warm = np.flatnonzero(n > 0)
        self.is_cold = n == 0
        q = n[self.warm] ** POP_US
        q /= q.sum()
        self.q_cdf = np.cumsum(q)
        self.logq = np.zeros(self.n_i)
        self.logq[self.warm] = np.log(q * N_NEG)
        self.warm_pos = np.full(self.n_i, -1, dtype=np.int64)
        self.warm_pos[self.warm] = np.arange(self.warm.size)

    # ---- dizi parçaları ----
    def parcalar(self, L: int, yalniz_hedefli: bool = True):
        """Her müşterinin olayları sondan L'lik parçalara bölünür (en yeni parça = müşterinin son L olayı, tahmindeki
        girdiyle aynı biçim). Dönüş: başlangıç, bitiş (olay indisi, [b, e)). yalniz_hedefli: kayıp pozisyonu olmayan
        parçalar atılır."""
        n_c = np.diff(self.cofs)
        k = -(-n_c // L)
        c = np.repeat(np.arange(self.n_u), k)
        j = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
        e = self.cofs[c + 1] - j * L
        b = np.maximum(self.cofs[c], e - L)
        if yalniz_hedefli:
            ok = self.hedefli_cum[e] - self.hedefli_cum[b] > 0
            b, e = b[ok], e[ok]
        return b, e

    def pencere(self, b: np.ndarray, e: np.ndarray, L: int):
        """[b, e) olayları sağdan dolgulu (B, L) indis matrisi ve geçerlilik maskesi."""
        idx = b[:, None] + np.arange(L)[None, :]
        ok = idx < e[:, None]
        return np.where(ok, idx, 0), ok

    def son_olaylar(self, cust: np.ndarray, L: int):
        """Tahmin girdisi: müşterinin eğitimdeki son L olayı (date < cut; K55). Dönüş: indis (B, L), maske, uzunluk."""
        e = self.cofs[cust + 1]
        b = np.maximum(self.cofs[cust], e - L)
        idx, ok = self.pencere(b, e, L)
        return idx, ok, e - b

    # ---- pooled readout: havuzun içeriği ----
    def _havuz_pencere(self, b, e, T, L):
        """[b, e) olaylarından son L tekil ürün (en yeni önce; eşitlikte item_idx) ve yaş T - gün
        (dolgu -1)."""
        Q = b.size
        n = e - b
        satir = np.repeat(np.arange(Q), n)
        pos = np.repeat(b, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
        it, gn = self.item[pos], self.gun[pos]
        o = np.lexsort((-pos, it, satir))                                     # her (satır, ürün) için en yeni olay
        ilk = np.ones(o.size, dtype=bool)                                     # boş önek: o boş, ilk de boş
        ilk[1:] = (satir[o][1:] != satir[o][:-1]) | (it[o][1:] != it[o][:-1])
        o = o[ilk]
        satir, it, gn = satir[o], it[o], gn[o]
        o = np.lexsort((it, -gn, satir))                                      # sıra: (yaş, item_idx)
        satir, it, gn = satir[o], it[o], gn[o]
        say = np.bincount(satir, minlength=Q)
        r = np.arange(satir.size) - np.repeat(np.cumsum(say) - say, say)
        tut = r < L
        H = np.zeros((Q, L), dtype=np.int64)
        Y = np.full((Q, L), -1, dtype=np.int64)
        H[satir[tut], r[tut]] = it[tut]
        Y[satir[tut], r[tut]] = T[satir[tut]] - gn[tut]
        return H, Y, say

    def havuz_yas(self, cust: np.ndarray, e: np.ndarray, T: np.ndarray, L: int = R.HAVUZ_L):
        """Sorgu q: müşteri cust[q]'nun [cofs, e_q) olayları (önek), sorgu günü T_q. Dönüş: H (Q, L) ürün, Y (Q, L)
        yaş_gün (dolgu -1). Önce son 4L olaya bakılır; L tekil ürün çıkmayan ve öneki daha uzun satırlar bütün önekle
        yeniden hesaplanır (tam sonuç)."""
        cust, e, T = (np.asarray(x, dtype=np.int64) for x in (cust, e, T))
        b0 = self.cofs[cust]
        b = np.maximum(b0, e - 4 * L)
        H, Y, say = self._havuz_pencere(b, e, T, L)
        eksik = np.flatnonzero((say < L) & (b > b0))
        if eksik.size:
            H[eksik], Y[eksik], _ = self._havuz_pencere(b0[eksik], e[eksik], T[eksik], L)
        return H, Y

    def havuz(self, cust: np.ndarray, e: np.ndarray, T: np.ndarray):
        """`havuz_yas`, yaş yerine yaş kovasıyla (dolgu -1): readout'un girdisi."""
        H, Y = self.havuz_yas(cust, e, T)
        return H, R.yas_kovasi(Y)

    def havuz_tahmin(self, cust: np.ndarray):
        """Tahmin havuzu: sorgu anı kesim, bütün eğitim geçmişi (K55)."""
        cust = np.asarray(cust, dtype=np.int64)
        return self.havuz(cust, self.cofs[cust + 1], np.full(cust.size, self.cut_gun))

    def havuz_logit(self, dikkat: R.DikkatHavuz, h: torch.Tensor, H: np.ndarray, K: np.ndarray, W: torch.Tensor,
                    aday: np.ndarray) -> torch.Tensor:
        """(h + havuz) · W[aday]; müşterinin havuzundaki aday sütunlarında havuz o ürün çıkarılarak yeniden hesaplanır
        (aynı ürün birden çok sütunda olabilir: hepsi düzeltilir)."""
        dev = h.device
        tH = torch.as_tensor(H, device=dev)
        V = W[tH]                                                             # (Q, L, d)
        lo = dikkat.logit(V, torch.as_tensor(K, device=dev).long())           # (Q, L)
        logit = (h + (dikkat.normalize(lo)[..., None] * V).sum(1)) @ W[torch.as_tensor(aday, device=dev)].T
        sira = np.argsort(aday, kind="stable")
        sa = aday[sira]
        hq, hj = np.nonzero(K >= 0)
        hu = H[hq, hj]
        lo_s, hi_s = np.searchsorted(sa, hu, "left"), np.searchsorted(sa, hu, "right")
        k = hi_s - lo_s
        if k.sum() == 0:
            return logit
        bul = k > 0
        hq, hj, hu, lo_s, k = hq[bul], hj[bul], hu[bul], lo_s[bul], k[bul]
        tq = torch.as_tensor(hq, device=dev)
        cikar = torch.arange(H.shape[1], device=dev)[None, :] == torch.as_tensor(hj, device=dev)[:, None]
        a = dikkat.normalize(lo[tq].masked_fill(cikar, R.MASKE))              # o ürün çıkarılmış ağırlıklar (P, L)
        u = h[tq] + (a[..., None] * V[tq]).sum(1)                             # (P, d)
        deger = (u * W[torch.as_tensor(hu, device=dev)]).sum(1)
        r = np.repeat(np.arange(hq.size), k)
        col = sira[np.repeat(lo_s, k) + (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k))]
        tr = torch.as_tensor(r, device=dev)
        return logit.index_put((tq[tr], torch.as_tensor(col, device=dev)), deger[tr])

    # ---- hedef ve negatifler (K29) ----
    def hedef_cek(self, rng, sepet: np.ndarray) -> np.ndarray:
        """Her sepetten rastgele bir ürün (her adımda yeniden)."""
        bas, son = self.bofs[sepet], self.bofs[sepet + 1]
        return self.item[bas + np.minimum((rng.random(sepet.size) * (son - bas)).astype(np.int64), son - bas - 1)]

    def negatifler(self, rng, k: int = N_NEG) -> np.ndarray:
        j = np.searchsorted(self.q_cdf, rng.random(k) * self.q_cdf[-1], side="right")
        return self.warm[np.minimum(j, self.warm.size - 1)]

    def _sepet_maskesi(self, sepet: np.ndarray, aday: np.ndarray, etiket: np.ndarray):
        """(satır, sütun): satırın hedef sepetinde olan ama etiket sütunu olmayan adaylar (K30, yanlış negatif)."""
        boy = self.bofs[sepet + 1] - self.bofs[sepet]
        satir = np.repeat(np.arange(sepet.size), boy)
        ofs = np.arange(boy.sum()) - np.repeat(np.cumsum(boy) - boy, boy)
        urun = self.item[np.repeat(self.bofs[sepet], boy) + ofs]
        sira = np.argsort(aday, kind="stable")
        sa = aday[sira]
        lo, hi = np.searchsorted(sa, urun, "left"), np.searchsorted(sa, urun, "right")
        say = hi - lo
        r = np.repeat(satir, say)
        k = np.repeat(lo, say) + (np.arange(say.sum()) - np.repeat(np.cumsum(say) - say, say))
        col = sira[k]
        tut = col != etiket[r]
        return r[tut], col[tut]

    def kayip(self, h: torch.Tensor, sepet: np.ndarray, hedef: np.ndarray, W: torch.Tensor, rng,
              havuz, tam: bool = False) -> torch.Tensor:
        """h (P, d) gün sonu temsilleri, sepet (P,) hedef sepeti, hedef (P,) çekilmiş hedef ürün, W ürün gömme tablosu
        (satır = item_idx). K29 sampled softmax + logQ ya da tam softmax; hedef sepetinin öbür ürünleri maskeli.
        havuz = (dikkat modülü, H, kova): pooled readout (`havuz_logit`)."""
        dev = h.device

        def skor(aday):
            return self.havuz_logit(havuz[0], h, havuz[1], havuz[2], W, aday)
        if tam:
            aday, etiket = self.warm, self.warm_pos[hedef]
            logit = skor(aday)
        else:
            ut, etiket = np.unique(hedef, return_inverse=True)
            aday = np.concatenate([ut, self.negatifler(rng)])
            logit = skor(aday) - torch.as_tensor(self.logq[aday], dtype=h.dtype, device=dev)[None, :]
        r, col = self._sepet_maskesi(sepet, aday, etiket)
        if r.size:
            m = torch.zeros(logit.shape, dtype=torch.bool, device=dev)
            m[torch.as_tensor(r, device=dev), torch.as_tensor(col, device=dev)] = True
            logit = logit.masked_fill(m, float("-inf"))
        return torch.nn.functional.cross_entropy(logit, torch.as_tensor(etiket, device=dev))

    def tam_kayip(self, h: torch.Tensor, sepet: np.ndarray, hedef: np.ndarray, W: torch.Tensor,
                  havuz) -> torch.Tensor:
        """K25 (madde 12): sıcak havuzun tamamında softmax kaybı (eğitimsiz modelde ≈ ln(sıcak ürün sayısı))."""
        return self.kayip(h, sepet, hedef, W, None, havuz, tam=True)

    def cold_maskele(self, s: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        cold = self.is_cold[np.asarray(item_idx, dtype=np.int64)]
        if cold.any():
            s[:, cold] = COLD_SKOR
        return s


def nedensel_maske(L: int, device) -> torch.Tensor:
    """Üst üçgen -inf (pozisyon yalnızca kendisine ve öncesine bakar)."""
    return torch.triu(torch.full((L, L), float("-inf"), device=device), diagonal=1)


def kodlayici(d: int, kafa: int, katman: int, dropout: float) -> torch.nn.TransformerEncoder:
    """SASRec / BERT4Rec ortak Transformer kodlayıcısı (ön-normalizasyon, GELU, ileri besleme 4d)."""
    k = torch.nn.TransformerEncoderLayer(d, kafa, dim_feedforward=4 * d, dropout=dropout, activation="gelu",
                                         batch_first=True, norm_first=True)
    return torch.nn.TransformerEncoder(k, katman, enable_nested_tensor=False)
