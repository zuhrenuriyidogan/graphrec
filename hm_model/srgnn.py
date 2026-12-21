"""SR-GNN (Bölüm 3, model 5) -- ortak şablonun ModelArayuzu'na uyar. PyTorch.

Oturum yoktur: "oturum grafı" = müşterinin son 20 olayından (gün sepetlerine göre sıralı, sepet içinde `ord_key`)
kurulan yönlü graf (Bölüm 3 notu). Ortak dizi kodu `hm_model/dizi.py`. Zaman: alışveriş sırası + öğrenilen
pooled readout (`readout.py`): temsil s + son 50 tekil ürünün ÖĞRENİLEN ağırlıklı gömme ortalaması (eğitimde önek havuzu,
sorgu anı sonraki sepetin günü; tahminde kesim). τ ve mevsim yok.
- Graf: düğümler dizideki tekil ürünler; ardışık olaylar arasında yönlü kenar (x_t -> x_{t+1}); giden ve gelen
  komşuluk derece ile normalize (SR-GNN). GGNN adımı: a = [Â_in·W_in·h ; Â_out·W_out·h], h <- GRU(a, h).
- Okuma: son olayın temsili s_l ve dikkatli toplam s_g = Σ α_t h_t, α_t = qᵀ σ(W1 s_l + W2 h_t); s = W3 [s_l ; s_g].
  Skor = <s, ürün gömmesi>.
- Eğitim örneği: her gün sonu pozisyonu (sonraki alışveriş günü olan); girdi o pozisyonda biten son 20 olay, hedef
  sonraki günün sepetinden rastgele ürün (her adımda yeniden), sampled softmax + logQ, 4096 negatif (K29); hedef
  sepetinin öbür ürünleri maskeli (K30). Her epoch örnekler karıştırılır (K20).
- Tahmin: müşterinin eğitimdeki son 20 olayı (date < cut). Cold ürün: S2 (K40, `cold_s2.py`): ürün gömmesi en yakın 20 sıcak ürünün
  gömmelerinden doldurulur (yalnızca puanlanan ürünlerde cold varsa; eğitimi etkilemez).
- K25 (Ekip kararları madde 12): ilk kayıp sıcak havuzun tamamında softmax, beklenen ln(sıcak ürün sayısı).
- Yavaş modeldir (K24 süre bütçesi). Karışık hassasiyet kullanılmaz: aynı seed birebir aynı sonucu versin
  (`torch.use_deterministic_algorithms(True, warn_only=True)`).

Baz (Bölüm 3; SR-GNN taban yapılandırması): d128, 1 GGNN adımı, son 20 olay, sampled softmax, Adam lr 1e-3, wd 1e-5,
batch 256, gradyan kırpma 5. Varyantlar: 2 adım; d64; lr 2e-3; son 50 olay.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from hm_model import cold_s2 as S2
from hm_model import dizi as D
from hm_model import readout as R

BAGIMLI = {"cold_s2.py": "2a303057110eb7b80956ef252b51842bdfb7b4269424cf2fd0e3c0c325359de0", "readout.py": "42bd683ffa3537c78027ecc9b1fb342907e98879734f3162ec5080185fc960ee", "dizi.py": "6b3ae2fa9da3463ce701c8f1d611e005a9f04f4abf38865d2756eae45a34fa5a"}
R.surum_kontrolu(BAGIMLI)

BAZ = {"d": 128, "adim": 1, "S": 20, "lr": 1e-3, "wd": 1e-5, "batch": 256, "kirpma": 5.0, "init_std": 0.02,
       "readout": "dikkat"}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "adim2": {"adim": 2}, "d64": {"d": 64}, "lr2e-3": {"lr": 2e-3},
              "son50": {"S": 50}}
# Optuna arama alanı (Ekip kararları madde 10): baz ve Bölüm 3'teki 4 varyant alanın içinde.
ARAMA_ALANI = {"adim": ("kat", [1, 2, 3]), "d": ("kat", [64, 128]), "lr": ("log", 5e-4, 5e-3), "S": ("kat", [20, 50])}


class _Ag(torch.nn.Module):
    def __init__(self, n_tok: int, d: int, adim: int, pad: int, std: float):
        super().__init__()
        self.emb = torch.nn.Embedding(n_tok, d, padding_idx=pad)
        torch.nn.init.normal_(self.emb.weight, std=std)
        with torch.no_grad():
            self.emb.weight[pad].zero_()
        self.adim = adim
        self.w_in = torch.nn.Linear(d, d)
        self.w_out = torch.nn.Linear(d, d)
        self.gru = torch.nn.GRUCell(2 * d, d)
        self.w1 = torch.nn.Linear(d, d)
        self.w2 = torch.nn.Linear(d, d, bias=False)
        self.q = torch.nn.Linear(d, 1, bias=False)
        self.w3 = torch.nn.Linear(2 * d, d)

    def forward(self, dugum, alias, A_in, A_out, ok, n):
        B, S = dugum.shape
        h = self.emb(dugum)
        for _ in range(self.adim):
            a = torch.cat([A_in @ self.w_in(h), A_out @ self.w_out(h)], dim=-1)
            h = self.gru(a.reshape(B * S, -1), h.reshape(B * S, -1)).reshape(B, S, -1)
        hs = torch.gather(h, 1, alias[..., None].expand(-1, -1, h.shape[-1]))      # dizi sırasına geri
        son = hs[torch.arange(B, device=h.device), n - 1]
        alfa = self.q(torch.sigmoid(self.w1(son)[:, None, :] + self.w2(hs))) * ok[..., None]
        sg = (alfa * hs).sum(1)
        return self.w3(torch.cat([son, sg], dim=-1))


class SRGNN:
    epoch_based = True
    loss_type = "softmax"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        if c["readout"] != "dikkat":
            raise ValueError("readout 'dikkat' olmalı")
        self.c = c
        self.device = torch.device(c.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.D = D.Diziler(veri)
        self.s2, self._s2 = S2.S2(veri.item_static, self.D.is_cold), S2.Onbellek()   # K40: eğitim sıcakları
        self.n_i, self.S = veri.n_items, c["S"]
        self.PAD = self.n_i
        self.ag = _Ag(self.n_i + 1, c["d"], c["adim"], self.PAD, c["init_std"])
        self.ag.dikkat = R.DikkatHavuz(c["d"])                                 # ağın parçası: optimizer ve kayıt içinde
        self.ag.to(self.device)
        self.dikkat = self.ag.dikkat
        self.opt = torch.optim.Adam(self.ag.parameters(), lr=c["lr"], weight_decay=c["wd"])
        ex = np.flatnonzero(self.D.hedefli)                                    # gün sonu olayları (K29)
        cust = np.searchsorted(self.D.cofs, ex, side="right") - 1
        self.oe = ex + 1
        self.ob = np.maximum(self.D.cofs[cust], self.oe - self.S)
        self.osepet = self.D.sonraki[self.D.bas[ex]]
        self.ocust = cust

    def _oturum(self, b: np.ndarray, e: np.ndarray):
        """[b, e) olaylarından oturum grafı: düğümler, alias (dizi -> düğüm), normalize giriş/çıkış komşulukları."""
        idx, ok = self.D.pencere(b, e, self.S)
        B, S = idx.shape
        x = np.where(ok, self.D.item[idx], self.PAD)
        si = np.argsort(x, axis=1, kind="stable")
        xs = np.take_along_axis(x, si, 1)
        ilk = (xs != self.PAD) & np.c_[np.ones(B, bool), xs[:, 1:] != xs[:, :-1]]
        rs = np.cumsum(ilk, 1) - 1
        alias = np.zeros((B, S), dtype=np.int64)
        np.put_along_axis(alias, si, np.maximum(rs, 0), 1)
        alias = np.where(ok, alias, 0)
        dugum = np.full((B, S), self.PAD, dtype=np.int64)
        rr, cc = np.nonzero(ilk)
        dugum[rr, rs[rr, cc]] = xs[rr, cc]
        kenar = ok[:, :-1] & ok[:, 1:]
        kb, kt = np.nonzero(kenar)
        A = torch.zeros((B, S, S), device=self.device)
        if kb.size:
            A[torch.as_tensor(kb, device=self.device), torch.as_tensor(alias[kb, kt], device=self.device),
              torch.as_tensor(alias[kb, kt + 1], device=self.device)] = 1.0
        A_out = A / A.sum(2, keepdim=True).clamp(min=1.0)
        At = A.transpose(1, 2)
        A_in = At / At.sum(2, keepdim=True).clamp(min=1.0)
        n = ok.sum(1)
        t = lambda a: torch.as_tensor(a, device=self.device)  # noqa: E731
        return t(dugum), t(alias), A_in, A_out, t(ok.astype(np.float32)), t(np.maximum(n, 1))

    def _temsil(self, b, e):
        return self.ag(*self._oturum(b, e))

    def _havuz(self, k):
        """Eğitim havuzu: gün sonu pozisyonuna kadarki önek, sorgu anı sonraki sepetin günü."""
        return (self.dikkat, *self.D.havuz(self.ocust[k], self.oe[k], self.D.gun[self.D.bofs[self.osepet[k]]]))

    # ---- ModelArayuzu ----
    def initial_loss(self) -> float:
        """K25 (madde 12): eğitimsiz model, sıcak havuzun tamamında softmax (≈ ln(sıcak ürün sayısı))."""
        self.ag.eval()
        with torch.no_grad():
            k = self.rng.choice(self.oe.size, min(self.c["batch"], self.oe.size), replace=False)
            sepet = self.osepet[k]
            loss = self.D.tam_kayip(self._temsil(self.ob[k], self.oe[k]), sepet, self.D.hedef_cek(self.rng, sepet),
                                    self.ag.emb.weight, self._havuz(k))
        return float(loss)

    def n_softmax_classes(self) -> int:
        return int(self.D.warm.size)

    def fit_epoch(self, epoch: int) -> float:
        self.ag.train()
        order = self.rng.permutation(self.oe.size)
        tot, nb = 0.0, 0
        for s in range(0, order.size, self.c["batch"]):
            k = order[s:s + self.c["batch"]]
            sepet = self.osepet[k]
            loss = self.D.kayip(self._temsil(self.ob[k], self.oe[k]), sepet, self.D.hedef_cek(self.rng, sepet),
                                self.ag.emb.weight, self.rng, self._havuz(k))
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.ag.parameters(), self.c["kirpma"])
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        self.ag.eval()
        print(self.dikkat.ozet(), flush=True)
        return tot / max(nb, 1)

    def score_batch(self, cust_idx, item_idx):
        cu = np.asarray(cust_idx, dtype=np.int64)
        self.ag.eval()
        with torch.no_grad():
            e = self.D.cofs[cu + 1]
            b = np.maximum(self.D.cofs[cu], e - self.S)
            h = self._temsil(b, e) * torch.as_tensor(e > b, dtype=torch.float32, device=self.device)[:, None]
            it = np.asarray(item_idx, dtype=np.int64)
            W = self.ag.emb.weight
            if self.D.is_cold[it].any():                                 # S2: cold satırlar doldurulmuş kopya
                W = self._s2.al((W,), lambda: self.s2.doldur(self.ag.emb.weight))
            s = self.D.havuz_logit(self.dikkat, h, *self.D.havuz_tahmin(cu), W,
                                   np.asarray(item_idx, dtype=np.int64))
            s = s.float().cpu().numpy()
        return s

    def get_state(self):
        return copy.deepcopy(self.ag.state_dict())   # gerçek kopya (K28)

    def set_state(self, state) -> None:
        self.ag.load_state_dict(state)


def model_kur(veri, config, seed):
    return SRGNN(veri, config, seed)
