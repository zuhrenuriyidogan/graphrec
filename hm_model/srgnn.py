"""SR-GNN (Bölüm 3, model 5) -- ortak şablonun ModelArayuzu'na uyar. PyTorch.

Oturum yoktur: "oturum grafı" = müşterinin son 20 olayından (gün sepetlerine göre sıralı, sepet içinde `ord_key`)
kurulan yönlü graf (Bölüm 3 notu). Ortak dizi kodu `hm_model/dizi.py`. Zaman: alışveriş sırası + pooled readout
(K56 c, f, v1.6): temsil s + son 50 tekil ürünün exp(-yaş/τ) ağırlıklı gömme ortalaması (eğitimde önek havuzu, sorgu
anı sonraki sepetin günü; tahminde kesim). Baz τ 14, ayarda yalnızca τ; mevsim yok.
- Graf: düğümler dizideki tekil ürünler; ardışık olaylar arasında yönlü kenar (x_t -> x_{t+1}); giden ve gelen
  komşuluk derece ile normalize (SR-GNN). GGNN adımı: a = [Â_in·W_in·h ; Â_out·W_out·h], h <- GRU(a, h).
- Okuma: son olayın temsili s_l ve dikkatli toplam s_g = Σ α_t h_t, α_t = qᵀ σ(W1 s_l + W2 h_t); s = W3 [s_l ; s_g].
  Skor = <s, ürün gömmesi>.
- Eğitim örneği: her gün sonu pozisyonu (sonraki alışveriş günü olan); girdi o pozisyonda biten son 20 olay, hedef
  sonraki günün sepetinden rastgele ürün (her adımda yeniden), sampled softmax + logQ, 4096 negatif (K29); hedef
  sepetinin öbür ürünleri maskeli (K30). Her epoch örnekler karıştırılır (K20).
- Tahmin: müşterinin eğitimdeki son 20 olayı (date < cut). Cold ürün COLD_SKOR (S2 Aşama 10'da; cold_support = "none").
- K25 (Ekip kararları madde 12): ilk kayıp sıcak havuzun tamamında softmax, beklenen ln(sıcak ürün sayısı).
- Yavaş modeldir (K24 süre bütçesi). Karışık hassasiyet kullanılmaz: aynı seed birebir aynı sonucu versin
  (`torch.use_deterministic_algorithms(True)`).

Baz (Bölüm 3; SR-GNN taban yapılandırması): d128, 1 GGNN adımı, son 20 olay, sampled softmax, Adam lr 1e-3, wd 1e-5,
batch 256, gradyan kırpma 5. Varyantlar: 2 adım; d64; lr 2e-3; son 50 olay.
"""

from __future__ import annotations

import copy

import hashlib
from pathlib import Path

import numpy as np
import torch

from hm_model import dizi as D
from hm_model import zaman as Z

ZAMAN_DOSYA_SHA256 = "a8b518a6926b60710e37d6802c2a47f229ab51dd3e98ae172408c563ec1fed48"
if hashlib.sha256(Path(Z.__file__).read_bytes()).hexdigest() != ZAMAN_DOSYA_SHA256:
    raise SystemExit("DUR: hm_model/zaman.py değişmiş; ZAMAN_DOSYA_SHA256'yı güncelleyin (K56 g)")
# K56 c-d-f (v1.6): pooled readout her zaman açık, baz τ 14; ayarda yalnızca τ {7, 14, 28, 56}. Mevsim yok.
ZAMAN_BAZ = {"tau": Z.BAZ_ZAMAN["tau"], "readout": Z.BAZ_ZAMAN["readout"]}

BAZ = {"d": 128, "adim": 1, "S": 20, "lr": 1e-3, "wd": 1e-5, "batch": 256, "kirpma": 5.0, "init_std": 0.02,
       **ZAMAN_BAZ}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "adim2": {"adim": 2}, "d64": {"d": 64}, "lr2e-3": {"lr": 2e-3},
              "son50": {"S": 50}}
# Optuna arama alanı (Ekip kararları madde 10): baz ve Bölüm 3'teki 4 varyant alanın içinde; zaman yalnızca τ (v1.6).
ARAMA_ALANI = {"adim": ("kat", [1, 2, 3]), "d": ("kat", [64, 128]), "lr": ("log", 5e-4, 5e-3), "S": ("kat", [20, 50]),
               "tau": ("kat", Z.TAU_ALANI)}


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
        Z.secenek_kontrolu(c, mevsim=False)
        self.tau, self.readout = c["tau"], c["readout"] == "havuz"
        self.c = c
        self.device = torch.device(c.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.D = D.Diziler(veri)
        self.n_i, self.S = veri.n_items, c["S"]
        self.PAD = self.n_i
        self.ag = _Ag(self.n_i + 1, c["d"], c["adim"], self.PAD, c["init_std"]).to(self.device)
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
        """Eğitim havuzu: gün sonu pozisyonuna kadarki önek, sorgu anı sonraki sepetin günü (K56 c, v1.6)."""
        if not self.readout:
            return None
        return self.D.havuz(self.ocust[k], self.oe[k], self.D.gun[self.D.bofs[self.osepet[k]]], self.tau)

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
                                self.ag.emb.weight, self.rng, havuz=self._havuz(k))
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.ag.parameters(), self.c["kirpma"])
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        self.ag.eval()
        return tot / max(nb, 1)

    def score_batch(self, cust_idx, item_idx):
        cu = np.asarray(cust_idx, dtype=np.int64)
        it = torch.as_tensor(np.asarray(item_idx, dtype=np.int64), device=self.device)
        self.ag.eval()
        with torch.no_grad():
            e = self.D.cofs[cu + 1]
            b = np.maximum(self.D.cofs[cu], e - self.S)
            h = self._temsil(b, e) * torch.as_tensor(e > b, dtype=torch.float32, device=self.device)[:, None]
            if self.readout:
                H_, LW = self.D.havuz_tahmin(cu, self.tau)
                s = self.D.havuz_logit(h, H_, LW, self.ag.emb.weight, np.asarray(item_idx, dtype=np.int64))
            else:
                s = h @ self.ag.emb.weight[it].T
            s = s.float().cpu().numpy()
        return self.D.cold_maskele(s, item_idx)

    def get_state(self):
        return copy.deepcopy(self.ag.state_dict())   # gerçek kopya (K28)

    def set_state(self, state) -> None:
        self.ag.load_state_dict(state)


def model_kur(veri, config, seed):
    return SRGNN(veri, config, seed)
