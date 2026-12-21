"""SASRec (Bölüm 3, model 3) -- ortak şablonun ModelArayuzu'na uyar. PyTorch.

Girdi: müşterinin eğitimdeki son 50 olayı, gün sepetlerine göre sıralı (sepet içinde `ord_key`); ortak dizi kodu
`hm_model/dizi.py` (K29, K30). Zaman: alışveriş sırası + öğrenilen pooled readout (`readout.py`): temsil = son
  pozisyonun çıktısı + son 50 tekil ürünün ÖĞRENİLEN ağırlıklı gömme ortalaması (`dizi.havuz_logit`; eğitimde önek havuzu,
  sorgu anı sonraki sepetin günü; tahminde kesim). τ ve mevsim yok.
- Model: ürün gömmesi + öğrenilen pozisyon gömmesi -> nedensel Transformer kodlayıcı (ön-normalizasyon) -> son
  LayerNorm. Pozisyon t'nin temsili yalnızca t ve öncesini görür. Skor = <h, ürün gömmesi> (giriş ve çıkış aynı tablo).
- Eğitim: her müşterinin olayları sondan 50'lik parçalara bölünür (en yeni parça tahmin girdisiyle aynı biçim); her
  epoch parçalar karıştırılır (K20). Kayıp yalnızca gün sonu pozisyonlarında, hedef sonraki alışveriş gününün
  sepetinden rastgele ürün (her adımda yeniden), sampled softmax + logQ, 4096 negatif (K29); hedef sepetinin öbür
  ürünleri maskeli (K30). Varyant `kayip = "tam"`: sıcak ürünlerin tamamında softmax.
- Tahmin: son 50 olayın son pozisyonundaki temsil; cold ürün: S2 (K40, `cold_s2.py`): ürün gömmesi en yakın 20 sıcak ürünün
  gömmelerinden doldurulur (yalnızca puanlanan ürünlerde cold varsa; eğitimi etkilemez).
- K25 (Ekip kararları madde 12): ilk kayıp sıcak havuzun tamamındaki softmax, beklenen ln(sıcak ürün sayısı).
- Belirlenimcilik: `torch.use_deterministic_algorithms(True, warn_only=True)`; dropout yalnızca fit_epoch'ta.

Baz (Bölüm 3 + dizi modelleri taban yapılandırması): d128, 2 katman, 2 kafa, dropout 0,2, sampled softmax, AdamW
lr 1e-3, wd 0,01, batch 128, gradyan kırpma 5. Varyantlar: d64; 3 katman; dropout 0,1; tam softmax.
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

BAZ = {"d": 128, "katman": 2, "kafa": 2, "dropout": 0.2, "kayip": "sampled", "lr": 1e-3, "wd": 0.01, "batch": 128,
       "kirpma": 5.0, "L": 50, "init_std": 0.02, "readout": "dikkat"}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "d64": {"d": 64}, "katman3": {"katman": 3}, "dropout0.1": {"dropout": 0.1},
              "tam_softmax": {"kayip": "tam"}}
# Optuna arama alanı (Ekip kararları madde 10): baz ve Bölüm 3'teki 4 varyant alanın içinde.
ARAMA_ALANI = {"d": ("kat", [64, 128]), "katman": ("kat", [1, 2, 3]), "dropout": ("float", 0.0, 0.5),
               "kayip": ("kat", ["sampled", "tam"]), "lr": ("log", 3e-4, 3e-3)}


class SASRec:
    epoch_based = True
    loss_type = "softmax"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        if c["kayip"] not in ("sampled", "tam"):
            raise ValueError("kayip 'sampled' ya da 'tam' olmalı")
        if c["readout"] != "dikkat":
            raise ValueError("readout 'dikkat' olmalı")
        self.c = c
        self.device = torch.device(c.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.D = D.Diziler(veri)
        self.s2, self._s2 = S2.S2(veri.item_static, self.D.is_cold), S2.Onbellek()   # K40: eğitim sıcakları
        self.n_i, self.L, d = veri.n_items, c["L"], c["d"]
        self.PAD = self.n_i
        self.emb = torch.nn.Embedding(self.n_i + 1, d, padding_idx=self.PAD)
        self.pos = torch.nn.Embedding(self.L, d)
        for e in (self.emb, self.pos):
            torch.nn.init.normal_(e.weight, std=c["init_std"])
        with torch.no_grad():
            self.emb.weight[self.PAD].zero_()
        self.enc = D.kodlayici(d, c["kafa"], c["katman"], c["dropout"])
        self.norm = torch.nn.LayerNorm(d)
        self.drop = torch.nn.Dropout(c["dropout"])
        self.dikkat = R.DikkatHavuz(d)
        self.modules = torch.nn.ModuleList([self.emb, self.pos, self.enc, self.norm, self.drop, self.dikkat]).to(self.device)
        self.opt = torch.optim.AdamW(self.modules.parameters(), lr=c["lr"], weight_decay=c["wd"])
        self.pb, self.pe = self.D.parcalar(self.L)
        self.causal = D.nedensel_maske(self.L, self.device)

    def _kodla(self, idx: np.ndarray, ok: np.ndarray) -> torch.Tensor:
        x = np.where(ok, self.D.item[idx], self.PAD)
        t = torch.as_tensor(x, device=self.device)
        h = self.emb(t) + self.pos.weight[None, :, :]
        h = self.enc(self.drop(h), mask=self.causal, is_causal=True)   # sağ dolgu: gerçek pozisyon dolguyu görmez
        return self.norm(h)

    def _batch(self, k: np.ndarray):
        idx, ok = self.D.pencere(self.pb[k], self.pe[k], self.L)
        kp = ok & self.D.hedefli[idx]
        sepet = self.D.sonraki[self.D.bas[idx[kp]]]
        return idx, ok, kp, sepet

    def _havuz(self, idx, kp, sepet):
        """Eğitim havuzu: gün sonu pozisyonuna kadarki önek, sorgu anı sonraki sepetin günü."""
        p = idx[kp]
        return (self.dikkat, *self.D.havuz(self.D.cust[p], p + 1, self.D.gun[self.D.bofs[sepet]]))

    # ---- ModelArayuzu ----
    def initial_loss(self) -> float:
        """K25 (madde 12): eğitimsiz model, sıcak havuzun tamamında softmax (≈ ln(sıcak ürün sayısı))."""
        self.modules.eval()
        with torch.no_grad():
            k = self.rng.choice(self.pb.size, min(self.c["batch"], self.pb.size), replace=False)
            idx, ok, kp, sepet = self._batch(k)
            h = self._kodla(idx, ok)[torch.as_tensor(kp, device=self.device)]
            loss = self.D.tam_kayip(h, sepet, self.D.hedef_cek(self.rng, sepet), self.emb.weight,
                                    self._havuz(idx, kp, sepet))
        return float(loss)

    def n_softmax_classes(self) -> int:
        return int(self.D.warm.size)

    def fit_epoch(self, epoch: int) -> float:
        self.modules.train()
        order = self.rng.permutation(self.pb.size)
        tot, nb = 0.0, 0
        for s in range(0, order.size, self.c["batch"]):
            idx, ok, kp, sepet = self._batch(order[s:s + self.c["batch"]])
            h = self._kodla(idx, ok)[torch.as_tensor(kp, device=self.device)]
            loss = self.D.kayip(h, sepet, self.D.hedef_cek(self.rng, sepet), self.emb.weight, self.rng,
                                self._havuz(idx, kp, sepet), tam=self.c["kayip"] == "tam")
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.modules.parameters(), self.c["kirpma"])
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        self.modules.eval()
        print(self.dikkat.ozet(), flush=True)
        return tot / max(nb, 1)

    def score_batch(self, cust_idx, item_idx):
        cu = np.asarray(cust_idx, dtype=np.int64)
        self.modules.eval()
        with torch.no_grad():
            idx, ok, n = self.D.son_olaylar(cu, self.L)
            H = self._kodla(idx, ok)
            h = H[torch.arange(cu.size, device=self.device), torch.as_tensor(np.maximum(n - 1, 0), device=self.device)]
            h = h * torch.as_tensor(n > 0, dtype=h.dtype, device=self.device)[:, None]   # geçmişsiz müşteri: 0
            it = np.asarray(item_idx, dtype=np.int64)
            W = self.emb.weight
            if self.D.is_cold[it].any():                                 # S2: cold satırlar doldurulmuş kopya
                W = self._s2.al((W,), lambda: self.s2.doldur(self.emb.weight))
            s = self.D.havuz_logit(self.dikkat, h, *self.D.havuz_tahmin(cu), W,
                                   np.asarray(item_idx, dtype=np.int64))
            s = s.float().cpu().numpy()
        return s

    def get_state(self):
        return copy.deepcopy(self.modules.state_dict())   # gerçek kopya (K28)

    def set_state(self, state) -> None:
        self.modules.load_state_dict(state)


def model_kur(veri, config, seed):
    return SASRec(veri, config, seed)
