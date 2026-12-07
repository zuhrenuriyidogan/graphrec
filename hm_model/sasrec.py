"""SASRec (Bölüm 3, model 3) -- ortak şablonun ModelArayuzu'na uyar. PyTorch.

Girdi: müşterinin eğitimdeki son 50 olayı, gün sepetlerine göre sıralı (sepet içinde `ord_key`); ortak dizi kodu
`hm_model/dizi.py` (K29, K30). Zaman: alışveriş sırası + pooled readout (K56 c, f, v1.6): temsil = son pozisyonun
  çıktısı + son 50 tekil ürünün exp(-yaş/τ) ağırlıklı gömme ortalaması (`dizi.havuz_logit`; eğitimde önek havuzu,
  sorgu anı sonraki sepetin günü; tahminde kesim). Baz τ 14, ayarda yalnızca τ; mevsim yok.
- Model: ürün gömmesi + öğrenilen pozisyon gömmesi -> nedensel Transformer kodlayıcı (ön-normalizasyon) -> son
  LayerNorm. Pozisyon t'nin temsili yalnızca t ve öncesini görür. Skor = <h, ürün gömmesi> (giriş ve çıkış aynı tablo).
- Eğitim: her müşterinin olayları sondan 50'lik parçalara bölünür (en yeni parça tahmin girdisiyle aynı biçim); her
  epoch parçalar karıştırılır (K20). Kayıp yalnızca gün sonu pozisyonlarında, hedef sonraki alışveriş gününün
  sepetinden rastgele ürün (her adımda yeniden), sampled softmax + logQ, 4096 negatif (K29); hedef sepetinin öbür
  ürünleri maskeli (K30). Varyant `kayip = "tam"`: sıcak ürünlerin tamamında softmax.
- Tahmin: son 50 olayın son pozisyonundaki temsil; cold ürün COLD_SKOR (S2 Aşama 10'da; cold_support = "none").
- K25 (Ekip kararları madde 12): ilk kayıp sıcak havuzun tamamındaki softmax, beklenen ln(sıcak ürün sayısı).
- Belirlenimcilik: `torch.use_deterministic_algorithms(True)`; dropout yalnızca fit_epoch'ta.

Baz (Bölüm 3 + dizi modelleri taban yapılandırması): d128, 2 katman, 2 kafa, dropout 0,2, sampled softmax, AdamW
lr 1e-3, wd 0,01, batch 128, gradyan kırpma 5. Varyantlar: d64; 3 katman; dropout 0,1; tam softmax.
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

BAZ = {"d": 128, "katman": 2, "kafa": 2, "dropout": 0.2, "kayip": "sampled", "lr": 1e-3, "wd": 0.01, "batch": 128,
       "kirpma": 5.0, "L": 50, "init_std": 0.02, **ZAMAN_BAZ}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "d64": {"d": 64}, "katman3": {"katman": 3}, "dropout0.1": {"dropout": 0.1},
              "tam_softmax": {"kayip": "tam"}}
# Optuna arama alanı (Ekip kararları madde 10): baz ve Bölüm 3'teki 4 varyant alanın içinde; zaman yalnızca τ (v1.6).
ARAMA_ALANI = {"d": ("kat", [64, 128]), "katman": ("kat", [1, 2, 3]), "dropout": ("float", 0.0, 0.5),
               "kayip": ("kat", ["sampled", "tam"]), "lr": ("log", 3e-4, 3e-3), "tau": ("kat", Z.TAU_ALANI)}


class SASRec:
    epoch_based = True
    loss_type = "softmax"

    def __init__(self, veri, config: dict, seed: int):
        c = {**BAZ, **config}
        if c["kayip"] not in ("sampled", "tam"):
            raise ValueError("kayip 'sampled' ya da 'tam' olmalı")
        Z.secenek_kontrolu(c, mevsim=False)
        self.tau, self.readout = c["tau"], c["readout"] == "havuz"
        self.c = c
        self.device = torch.device(c.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.D = D.Diziler(veri)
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
        self.modules = torch.nn.ModuleList([self.emb, self.pos, self.enc, self.norm, self.drop]).to(self.device)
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
        """Eğitim havuzu: gün sonu pozisyonuna kadarki önek, sorgu anı sonraki sepetin günü (K56 c, v1.6)."""
        if not self.readout:
            return None
        p = idx[kp]
        return self.D.havuz(self.D.cust[p], p + 1, self.D.gun[self.D.bofs[sepet]], self.tau)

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
                                tam=self.c["kayip"] == "tam", havuz=self._havuz(idx, kp, sepet))
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.modules.parameters(), self.c["kirpma"])
            self.opt.step()
            tot += float(loss.detach())
            nb += 1
        self.modules.eval()
        return tot / max(nb, 1)

    def score_batch(self, cust_idx, item_idx):
        cu = np.asarray(cust_idx, dtype=np.int64)
        it = torch.as_tensor(np.asarray(item_idx, dtype=np.int64), device=self.device)
        self.modules.eval()
        with torch.no_grad():
            idx, ok, n = self.D.son_olaylar(cu, self.L)
            H = self._kodla(idx, ok)
            h = H[torch.arange(cu.size, device=self.device), torch.as_tensor(np.maximum(n - 1, 0), device=self.device)]
            h = h * torch.as_tensor(n > 0, dtype=h.dtype, device=self.device)[:, None]   # geçmişsiz müşteri: 0
            if self.readout:
                H_, LW = self.D.havuz_tahmin(cu, self.tau)
                s = self.D.havuz_logit(h, H_, LW, self.emb.weight, np.asarray(item_idx, dtype=np.int64))
            else:
                s = h @ self.emb.weight[it].T
            s = s.float().cpu().numpy()
        return self.D.cold_maskele(s, item_idx)

    def get_state(self):
        return copy.deepcopy(self.modules.state_dict())   # gerçek kopya (K28)

    def set_state(self, state) -> None:
        self.modules.load_state_dict(state)


def model_kur(veri, config, seed):
    return SASRec(veri, config, seed)
