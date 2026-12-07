"""BERT4Rec (Bölüm 3, model 4) -- ortak şablonun ModelArayuzu'na uyar. PyTorch.

Girdi: müşterinin eğitimdeki son 50 olayı, gün sepetlerine göre sıralı; ortak dizi kodu `hm_model/dizi.py`. Zaman:
alışveriş sırası + pooled readout (K56 c, f, v1.6): MASK jetonunun temsili + son 50 tekil ürünün exp(-yaş/τ) ağırlıklı
gömme ortalaması; eğitimde havuz maskelenen sepetten ÖNCEKİ olaylardan, sorgu anı o sepetin günü; tahminde kesim.
Baz τ 14, ayarda yalnızca τ; mevsim yok. Çift yönlü Transformer kodlayıcı + maskeli tahmin.

Sepet maskesi (Ekip kararları madde 12; K29 ve K30'un BERT4Rec'teki uygulaması):
- Maskeleme gün sepeti düzeyindedir. Maskelenen sepet girdide TEK bir MASK jetonuna indirilir (sepet boyu sızmaz);
  hedef = o sepetten rastgele ürün (her adımda yeniden, K29), kayıp yalnızca o jetonda. Böylece maskelenen sepetin
  ürünleri birbirini görmez (K30) ve hedef sepetin öbür ürünleri kayıpta maskelenir (yanlış negatif olmaz).
  Ürün düzeyinde maske, çift yönlü dikkatte maskelenen ürünün aynı sepetteki öbür ürünleri görmesine izin verirdi.
- Her adımda yeni maske (K20): parçanın son sepeti p_last (0,5) olasılıkla, öbür sepetler p_mask olasılıkla maskelenir.
- Hedef ürün maskelenince girdide aynı ürünün SONRAKİ bütün tekrarları da MASK olur (kayıpsız; Bölüm 3 notu).
- Tahmin: son 49 olayın sonuna bir MASK jetonu eklenir (sonraki sepet); skor o jetonun temsilinden. Bu, eğitimde
  maskelenen son sepetle aynı biçimdir.
- Kayıp: sampled softmax + logQ, 4096 negatif (K29). K25 (madde 12): sıcak havuzun tamamında softmax, ln(sıcak).
- Cold ürün COLD_SKOR (S2 Aşama 10'da; cold_support = "none").

Baz (Bölüm 3 + dizi taban yapılandırması): d128, 2 katman, 2 kafa, p_mask 0,3, p_last 0,5, dropout 0,2, sampled
softmax, AdamW lr 1e-3, wd 0,01, batch 128, gradyan kırpma 5. Varyantlar: p_mask 0,2; d64; 3 katman; dropout 0,1.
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

BAZ = {"d": 128, "katman": 2, "kafa": 2, "p_mask": 0.3, "p_last": 0.5, "dropout": 0.2, "lr": 1e-3, "wd": 0.01,
       "batch": 128, "kirpma": 5.0, "L": 50, "init_std": 0.02, **ZAMAN_BAZ}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "p_mask0.2": {"p_mask": 0.2}, "d64": {"d": 64}, "katman3": {"katman": 3},
              "dropout0.1": {"dropout": 0.1}}
# Optuna arama alanı (Ekip kararları madde 10): baz ve Bölüm 3'teki 4 varyant alanın içinde; zaman yalnızca τ (v1.6).
ARAMA_ALANI = {"p_mask": ("float", 0.1, 0.5), "d": ("kat", [64, 128]), "katman": ("kat", [1, 2, 3]),
               "dropout": ("float", 0.0, 0.5), "lr": ("log", 3e-4, 3e-3), "tau": ("kat", Z.TAU_ALANI)}


class BERT4Rec:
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
        self.n_i, self.L, d = veri.n_items, c["L"], c["d"]
        self.PAD, self.MASK = self.n_i, self.n_i + 1
        self.emb = torch.nn.Embedding(self.n_i + 2, d, padding_idx=self.PAD)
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
        self.pb, self.pe = self.D.parcalar(self.L, yalniz_hedefli=False)

    def _kodla(self, tok: np.ndarray, ok: np.ndarray) -> torch.Tensor:
        t = torch.as_tensor(tok, device=self.device)
        h = self.emb(t) + self.pos.weight[None, :tok.shape[1], :]
        h = self.enc(self.drop(h), src_key_padding_mask=torch.as_tensor(~ok, device=self.device))
        return self.norm(h)

    def _maskele(self, k: np.ndarray, p_mask: float, p_last: float):
        """Sepet maskesi. Dönüş: jetonlar (B, L), geçerlilik, kayıp pozisyonları, hedef sepetleri, hedef ürünler."""
        Dz, rng = self.D, self.rng
        idx, ok = Dz.pencere(self.pb[k], self.pe[k], self.L)
        B, L = idx.shape
        bsk = Dz.bas[idx]
        yeni = ok & np.c_[np.ones(B, bool), bsk[:, 1:] != bsk[:, :-1]]       # satırdaki sepetin ilk pozisyonu
        sira = np.cumsum(yeni, 1) - 1                                         # satır içi sepet sırası
        n_sep = yeni.sum(1)
        maskeli = rng.random((B, L)) < p_mask
        maskeli[np.arange(B), n_sep - 1] = rng.random(B) < p_last            # son sepet: p_last
        mpos = ok & maskeli[np.arange(B)[:, None], np.maximum(sira, 0)]
        kayip = mpos & yeni                                                   # maskeli sepet -> tek jeton
        r_k, c_k = np.nonzero(kayip)
        sepet = bsk[r_k, c_k]
        hedef = Dz.hedef_cek(rng, sepet)
        tok = np.where(mpos, self.MASK, Dz.item[idx])
        if r_k.size:   # hedef ürünün sonraki tekrarları da MASK (kayıpsız)
            hk = r_k * self.n_i + hedef
            o = np.lexsort((c_k, hk))
            hk_s, ilk = np.unique(hk[o], return_index=True)
            ilk_poz = c_k[o][ilk]                                             # anahtarın ilk maskelendiği pozisyon
            pk = np.arange(B)[:, None] * self.n_i + Dz.item[idx]
            j = np.clip(np.searchsorted(hk_s, pk), 0, hk_s.size - 1)
            tekrar = ok & ~mpos & (hk_s[j] == pk) & (np.arange(L)[None, :] > ilk_poz[j])
            tok = np.where(tekrar, self.MASK, tok)
        tut = ok & (~mpos | yeni)                                             # maskeli sepetin yalnız ilk pozisyonu
        o = np.argsort(~tut, axis=1, kind="stable")                           # sola sıkıştır (sıra korunur)
        tok = np.take_along_axis(np.where(tut, tok, self.PAD), o, 1)
        kp = np.take_along_axis(kayip, o, 1)
        ok2 = np.take_along_axis(tut, o, 1)
        return tok, ok2, kp, sepet, hedef

    def _havuz(self, sepet):
        """Eğitim havuzu: maskelenen sepetten önceki olaylar, sorgu anı o sepetin günü (K56 c, v1.6)."""
        if not self.readout:
            return None
        e = self.D.bofs[sepet]
        return self.D.havuz(self.D.cust[e], e, self.D.gun[e], self.tau)

    # ---- ModelArayuzu ----
    def initial_loss(self) -> float:
        """K25 (madde 12): eğitimsiz model, sıcak havuzun tamamında softmax (≈ ln(sıcak ürün sayısı))."""
        self.modules.eval()
        with torch.no_grad():
            k = self.rng.choice(self.pb.size, min(self.c["batch"], self.pb.size), replace=False)
            tok, ok, kp, sepet, hedef = self._maskele(k, self.c["p_mask"], 1.0)
            h = self._kodla(tok, ok)[torch.as_tensor(kp, device=self.device)]
            loss = self.D.tam_kayip(h, sepet, hedef, self.emb.weight, self._havuz(sepet))
        return float(loss)

    def n_softmax_classes(self) -> int:
        return int(self.D.warm.size)

    def fit_epoch(self, epoch: int) -> float:
        self.modules.train()
        order = self.rng.permutation(self.pb.size)
        tot, nb = 0.0, 0
        for s in range(0, order.size, self.c["batch"]):
            tok, ok, kp, sepet, hedef = self._maskele(order[s:s + self.c["batch"]], self.c["p_mask"], self.c["p_last"])
            if not kp.any():
                continue
            h = self._kodla(tok, ok)[torch.as_tensor(kp, device=self.device)]
            loss = self.D.kayip(h, sepet, hedef, self.emb.weight, self.rng, havuz=self._havuz(sepet))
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
            idx, ok, n = self.D.son_olaylar(cu, self.L - 1)
            tok = np.c_[np.where(ok, self.D.item[idx], self.PAD), np.full(cu.size, self.PAD)]
            tok[np.arange(cu.size), n] = self.MASK                            # sonraki sepetin yeri
            ok = np.c_[ok, np.zeros(cu.size, bool)]
            ok[np.arange(cu.size), n] = True
            H = self._kodla(tok, ok)
            h = H[torch.arange(cu.size, device=self.device), torch.as_tensor(n, device=self.device)]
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
    return BERT4Rec(veri, config, seed)
