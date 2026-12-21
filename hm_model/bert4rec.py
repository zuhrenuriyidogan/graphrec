"""BERT4Rec (Bölüm 3, model 4) -- ortak şablonun ModelArayuzu'na uyar. PyTorch.

Girdi: müşterinin eğitimdeki son 50 olayı, gün sepetlerine göre sıralı; ortak dizi kodu `hm_model/dizi.py`. Zaman:
alışveriş sırası + öğrenilen pooled readout (`readout.py`): MASK jetonunun temsili + son 50 tekil ürünün ÖĞRENİLEN
ağırlıklı gömme ortalaması; eğitimde havuz maskelenen sepetten ÖNCEKİ olaylardan, sorgu anı o sepetin günü; tahminde kesim.
τ ve mevsim yok. Çift yönlü Transformer kodlayıcı + maskeli tahmin.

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
- Cold ürün: S2 (K40, `cold_s2.py`): ürün gömmesi en yakın 20 sıcak ürünün
  gömmelerinden doldurulur (yalnızca puanlanan ürünlerde cold varsa; eğitimi etkilemez).

Baz (Bölüm 3 + dizi taban yapılandırması): d128, 2 katman, 2 kafa, p_mask 0,3, p_last 0,5, dropout 0,2, sampled
softmax, AdamW lr 1e-3, wd 0,01, batch 128, gradyan kırpma 5. Varyantlar: p_mask 0,2; d64; 3 katman; dropout 0,1.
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

BAZ = {"d": 128, "katman": 2, "kafa": 2, "p_mask": 0.3, "p_last": 0.5, "dropout": 0.2, "lr": 1e-3, "wd": 0.01,
       "batch": 128, "kirpma": 5.0, "L": 50, "init_std": 0.02, "readout": "dikkat"}
VARYANTLAR = {"baz": {}, "baz_tekrar": {}, "p_mask0.2": {"p_mask": 0.2}, "d64": {"d": 64}, "katman3": {"katman": 3},
              "dropout0.1": {"dropout": 0.1}}
# Optuna arama alanı (Ekip kararları madde 10): baz ve Bölüm 3'teki 4 varyant alanın içinde.
ARAMA_ALANI = {"p_mask": ("float", 0.1, 0.5), "d": ("kat", [64, 128]), "katman": ("kat", [1, 2, 3]),
               "dropout": ("float", 0.0, 0.5), "lr": ("log", 3e-4, 3e-3)}


class BERT4Rec:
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
        self.dikkat = R.DikkatHavuz(d)
        self.modules = torch.nn.ModuleList([self.emb, self.pos, self.enc, self.norm, self.drop, self.dikkat]).to(self.device)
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
        """Eğitim havuzu: maskelenen sepetten önceki olaylar, sorgu anı o sepetin günü."""
        e = self.D.bofs[sepet]
        return (self.dikkat, *self.D.havuz(self.D.cust[e], e, self.D.gun[e]))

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
            loss = self.D.kayip(h, sepet, hedef, self.emb.weight, self.rng, self._havuz(sepet))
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
            idx, ok, n = self.D.son_olaylar(cu, self.L - 1)
            tok = np.c_[np.where(ok, self.D.item[idx], self.PAD), np.full(cu.size, self.PAD)]
            tok[np.arange(cu.size), n] = self.MASK                            # sonraki sepetin yeri
            ok = np.c_[ok, np.zeros(cu.size, bool)]
            ok[np.arange(cu.size), n] = True
            H = self._kodla(tok, ok)
            h = H[torch.arange(cu.size, device=self.device), torch.as_tensor(n, device=self.device)]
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
    return BERT4Rec(veri, config, seed)
