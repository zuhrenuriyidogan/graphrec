"""Eğitimde negatif/aday ürün, müşterinin havuzundaysa kendisi çıkarılarak puanlanır (plan B-4; tahmindeki
`Gecmis.adaylar` ile aynı ilke). Kaba kuvvet: toplu kayıp = her çiftin tek tek, açıkça maskelenmiş havuzla kaybı."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from hm_model import zaman as Z  # noqa: E402
from unit_tests.test_dikkat import _kur, _veri  # noqa: E402

F = torch.nn.functional
BPR = [("lightfm_dikkat", {"kip": "hibrit"}), ("lightfm_dikkat", {"kip": "id"}), ("mlp_dikkat", {"katmanlar": [16, 8]}),
       ("lightgcn_dikkat", {"graf": "standart"}), ("lightgcn_dikkat", {"graf": "zamansal"}),
       ("graphsage_dikkat", {"graf": "standart"}), ("graphsage_dikkat", {"graf": "zamansal"})]


def _kaynak(m):
    """Eğitim havuzlarının kaynağı: zamansal grafta HaftalikGraf, öbürlerinde Gecmis."""
    return m.hg if getattr(m, "hg", None) is not None else m.gecmis


def _t(a):
    return torch.as_tensor(np.atleast_1d(a))


def _birimler_ve_negatifler(m, n_birim=40, seed=1):
    """Havuzu dolu birimler; yarısının negatifi kendi havuzundan (≠ pozitif), yarısı havuzda olmayan sıcak ürün."""
    r = np.random.default_rng(seed)
    aday = np.arange(m.u.size)
    if getattr(m, "hg", None) is not None:                          # zamansal: tek haftanın birimleri (tek graf)
        aday = aday[m.hg.hafta == np.bincount(m.hg.hafta).argmax()]
    H, K = _kaynak(m).egitim(aday, m.i[aday])
    dolu = aday[(K >= 0).sum(1) >= 3]
    k = r.choice(dolu, n_birim, replace=False)
    H, K = _kaynak(m).egitim(k, m.i[k])
    warm = np.flatnonzero(~np.asarray(m.is_cold))
    n = np.empty(k.size, dtype=np.int64)
    for j in range(k.size):
        havuz = H[j][K[j] >= 0]
        n[j] = r.choice(havuz) if j % 2 == 0 else r.choice(np.setdiff1d(warm, H[j]))
    assert ((H == n[:, None]) & (K >= 0)).any(1).sum() == (k.size + 1) // 2
    return k, n


def _beklenen_bpr(m, ad, k, n, G=None):
    out = []
    graf = ad in ("lightgcn_dikkat", "graphsage_dikkat")
    if graf:
        hc, hi = (lambda f: (f[:m.n_u], f[m.n_u:]))(m._propagate(G)) if ad == "lightgcn_dikkat" else m._propagate(False, G)
    for j in range(k.size):
        u, p, nj = m.u[k[j]], m.i[k[j]], n[j]
        H, K = _kaynak(m).egitim(k[j:j + 1], np.array([p]))
        Kn = np.where(H == nj, np.int8(-1), K)                      # negatif de çıkarılmış havuz (açık maske)
        if graf:
            ep = hc[_t(u)] + Z.havuzla(m.dikkat, hi, H, K)
            en = hc[_t(u)] + Z.havuzla(m.dikkat, hi, H, Kn)
            x = (ep * hi[_t(p)]).sum(1) - (en * hi[_t(nj)]).sum(1)
        else:
            e = m.user(_t(u))
            vp, bp = m._item(_t(p), m._keep(np.array([p]), False))
            vn, bn = m._item(_t(nj), m._keep(np.array([nj]), False))
            x = m._cift(e + m._havuz(H, K), vp) + bp - m._cift(e + m._havuz(H, Kn), vn) - bn
        if getattr(m, "mevsim", ad == "graphsage_dikkat"):
            ay = _t(m.ay[k[j]])
            x = x + Z.mevsim_skoru(m, _t(p), ay) - Z.mevsim_skoru(m, _t(nj), ay)
        out.append(F.softplus(-x))
    return float(torch.cat(out).mean())


@pytest.mark.parametrize("ad,cfg", BPR)
def test_bpr_negatifi_kendi_havuzundan_cikar(ad, cfg):
    m = _kur(ad, cfg, _veri())
    m.fit_epoch(1)                                                  # ağırlıklar sıfırdan farklı olsun
    k, n = _birimler_ve_negatifler(m)
    m._negatives = lambda users: n
    G = None
    if getattr(m, "hg", None) is not None:
        m.hg.negatifler = lambda rng, kk: n
        kenar = m.hg.kenarlar(int(m.hg.hafta[k[0]]))
        G = m._adj_kur(*kenar) if ad == "lightgcn_dikkat" else m._ci_kur(*kenar)
    if hasattr(m, "_kip"):
        m._kip(False)
    with torch.no_grad():
        if ad == "lightgcn_dikkat":
            kayip = float(m._bpr_k(k, G)[0])
        elif ad == "graphsage_dikkat":
            kayip = float(m._bpr(k, False, G)[0])
        else:
            kayip = float(m._bpr_k(k, train=False)[0])
        beklenen = _beklenen_bpr(m, ad, k, n, G)
    assert abs(kayip - beklenen) < 1e-5, (kayip, beklenen)


def test_two_tower_adaylar_kendi_havuzundan_cikar():
    m = _kur("two_tower", {}, _veri())
    m.fit_epoch(1)
    m.modules.eval()
    k, _ = _birimler_ve_negatifler(m, n_birim=12)
    p = m.i[k]
    H0, K0 = m.gecmis.egitim(k, p)
    r = np.random.default_rng(3)
    neg = np.concatenate([H0[K0 >= 0][:30], r.choice(m.D.warm, 200)])   # havuzdan ürünler + tekrar edenler
    neg = np.concatenate([neg, neg[:10]])
    m.D.negatifler = lambda rng, k=0: neg
    with torch.no_grad():
        kayip = float(m._kayip(k, train=False))
        ut, etiket = np.unique(p, return_inverse=True)
        aday = np.concatenate([ut, neg])
        ta = torch.as_tensor(aday)
        v, _ = m._item(ta, m._keep(aday, False))
        Mev = torch.stack([Z.mevsim_skoru(m, ta, torch.tensor(a)) for a in range(12)])
        out = []
        for j in range(k.size):
            H, K = m.gecmis.egitim(k[j:j + 1], p[j:j + 1])
            Hc = np.repeat(H, aday.size, 0)
            Kc = np.where(Hc == aday[:, None], np.int8(-1), np.repeat(K, aday.size, 0))   # her aday kendi havuzsuz
            uv = m._kullanici(Hc, Kc, np.full(aday.size, m.gecmis.gun_e[k[j]]))
            lg = (uv * v).sum(1) / m.c["sicaklik"] - torch.as_tensor(m.D.logq[aday], dtype=uv.dtype) + Mev[m.ay[k[j]]]
            kopya = torch.as_tensor((aday == p[j]) & (np.arange(aday.size) != etiket[j]))
            lg = lg.masked_fill(kopya, float("-inf"))
            out.append(F.cross_entropy(lg[None, :], torch.as_tensor([etiket[j]])))
        beklenen = float(torch.stack(out).mean())
    assert abs(kayip - beklenen) < 1e-5, (kayip, beklenen)


def test_ortak_adaylar_kaba_kuvvet():
    r = np.random.default_rng(0)
    H = np.stack([r.permutation(40)[:8] for _ in range(30)])          # havuz satırı tekil ürünler
    K = np.where(r.random((30, 8)) < 0.8, np.int8(2), np.int8(-1))
    aday = r.integers(0, 40, 25)                                   # tekrar eden adaylar
    rr, Kc, say, sutun = Z.ortak_adaylar(H, K, aday)
    beklenen = {(i, c) for i in range(30) for c in range(25) if ((H[i] == aday[c]) & (K[i] >= 0)).any()}
    ciftler = list(zip(np.repeat(rr, say).tolist(), sutun.tolist()))
    assert set(ciftler) == beklenen and len(ciftler) == len(beklenen)
    bas = np.r_[0, np.cumsum(say)]
    for y, (i, kk) in enumerate(zip(rr, Kc)):
        for c in sutun[bas[y]:bas[y + 1]]:
            assert np.array_equal(kk, np.where(H[i] == aday[c], -1, K[i]))
