"""Açıklama modülü (v1.8 C-4): skor modelin kendi puanlamasıyla aynı, atıfların toplamı readout katkısı, graf silmesi
kaba kuvvetle (olaylar eğitimden gerçekten çıkarılıp model aynı ağırlıklarla yeniden kurulur), havuz silmesinin
cebirsel özdeşliği, sıra, sadakat tablosu. Smoke paketi ve PyTorch gerekir."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")
SMOKE = Path.home() / "hm_data" / "packages" / "hm-v1-smoke"
pytestmark = pytest.mark.skipif(not (SMOKE / "SHA256SUMS").exists(), reason="smoke paketi yok")

from hm_model import aciklama as A  # noqa: E402
from hm_model import sablon as S  # noqa: E402

KUCUK = {"lightgcn_dikkat": {"d": 16, "katman": 2}, "graphsage_dikkat": {"d": 16, "katman": 1, "batch": 65536},
         "lightfm_dikkat": {"d": 16}, "mlp_dikkat": {"d": 16, "katmanlar": [32, 16]}}
_C = {}


def _veri():
    if "v" not in _C:
        pkg = S.paket_bul(str(SMOKE))
        _re, _tk, sp, _ = S.puanlayici_yukle(pkg)
        _C["v"] = replace(S.veri_yukle(pkg, "val", sp), wd=None)
    return _C["v"]


def _model(ad):
    if ad not in _C:
        torch.set_num_threads(1)
        M = importlib.import_module(f"hm_model.{ad}")
        m = M.model_kur(_veri(), {**KUCUK[ad], "device": "cpu"}, 42)
        m.fit_epoch(1)
        _C[ad] = (M, m)
    return _C[ad]


def _ornekler(m, n=6):
    """Havuzu en az 3 ürünlü müşteriler; her biri için havuzda olmayan bir sıcak ürün ve havuzdaki bir ürün."""
    H, K = m.gecmis.H_t, m.gecmis.K_t
    us = np.flatnonzero((K >= 0).sum(1) >= 3)[:n]
    rng = np.random.default_rng(0)
    out = []
    for u in us:
        havuz = H[u][K[u] >= 0]
        disari = m.warm_items[~np.isin(m.warm_items, havuz)]
        out.append((int(u), int(rng.choice(disari)), int(havuz[0])))
    return out


@pytest.mark.parametrize("ad", list(KUCUK))
def test_skor_modelin_puanlamasiyla_ayni(ad):
    _, m = _model(ad)
    a = A.Aciklayici(m)
    for u, i, h in _ornekler(m):
        for it in (i, h):                                                  # havuz dışı ve havuzdaki (LOO) ürün
            beklenen = float(m.score_batch(np.array([u]), np.array([it]))[0, 0])
            assert abs(a.skor(u, it) - beklenen) < 1e-4, (u, it)


@pytest.mark.parametrize("ad", ["lightgcn_dikkat", "graphsage_dikkat", "lightfm_dikkat"])
def test_atif_toplami_readout_katkisi(ad):
    _, m = _model(ad)
    a = A.Aciklayici(m)
    for u, i, _h in _ornekler(m):
        r = a.ayrisim(u, i)
        assert abs(r["skor"] - (r["taban"] + r["atif_toplam"])) < 1e-4
        at = a.atif(u, i)
        assert abs(float(at["a"].sum()) - 1.0) < 1e-5 and i not in at["item_idx"].to_list()


def test_mlp_gradyan_carpi_girdi():
    """MLP: c_j = <∂s/∂x, a_j v_j>; sonlu farkla karşılaştırma (havuz vektörü x yönünde)."""
    _, m = _model("mlp_dikkat")
    a = A.Aciklayici(m)
    u, i, _ = _ornekler(m)[0]
    at = a.atif(u, i)
    tem = a._tam
    with torch.no_grad():
        H, K = a._havuz(u, {i})
        V = a._havuz_vektorleri(H, tem)
        w = m.dikkat.agirlik(V, torch.as_tensor(K).long())[0]
        x = (w[:, None] * V[0]).double()
        e0 = a._kullanici(u, tem).double()
        j = 0
        eps = 1e-3
        k = np.flatnonzero(K[0] >= 0)[j]

        def s(t):
            e = (e0 + x.sum(0) + t * x[k]).float()
            return float(a._skor_e(e, i, tem))
        fd = (s(eps) - s(-eps)) / (2 * eps)
    c = float(at.filter(pl.col("item_idx") == int(H[0][k]))["c"][0])
    assert abs(fd - c) < 1e-3 * max(1.0, abs(c))


@pytest.mark.parametrize("ad", ["lightgcn_dikkat", "graphsage_dikkat"])
def test_graf_silmesi_kaba_kuvvet(ad):
    """Δ_j: (u, j) olayları eğitimden çıkarılır, model aynı ağırlıklarla yeniden kurulur, score_batch ile karşılaştırılır."""
    M, m = _model(ad)
    a = A.Aciklayici(m)
    v = _veri()
    alan = v.train.group_by("item_idx").agg(pl.col("cust_idx").n_unique().alias("n"))
    cok = set(alan.filter(pl.col("n") >= 2)["item_idx"].to_list())         # j tek alıcılıysa cold olurdu
    say = 0
    for u, i, _h in _ornekler(m, 10):
        at = a.atif(u, i)
        js = [j for j in at["item_idx"].to_list() if j in cok][:1]
        for j in js:
            v2 = replace(v, train=v.train.filter(~((pl.col("cust_idx") == u) & (pl.col("item_idx") == j))))
            m2 = M.model_kur(v2, {**KUCUK[ad], "device": "cpu"}, 42)
            m2.set_state(m.get_state())
            s2 = float(m2.score_batch(np.array([u]), np.array([i]))[0, 0])
            s1 = float(m.score_batch(np.array([u]), np.array([i]))[0, 0])
            assert abs(a.silme(u, i, j) - (s1 - s2)) < 1e-4, (u, i, j)
            say += 1
        if say >= 2:
            break
    assert say >= 1


def test_havuz_silmesi_ozdeslik_lightfm():
    """Nokta çarpımında yalnızca havuzdan silme c'lerin fonksiyonudur (bağımsız test değil)."""
    _, m = _model("lightfm_dikkat")
    a = A.Aciklayici(m)
    for u, i, _h in _ornekler(m):
        at = a.atif(u, i)
        for j in at["item_idx"].to_list()[:3]:
            assert abs(a.silme(u, i, j) - A.havuz_silme_ozdesligi(at, j)) < 1e-4


@pytest.mark.parametrize("ad", ["lightgcn_dikkat", "mlp_dikkat"])
def test_sira_score_batch_ile_ayni(ad):
    _, m = _model(ad)
    a = A.Aciklayici(m)
    aday = m.warm_items[:400]
    for u, _i, h in _ornekler(m, 3):
        i = int(aday[7])
        s = m.score_batch(np.array([u]), aday)[0]
        assert a.sira(u, i, aday) == int((s > s[7]).sum() + 1)


def test_sadakat_tablosu_ve_wilcoxon():
    _, m = _model("lightgcn_dikkat")
    ciftler = [(u, i) for u, i, _ in _ornekler(m, 8)]
    df = A.sadakat(m, ciftler, m.warm_items[:300], seed=1)
    assert set(df["kosul"].unique().to_list()) == {"c_en_yuksek", "a_en_yuksek", "rastgele"}
    assert df.height == 3 * len(ciftler)
    assert ((df["skor"] - df["taban"] - df["atif_toplam"]).abs() < 1e-4).all()   # nokta çarpımı ayrışımı
    assert ((df["atif_payi"] >= 0) & (df["atif_payi"] <= 1)).all()
    t = A.sadakat_testi(df)
    assert t.height == 2


def test_kart_ve_yol_cumlesi(tmp_path):
    v = _veri()
    csv = tmp_path / "articles.csv"
    pl.DataFrame({"article_id": [108775015, 108775044], "prod_name": ["Strap top", "Strap top"],
                  "product_type_name": ["Vest top", "Vest top"], "colour_group_name": ["Black", "White"],
                  "section_name": ["Womens Everyday Basics"] * 2, "garment_group_name": ["Jersey Basic"] * 2,
                  "detail_desc": ["Jersey top with narrow shoulder straps." * 4, None]}).write_csv(csv)
    idx = pl.read_parquet(SMOKE / "item_index.parquet")
    ur = A.urun_tablosu(csv, idx.head(2))
    k = A.kart(ur, 0)
    assert k.startswith("Strap top: Vest top, Black") and k.endswith("…\"")
    assert A.kart(ur, 1) == "Strap top: Vest top, White, Womens Everyday Basics, Jersey Basic"
    cumle = A.yol_cumlesi(v.item_static, ur, v.train, 0, 1)
    assert cumle.startswith("Geçmişinizdeki \"Strap top\"")


ARTICLES = Path.home() / "hm_data" / "raw" / "data" / "raw" / "articles.csv"


def test_kayittan_yukleme_tahmin_dosyasiyla_ayni(tmp_path):
    """modeli_yukle: şablonun kaydettiği ağırlıklarla kurulan model, şablonun top-20 skorlarını aynen verir."""
    S.kos(importlib.import_module("hm_model.lightgcn_dikkat").model_kur, model_adi="lightgcn_dikkat", varyant="baz",
          config={**KUCUK["lightgcn_dikkat"], "device": "cpu"}, paket=str(SMOKE), pencere="val", seed=42,
          cikti=str(tmp_path), sure_butcesi=20)
    kosu = next(tmp_path.glob("*/lightgcn_dikkat/val/baz"))
    m, veri, _wd = A.modeli_yukle(kosu, str(SMOKE), device="cpu")
    p = pl.read_parquet(kosu / "predictions_top20_warm_seed42.parquet").filter(pl.col("rank") <= 3).head(30)
    for u, i, s in p.select("cust_idx", "item_idx", "score").iter_rows():
        assert abs(float(m.score_batch(np.array([u]), np.array([i]))[0, 0]) - s) < 1e-4
    o = A.oneriler(kosu, n=2)
    assert o["rank"].max() == 2 and o.filter(pl.col("rank") == 1).height == o["cust_idx"].n_unique()
    with pytest.raises(SystemExit):
        import json
        prm = json.loads((kosu / "params_seed42.json").read_text())
        (kosu / "params_seed42.json").write_text(json.dumps({**prm, "window": "test"}))
        A.modeli_yukle(kosu, str(SMOKE))


@pytest.mark.skipif(not ARTICLES.exists(), reason="articles.csv yok")
def test_anket_malzemesi_latin_kare_ve_olcut():
    _, m = _model("lightgcn_dikkat")
    v = _veri()
    ur = A.urun_tablosu(ARTICLES, pl.read_parquet(SMOKE / "item_index.parquet"))
    cu = np.unique(v.train["cust_idx"].to_numpy())[:400]
    s = m.score_batch(cu, m.warm_items)
    oneri = pl.DataFrame({"cust_idx": cu.astype(np.int64), "rank": np.ones(cu.size, dtype=np.int16),
                          "item_idx": m.warm_items[s.argmax(1)].astype(np.int64)})
    a1 = A.anket_malzemesi(m, v, ur, oneri, n_madde=6)
    a2 = A.anket_malzemesi(m, v, ur, oneri, n_madde=6)
    assert a1 == a2 and len(a1["maddeler"]) == 6                           # seed'li, elle seçim yok
    for t in range(6):                                                     # her madde her koşulu bir formda alır
        assert {a1["formlar"][f][t]["kosul"] for f in ("F1", "F2", "F3")} == set(A.KOSULLAR)
    for md in a1["maddeler"]:
        assert len(md["gecmis"]) >= 5 and md["dogru_cevap"] in [g["item_idx"] for g in md["gecmis"]]
        assert ":" in md["yol_cumlesi"]
    assert "Madde 1" in A.form_metni(a1, "F1")
    d = A.demo_verisi(m, v, ur, oneri, n_musteri=3, n_oneri=1)
    assert len(d["musteriler"]) == 3
