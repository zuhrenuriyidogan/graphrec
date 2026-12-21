"""Açıklama ve sadakat (v1.8, C-4): eğitilmiş bir modelin bir (müşteri u, öneri i) çifti için hangi geçmiş ürününe
dayandığı.

Atıf (öğrenilen readout'tan, `readout.py`): müşteri temsili e_u = h_u + Σ_j a_j v_j olduğundan
    nokta çarpımlı modeller (LightGCN-dikkat, GraphSAGE-dikkat, LightFM-dikkat):  c_j = a_j · ⟨v_j, v_i⟩
    ve s(u, i) = ⟨h_u, v_i⟩ + Σ_j c_j (+ ürün sapması), yani Σ_j c_j readout'un skora katkısının tamamıdır.
    MLP-dikkat (doğrusal değil): gradyan × girdi, c_j = ⟨∂s/∂x, a_j v_j⟩, x = havuz vektörü.
Puanlanan ürün i havuzdan çıkarılır (modelin kendi puanlamasıyla aynı, LOO); kalan ağırlıklar yeniden normalize olur.

Sadakat ölçütleri:
    Birincil (bağımsız): GRAF SİLMESİ. LightGCN-dikkat ve GraphSAGE-dikkat'te (u, j) kenarı tahmin grafından ve j
    müşterinin havuzundan birlikte kaldırılır, yayılım baştan hesaplanır, s(u, i) yeniden puanlanır:
    Δ_j = s(u, i) − s'(u, i). Ayrıca i'nin sıcak havuzdaki sırasının değişimi.
    Tutarlılık kontrolü: yalnızca havuzdan silme. Nokta çarpımlı modellerde bağımsız bir test DEĞİLDİR:
    Δ_j = c_j − (a_j / (1 − a_j)) Σ_{k≠j} c_k (cebirsel özdeşlik; `havuz_silme_ozdesligi` sınar). MLP'de bağımsızdır.
Karşılaştırma üçlüsü: en yüksek c_j / en yüksek a_j / rastgele havuz ürünü (seed'li), eşlenik Wilcoxon (`sadakat`).

Gösterim: ürünler fotoğrafsız METİN KARTI ile (`articles.csv`: prod_name, product_type_name, colour_group_name,
section_name, garment_group_name, kısaltılmış detail_desc). Yol cümlesi (gerekçe, sadakat iddiası yok) yalnızca
date < cut verisinden: i ile j'nin ortak özellikleri ve ikisini birlikte almış müşteri sayısı.
Hiçbir yerde test penceresinin hedefleri kullanılmaz; açıklama val modelinin kendi eğitim verisiyle yapılır.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch

from hm_model import readout as R

GRAF_MODELLERI = ("LightGCNDikkat", "GraphSAGEDikkat")
KART_SUTUNLARI = ["prod_name", "product_type_name", "colour_group_name", "section_name", "garment_group_name",
                  "detail_desc"]
ORTAK_OZELLIK = {"product_type_idx": "ürün tipi", "colour_group_idx": "renk", "section_idx": "bölüm",
                 "garment_group_idx": "giysi grubu", "graphical_appearance_idx": "desen", "department_idx": "departman"}


def _t(a, dev):
    return torch.as_tensor(np.asarray(a), device=dev)


def _havuz_cikar(H: np.ndarray, K: np.ndarray, cikar) -> np.ndarray:
    """Havuzdan `cikar` kümesindeki ürünleri çıkarır (kova -1)."""
    return np.where(np.isin(H, np.asarray(list(cikar), dtype=np.int64)), np.int8(-1), K)


class Aciklayici:
    """Eğitilmiş bir *-dikkat modeli için atıf, silme ve sıra. Desteklenen: LightGCN-dikkat, GraphSAGE-dikkat
    (graf silmesi), LightFM-dikkat, MLP-dikkat (havuzdan silme)."""

    def __init__(self, model):
        self.m = model
        self.ad = type(model).__name__
        self.graf = self.ad in GRAF_MODELLERI
        self.dev = model.device
        if hasattr(model, "modules") and hasattr(model.modules, "eval"):
            model.modules.eval()
        self._tam = self.temsil()

    # ---------------- temsiller ----------------
    def _ciftler(self) -> tuple[np.ndarray, np.ndarray]:
        """Tahmin grafının müşteri-ürün kenarları (eğitimdeki tekil çiftler, sıralı)."""
        return np.divmod(self.m.pos_keys, self.m.n_i)

    @torch.no_grad()
    def temsil(self, silinen: tuple[int, int] | None = None):
        """(h_c, h_i, b): müşteri ve ürün vektörleri, ürün sapması (yoksa None). silinen = (u, j): bu kenar
        tahmin grafından çıkarılarak yayılım baştan (yalnızca graf modelleri)."""
        m = self.m
        if self.ad == "LightGCNDikkat":
            if silinen is None:
                f = m._final_emb()
            else:
                u, i = self._ciftler()
                keep = ~((u == silinen[0]) & (i == silinen[1]))
                f = m._propagate(m._adj_kur(u[keep], i[keep]))
            if hasattr(m, "tahmin_tablosu"):        # §15: eğitimin görmediği ürünler S2 ile, puanlamadaki gibi
                f = m.tahmin_tablosu(f)
            return f[:m.n_u], f[m.n_u:], None
        if self.ad == "GraphSAGEDikkat":
            if silinen is None:
                return m._final_emb()
            u, i = self._ciftler()
            keep = ~((u == silinen[0]) & (i == silinen[1]))
            hc, hi = m._propagate(False, m._ci_kur(u[keep], i[keep]))
            return hc, hi, m._final_emb()[2]
        if silinen is not None:
            raise ValueError(f"{self.ad}: graf silmesi yalnızca graf modellerinde")
        return None

    # ---------------- skor ve atıf ----------------
    def _havuz(self, u: int, cikar=()) -> tuple[np.ndarray, np.ndarray]:
        H, K = self.m.gecmis.tahmin(np.array([u], dtype=np.int64))
        return H, _havuz_cikar(H, K, cikar)

    def _havuz_vektorleri(self, H: np.ndarray, tem) -> torch.Tensor:
        """(1, L, d): havuzdaki ürünlerin readout'a giren vektörleri."""
        m = self.m
        if self.graf:
            return torch.nn.functional.embedding(_t(H, self.dev), tem[1])
        v, _ = m._item(_t(H.reshape(-1), self.dev), m._havuz_keep(H.size))
        return v.view(*H.shape, -1)

    def _hedef(self, i: int, tem):
        """Ürün i'nin skor tarafı: graf -> (h_i, sapma); LightFM -> (v_i, b_i); MLP -> (wv(v_i), b_i)."""
        if self.graf:
            hi, b = tem[1], tem[2]
            return hi[i], (0.0 if b is None else b[i])
        v, b = self.m._all_items()
        return v[i], b[i]

    def _kullanici(self, u: int, tem):
        if self.graf:
            return tem[0][u]
        return self.m.user(_t([u], self.dev))[0]

    def _skor_e(self, e: torch.Tensor, i: int, tem) -> torch.Tensor:
        vi, bi = self._hedef(i, tem)
        if self.ad == "MLPDikkat":
            ag = self.m.ag
            return ag.cikis(ag.gizli(ag.wu(e[None]) + vi[None])).squeeze() + bi
        return (e * vi).sum() + bi

    @torch.no_grad()
    def skor(self, u: int, i: int, cikar=(), tem=None) -> float:
        """s(u, i); i ve `cikar` havuzdan çıkarılmış. tem verilmezse tam graf."""
        tem = self._tam if tem is None else tem
        H, K = self._havuz(u, {i, *cikar})
        V = self._havuz_vektorleri(H, tem)
        e = self._kullanici(u, tem) + self.m.dikkat(V, K)[0]
        return float(self._skor_e(e, i, tem))

    def atif(self, u: int, i: int) -> pl.DataFrame:
        """Havuzdaki her ürün j için a_j (readout ağırlığı), c_j (atıf), yaş kovası; c_j'ye göre azalan."""
        tem = self._tam
        H, K = self._havuz(u, {i})
        with torch.no_grad():
            V = self._havuz_vektorleri(H, tem)
            a = self.m.dikkat.agirlik(V, _t(K, self.dev).long())[0]
        dolu = K[0] >= 0
        if self.ad == "MLPDikkat":                                         # gradyan × girdi
            x = (a[:, None] * V[0]).detach()
            pool = x.sum(0).clone().requires_grad_(True)
            e = self._kullanici(u, tem).detach() + pool
            s = self._skor_e(e, i, tem)
            g, = torch.autograd.grad(s, pool)
            c = (x @ g).detach()
        else:
            with torch.no_grad():
                vi, _ = self._hedef(i, tem)
                c = a * (V[0] @ vi)
        return (pl.DataFrame({"item_idx": H[0][dolu].astype(np.int64), "a": a[dolu].float().cpu().numpy(),
                              "c": c[dolu].float().cpu().numpy(), "kova": K[0][dolu].astype(np.int8)})
                .sort(["c", "item_idx"], descending=[True, False]))

    def ayrisim(self, u: int, i: int) -> dict:
        """Nokta çarpımlı modellerde s = ⟨h_u, v_i⟩ + Σ c_j + b_i (test için)."""
        tem = self._tam
        with torch.no_grad():
            vi, bi = self._hedef(i, tem)
            taban = float((self._kullanici(u, tem) * vi).sum() + bi)
        return {"skor": self.skor(u, i), "taban": taban, "atif_toplam": float(self.atif(u, i)["c"].sum())}

    # ---------------- silme ----------------
    def silme(self, u: int, i: int, j: int) -> float:
        """Δ_j = s(u, i) − s'(u, i). Graf modellerinde (u, j) kenarı + havuz girdisi, yayılım baştan (birincil);
        diğerlerinde yalnızca havuz girdisi (tutarlılık kontrolü)."""
        tem = self.temsil((u, j)) if self.graf else None
        return self.skor(u, i) - self.skor(u, i, cikar={j}, tem=tem)

    @torch.no_grad()
    def sira(self, u: int, i: int, adaylar: np.ndarray, cikar=(), tem=None) -> int:
        """i'nin `adaylar` ∪ {i} arasındaki sırası (1 = en üst); her aday kendi LOO'suyla puanlanır."""
        tem = self._tam if tem is None else tem
        adaylar = np.asarray(adaylar, dtype=np.int64)
        if not (adaylar == i).any():                                        # öneri adaylarda yoksa eklenir
            adaylar = np.append(adaylar, np.int64(i))
        H, K = self._havuz(u, set(cikar))
        V = self._havuz_vektorleri(H, tem)
        e = self._kullanici(u, tem) + self.m.dikkat(V, K)[0]
        if self.ad == "MLPDikkat":
            ag = self.m.ag
            vA, bA = self.m._all_items()
            s = ag.matris(ag.wu(e[None]), vA[_t(adaylar, self.dev)])[0] + bA[_t(adaylar, self.dev)]
        else:
            vA = tem[1] if self.graf else self.m._all_items()[0]
            bA = tem[2] if self.graf else self.m._all_items()[1]
            s = vA[_t(adaylar, self.dev)] @ e
            if bA is not None:
                s = s + bA[_t(adaylar, self.dev)]
        s = s.float().cpu().numpy().copy()
        havuzda = np.flatnonzero(np.isin(adaylar, H[0][K[0] >= 0]))
        for k in havuzda:                                                   # LOO: aday havuzdan çıkarılarak
            s[k] = self.skor(u, int(adaylar[k]), cikar=cikar, tem=tem)
        si = s[adaylar == i][0]
        return int((s > si).sum() + 1)


# ---------------- sadakat deneyi ----------------
def sadakat(model, ciftler: list[tuple[int, int]], adaylar: np.ndarray, seed: int = 42,
            sira_olc: bool = True) -> pl.DataFrame:
    """Her (u, i) için üç silme: en yüksek c_j, en yüksek a_j, rastgele havuz ürünü (seed'li). Havuzu < 2 ürün olan
    müşteri atlanır. Dönüş: u, i, kosul, j, delta, sira_once, sira_sonra ve betimsel sütunlar skor, taban,
    atif_toplam, atif_payi = |Σc_j| / (|taban| + |Σc_j|): skorun ne kadarının havuzdan (açıklanan kısımdan) geldiği.
    Nokta çarpımlı modellerde skor = taban + Σc_j; MLP'de c_j gradyan × girdi olduğu için taban ve pay yazılmaz."""
    A = Aciklayici(model)
    rng = np.random.default_rng(seed)
    satir = []
    for u, i in ciftler:
        at = A.atif(int(u), int(i))
        if at.height < 2:
            continue
        js = {"c_en_yuksek": int(at["item_idx"][0]),
              "a_en_yuksek": int(at.sort(["a", "item_idx"], descending=[True, False])["item_idx"][0]),
              "rastgele": int(at["item_idx"][int(rng.integers(at.height))])}
        once = A.sira(int(u), int(i), adaylar) if sira_olc else None
        if A.ad == "MLPDikkat":
            ay = {"skor": A.skor(int(u), int(i)), "taban": None, "atif_toplam": float(at["c"].sum()), "atif_payi": None}
        else:
            ay = A.ayrisim(int(u), int(i))
            ay["atif_payi"] = abs(ay["atif_toplam"]) / (abs(ay["taban"]) + abs(ay["atif_toplam"]) + 1e-12)
        for kosul, j in js.items():
            d = A.silme(int(u), int(i), j)
            sonra = None
            if sira_olc:
                tem = A.temsil((int(u), j)) if A.graf else None
                sonra = A.sira(int(u), int(i), adaylar, cikar={j}, tem=tem)
            satir.append({"u": int(u), "i": int(i), "kosul": kosul, "j": j, "delta": d,
                          "sira_once": once, "sira_sonra": sonra, **ay})
    return pl.DataFrame(satir)


def sadakat_testi(df: pl.DataFrame) -> pl.DataFrame:
    """Eşlenik tek yönlü Wilcoxon: Δ(c_en_yuksek) > Δ(rastgele) ve > Δ(a_en_yuksek)."""
    from scipy.stats import wilcoxon
    p = df.pivot(on="kosul", index=["u", "i"], values="delta")
    out = []
    for ref in ("rastgele", "a_en_yuksek"):
        fark = (p["c_en_yuksek"] - p[ref]).to_numpy()
        fark = fark[fark != 0]
        r = wilcoxon(fark, alternative="greater") if fark.size else None
        out.append({"karsilastirma": f"c_en_yuksek > {ref}", "n": int(p.height), "n_sifir_olmayan": int(fark.size),
                    "medyan_fark": float(np.median((p["c_en_yuksek"] - p[ref]).to_numpy())),
                    "p": None if r is None else float(r.pvalue)})
    return pl.DataFrame(out)


def havuz_silme_ozdesligi(at: pl.DataFrame, j: int) -> float:
    """Nokta çarpımlı modelde yalnızca havuzdan silmenin cebirsel karşılığı:
    Δ_j = c_j − (a_j / (1 − a_j)) Σ_{k≠j} c_k."""
    r = at.filter(pl.col("item_idx") == j)
    a, c = float(r["a"][0]), float(r["c"][0])
    return c - a / (1 - a) * (float(at["c"].sum()) - c)


# ---------------- metin kartı ve yol cümlesi ----------------
def urun_tablosu(articles_csv: str | Path, item_index: pl.DataFrame) -> pl.DataFrame:
    """item_idx -> kart alanları (articles.csv; görsel yok)."""
    art = pl.read_csv(articles_csv, columns=["article_id", *KART_SUTUNLARI],
                      schema_overrides={"article_id": pl.Int64})
    return item_index.select(pl.col("item_idx").cast(pl.Int64), pl.col("article_id").cast(pl.Int64)) \
        .join(art, on="article_id", how="left")


def kart(urunler: pl.DataFrame, item: int, aciklama_uzunlugu: int = 90) -> str:
    r = urunler.filter(pl.col("item_idx") == item).row(0, named=True)
    d = (r["detail_desc"] or "").strip()
    if len(d) > aciklama_uzunlugu:
        d = d[:aciklama_uzunlugu].rsplit(" ", 1)[0] + "…"
    alanlar = ", ".join(x for x in (r["product_type_name"], r["colour_group_name"], r["section_name"],
                                    r["garment_group_name"]) if x)
    return f"{r['prod_name']}: {alanlar}" + (f"; \"{d}\"" if d else "")


def birlikte_alim(train: pl.DataFrame, i: int, j: int) -> int:
    """Eğitim döneminde (date < cut) hem i'yi hem j'yi almış müşteri sayısı."""
    a = train.filter(pl.col("item_idx") == i).select("cust_idx").unique()
    b = train.filter(pl.col("item_idx") == j).select("cust_idx").unique()
    return a.join(b, on="cust_idx").height


def yol_cumlesi(item_static: pl.DataFrame, urunler: pl.DataFrame, train: pl.DataFrame, i: int, j: int) -> str:
    """Gerekçe cümlesi: ortak özellikler (item_static, 0 = bilinmiyor sayılmaz) ve birlikte alım (date < cut)."""
    si = item_static.filter(pl.col("item_idx") == i).row(0, named=True)
    sj = item_static.filter(pl.col("item_idx") == j).row(0, named=True)
    ortak = [ad for k, ad in ORTAK_OZELLIK.items() if si[k] and si[k] == sj[k]]
    n = birlikte_alim(train, i, j)
    pj = urunler.filter(pl.col("item_idx") == j)["prod_name"][0]
    parca = []
    if ortak:
        parca.append("ikisinin " + ", ".join(ortak) + " aynı")
    if n:
        parca.append(f"daha önce {n} müşteri ikisini de aldı")
    return f"Geçmişinizdeki \"{pj}\" ürününe dayanıyor" + (": " + "; ".join(parca) + "." if parca else ".")


# ---------------- kayıtlı modeli yükleme ----------------
def modul_adi(model_adi: str) -> str:
    """Sonuç klasöründeki model adı -> hm_model modülü (kip ekleri atılır)."""
    for ek in ("_hibrit", "_id", "_featid", "_feat"):
        if model_adi.endswith(ek):
            return model_adi[: -len(ek)]
    return model_adi


def modeli_yukle(kosu: str | Path, paket: str, seed: int = 42, device: str | None = None):
    """Bir koşu klasöründen (…/{model}/val/{varyant}/) modeli, kayıtlı en iyi ağırlıklarıyla kurar.
    Dönüş: (model, veri (hedefsiz), wd (puanlayıcının pencere verisi; yalnızca sıcak havuz için))."""
    import importlib
    import json
    from dataclasses import replace

    from hm_model import sablon as S
    kosu = Path(kosu)
    prm = json.loads((kosu / f"params_seed{seed}.json").read_text())
    if prm["window"] == "test":
        raise SystemExit("DUR: açıklama test penceresinin modeliyle yapılmaz (val koşusu kullanın)")
    pkg = S.paket_bul(paket)
    _re, _tk, sp, _ = S.puanlayici_yukle(pkg)
    veri = S.veri_yukle(pkg, prm["window"], sp)
    M = importlib.import_module(f"hm_model.{modul_adi(prm['model'])}")
    cfg = dict(prm["config"])
    if device:
        cfg["device"] = device
    model = M.model_kur(replace(veri, wd=None), cfg, seed)
    pt = kosu / f"best_seed{seed}.pt"
    state = torch.load(pt, map_location=model.device, weights_only=False) if pt.exists() else \
        __import__("pickle").loads((kosu / f"best_seed{seed}.pkl").read_bytes())
    model.set_state(state)
    return model, replace(veri, wd=None), veri.wd


def oneriler(kosu: str | Path, seed: int = 42, n: int = 1, gorev: str = "next_distinct") -> pl.DataFrame:
    """Modelin kendi top-20 dosyasından (sıcak havuz) müşteri başına ilk n öneri: cust_idx, rank, item_idx."""
    p = pl.read_parquet(Path(kosu) / f"predictions_top20_warm_seed{seed}.parquet")
    return (p.filter((pl.col("task") == gorev) & (pl.col("rank") <= n))
            .select(pl.col("cust_idx").cast(pl.Int64), "rank", pl.col("item_idx").cast(pl.Int64))
            .sort("cust_idx", "rank"))


# ---------------- anket malzemesi (v1.8 C-4b) ----------------
KOSULLAR = ("aciklamasiz", "atif", "atif_yol")


def _son_alim(train: pl.DataFrame, u: int) -> pl.DataFrame:
    return (train.filter(pl.col("cust_idx") == u).group_by("item_idx").agg(pl.col("date").max().alias("son"))
            .with_columns(pl.col("item_idx").cast(pl.Int64)).sort(["son", "item_idx"], descending=[True, False]))


def _madde(A: Aciklayici, veri, urunler: pl.DataFrame, u: int, i: int, gosterilen: int = 8) -> dict | None:
    """Uygunluk ölçütünü geçen (u, i) için madde; geçmezse None.
    Ölçüt (önceden yazılı): geçmişte ≥ 5 tekil ürün, en yüksek c_j'li ürünle önerinin yolu var (ortak özellik ya da
    birlikte alım), gösterilen bütün ürünlerin detail_desc'i dolu."""
    gecmis = _son_alim(veri.train, u)
    if gecmis.height < 5:
        return None
    at = A.atif(u, i)
    if at.height == 0:
        return None
    j = int(at["item_idx"][0])
    cumle = yol_cumlesi(veri.item_static, urunler, veri.train, i, j)
    if ":" not in cumle:                                                    # ortak özellik de birlikte alım da yok
        return None
    goster = gecmis["item_idx"].to_list()[:gosterilen]
    if j not in goster:
        goster = goster[:-1] + [j]
    dolu = urunler.filter(pl.col("item_idx").is_in(goster + [i]))["detail_desc"]
    if dolu.null_count() or (dolu.str.strip_chars() == "").any():
        return None
    pozitif = at.filter(pl.col("c") > 0).head(3)
    top = float(at.filter(pl.col("c") > 0)["c"].sum())
    return {"cust_idx": u, "oneri": {"item_idx": i, "kart": kart(urunler, i)},
            "gecmis": [{"item_idx": g, "kart": kart(urunler, g)} for g in goster],
            "atif": [{"item_idx": int(r["item_idx"]), "kart": kart(urunler, int(r["item_idx"])),
                      "pay": round(float(r["c"]) / top, 3)} for r in pozitif.iter_rows(named=True)],
            "yol_cumlesi": cumle, "dogru_cevap": j}


def anket_malzemesi(model, veri, urunler: pl.DataFrame, oneri: pl.DataFrame, n_madde: int = 15,
                    seed: int = 2026) -> dict:
    """Uygun val müşterilerinden sabit seed'le n_madde madde (elle seçim yok) ve 3 formluk Latin kare:
    form f'de madde t'nin koşulu KOSULLAR[(t + f) % 3]."""
    A = Aciklayici(model)
    rng = np.random.default_rng(seed)
    adaylar = oneri.filter(pl.col("rank") == 1)
    sira = rng.permutation(adaylar.height)
    maddeler, bakilan = [], 0
    for k in sira:
        u, i = int(adaylar["cust_idx"][int(k)]), int(adaylar["item_idx"][int(k)])
        bakilan += 1
        m = _madde(A, veri, urunler, u, i)
        if m is not None:
            m["madde"] = len(maddeler) + 1
            maddeler.append(m)
        if len(maddeler) == n_madde:
            break
    formlar = {f"F{f + 1}": [{"madde": t + 1, "kosul": KOSULLAR[(t + f) % 3]} for t in range(len(maddeler))]
               for f in range(3)}
    return {"model": type(model).__name__, "seed": seed, "olcut": "geçmiş ≥ 5 ürün; en yüksek atıflı ürünle yol var; "
            "gösterilen ürünlerin açıklaması dolu", "bakilan_musteri": bakilan, "maddeler": maddeler,
            "formlar": formlar}


def form_metni(malzeme: dict, form: str) -> str:
    """Bir formun katılımcıya gösterilecek metni (Google Form'a elle aktarılır)."""
    mad = {m["madde"]: m for m in malzeme["maddeler"]}
    satir = [f"# Form {form}", ""]
    for x in malzeme["formlar"][form]:
        m = mad[x["madde"]]
        satir += [f"## Madde {x['madde']}", "", "Bu müşterinin geçmişte aldığı ürünler:"]
        satir += [f"- ({k + 1}) {g['kart']}" for k, g in enumerate(m["gecmis"])]
        satir += ["", f"Önerilen ürün: **{m['oneri']['kart']}**", ""]
        if x["kosul"] in ("atif", "atif_yol"):
            satir.append("Bu öneri en çok şu geçmiş ürünlerden etkilendi: "
                         + "; ".join(f"{a['kart'].split(':')[0]} (%{round(100 * a['pay'])})" for a in m["atif"]))
        if x["kosul"] == "atif_yol":
            satir.append(m["yol_cumlesi"])
        satir += ["", "Anlaşılırlık / şeffaflık / güven / kabul: 1–5",
                  "Bu öneri hangi geçmiş ürün yüzünden yapıldı? (numarasını yazın)", ""]
    return "\n".join(satir)


def demo_verisi(model, veri, urunler: pl.DataFrame, oneri: pl.DataFrame, n_musteri: int = 30, n_oneri: int = 10,
                seed: int = 7) -> dict:
    """Demo (yalnızca sunumda; herkese açık yayın yok): müşteri başına geçmiş kartları ve ilk n_oneri öneri, her
    önerinin ilk 3 atfı ve yol cümlesi."""
    A = Aciklayici(model)
    rng = np.random.default_rng(seed)
    cs = np.unique(oneri["cust_idx"].to_numpy())
    cs = cs[rng.permutation(cs.size)][:n_musteri]
    out = []
    for u in cs:
        u = int(u)
        rec = oneri.filter((pl.col("cust_idx") == u) & (pl.col("rank") <= n_oneri))["item_idx"].to_list()
        gecmis = _son_alim(veri.train, u)["item_idx"].to_list()[:10]
        liste = []
        for i in rec:
            at = A.atif(u, int(i))
            j = int(at["item_idx"][0]) if at.height else None
            liste.append({"item_idx": int(i), "kart": kart(urunler, int(i)),
                          "atif": [{"item_idx": int(r["item_idx"]), "kart": kart(urunler, int(r["item_idx"])),
                                    "a": round(float(r["a"]), 4),
                                    "c": round(float(r["c"]), 5)} for r in at.head(3).iter_rows(named=True)],
                          "yol_cumlesi": None if j is None else yol_cumlesi(veri.item_static, urunler, veri.train,
                                                                              int(i), j)})
        out.append({"cust_idx": u, "gecmis": [{"item_idx": g, "kart": kart(urunler, g)} for g in gecmis],
                    "oneriler": liste})
    return {"model": type(model).__name__, "musteriler": out}


def secilen_kosu(kok: str | Path, model: str, sample_id: str = "hm-v1", seed: int = 42) -> Path:
    """Optuna tablosunda (tuning/{model}_optuna.csv) seçilen varyantın {sample_id} val koşu klasörü.
    Seçim yoksa ya da koşu bulunamazsa DUR (yanlış model açıklanmasın)."""
    kok = Path(kok)
    tablolar = sorted(kok.glob(f"**/tuning/{model}_optuna.csv"))
    if not tablolar:
        raise SystemExit(f"DUR: {model}_optuna.csv bulunamadı ({kok}); ayar/dogrula çıktısını Input olarak ekleyin")
    sec = pl.read_csv(tablolar[-1]).filter(pl.col("selected").cast(pl.Utf8).str.to_lowercase() == "true")
    if sec.height != 1:
        raise SystemExit(f"DUR: {tablolar[-1]} içinde tek bir seçilen varyant yok")
    v = sec["varyant"][0]
    bul = sorted(kok.glob(f"**/{sample_id}/{model}/val/{v}/params_seed{seed}.json"))
    if not bul:
        raise SystemExit(f"DUR: {sample_id}/{model}/val/{v} seed {seed} koşusu yok (dogrula ya da ana'nın ilk koşusu)")
    return bul[-1].parent
