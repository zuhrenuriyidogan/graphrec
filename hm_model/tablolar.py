"""Sonuç tabloları (v1.8 madde 5; K37): seed ortalaması, eşlenik kullanıcı-küme bootstrap, Holm.

- Esas değer seed ORTALAMASIDIR: her müşterinin metriği, modelin bütün seed'lerinde ortalanır; tek seed bulgu değildir.
- K37: kullanıcı-küme, eşlenik (aynı yeniden örneklenmiş müşteri kümesi bütün modellere), 2000 tekrar, yüzdelik %95,
  seed 0. Fark aralıkları birincildir; iki yönlü p_boot = min(1, 2·min(#{d ≤ 0}+1, #{d ≥ 0}+1) / (B+1)) ikincildir
  (taban 2/2001 ≈ 0,001).
- Holm düzeltmesi yalnızca ÖNCEDEN YAZILAN onaylayıcı ailede: her model − R4, LightGCN-dikkat − ALS,
  GraphSAGE-dikkat − ALS (+ graf karşılaştırması ayrı tabloda). Diğerleri "keşif".
- Referanslar R1–R4 paketin kendi puanlayıcısıyla (K18) burada hesaplanır (2019 paketinde paket üretiminde
  hesaplanmaz); W, paketin config'indeki `refs.R2_W`.
Ana metrik: next_distinct, T1 (sıcak havuz), NDCG@10.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import polars as pl

GOREV, KAPSAM, METRIK = "next_distinct", "T1", "ndcg@10"
B, BOOT_SEED = 2000, 0
REFERANSLAR = ("R1", "R2", "R3", "R4")


def secilen_varyant(kok: str | Path, model: str) -> str:
    """tuning/{model}_optuna.csv'deki seçilen varyant. Kipli modelin öbür kipi (lightfm_dikkat_id,
    two_tower_feat) ilk kipin seçimini kullanır (Ekip kararları madde 6)."""
    from hm_model.optuna_ayar import KIPLI
    adlar = [model]
    for mod, ilk in KIPLI.items():
        if model.startswith(mod + "_"):
            adlar.append(f"{mod}_{ilk}")
    for ad in adlar:
        t = sorted(Path(kok).glob(f"**/tuning/{ad}_optuna.csv"))
        if t:
            s = pl.read_csv(t[-1]).filter(pl.col("selected").cast(pl.Utf8).str.to_lowercase() == "true")
            if s.height == 1:
                return s["varyant"][0]
    raise SystemExit(f"DUR: {model} için seçilen varyant bulunamadı")


def _smoke_2019_koruma(ad: str, pencere: str) -> None:
    """smoke-2019 gerçek 2019 test haftasıdır: test sonucu ya da referansı yalnızca gizli doğrulama turunda
    (HM_GIZLI_2019=1, çıktı açılmadan silinir) okunur; başka her yerde DUR."""
    ad = Path(str(ad)).name
    if pencere == "test" and "smoke" in ad and "2019" in ad and os.environ.get("HM_GIZLI_2019") != "1":
        raise SystemExit(f"DUR (v1.8 madde 2): {ad} gerçek 2019 test haftasıdır; tablosu yalnızca gizli doğrulama "
                         "turunda koşulur.")


def model_kullanici(kok: str | Path, sample_id: str, model: str, pencere: str, varyant: str,
                    gorev: str = GOREV, kapsam: str = KAPSAM, metrik: str = METRIK) -> tuple[pl.DataFrame, list[int]]:
    """Müşteri başına seed ortalaması: (cust_idx, deger), seed listesi. Seed'lerin müşteri kümeleri aynı olmalı."""
    _smoke_2019_koruma(sample_id, pencere)
    dosyalar = sorted(Path(kok).glob(f"**/{sample_id}/{model}/{pencere}/{varyant}/per_user_metrics_seed*.parquet"))
    if not dosyalar:
        raise SystemExit(f"DUR: {sample_id}/{model}/{pencere}/{varyant} koşusu yok")
    tek = {}
    for f in dosyalar:                                                     # aynı dosya iki girdide olabilir
        tek.setdefault(f.name, f)
    parcalar, seedler = [], []
    for ad, f in sorted(tek.items()):
        s = int(ad.split("seed")[1].split(".")[0])
        p = pl.read_parquet(f).filter((pl.col("task") == gorev) & (pl.col("scope") == kapsam))
        parcalar.append(p.select(pl.col("cust_idx").cast(pl.Int64), pl.col(metrik).alias(f"s{s}")))
        seedler.append(s)
    df = parcalar[0]
    for p in parcalar[1:]:
        n = df.height
        df = df.join(p, on="cust_idx", how="inner")
        assert df.height == n == p.height, "DUR: seed'lerin müşteri kümeleri farklı"
    from hm_model.optuna_ayar import CV_SEEDLER, SEEDLER
    beklenen = sorted(CV_SEEDLER if pencere.startswith("cv") else SEEDLER)
    if sorted(seedler) != beklenen:                                        # eksik seed sessizce ortalanmaz
        raise SystemExit(f"DUR: {sample_id}/{model}/{pencere}/{varyant} seed'leri {sorted(seedler)}, beklenen {beklenen}")
    kol = [f"s{s}" for s in seedler]
    return df.select("cust_idx", pl.mean_horizontal(kol).alias("deger")).sort("cust_idx"), seedler


def referans_kullanici(paket: str, pencere: str, gorev: str = GOREV, kapsam: str = KAPSAM,
                       metrik: str = METRIK) -> dict[str, pl.DataFrame]:
    """R1–R4'ün müşteri başı metriği, paketin kendi puanlayıcısıyla (sıcak havuz)."""
    from hm_model import sablon as S
    pkg = S.paket_bul(paket)
    _smoke_2019_koruma(pkg.name, pencere)
    _re, _tk, sp, cfg = S.puanlayici_yukle(pkg)
    from hm_pipeline import refs
    w = int(cfg["refs"]["R2_W"])
    wd = sp.WindowData(str(pkg), pencere)
    man = wd.expected_manifest("warm", cfg["data_version"], cfg["package"]["sample_id"])
    out = {}
    for r in REFERANSLAR:
        _sum, per = sp.score_predictions(refs.ref_predictions(wd, r, w, "warm"), wd, "warm", dict(man), man)
        out[r] = (per.filter((pl.col("task") == gorev) & (pl.col("scope") == kapsam))
                  .select(pl.col("cust_idx").cast(pl.Int64), pl.col(metrik).alias("deger")).sort("cust_idx"))
    return out


def eslenik_bootstrap(tablo: dict[str, pl.DataFrame], ciftler: list[tuple[str, str]], b: int = B,
                      seed: int = BOOT_SEED) -> pl.DataFrame:
    """K37. tablo: ad -> (cust_idx, deger). Bütün tablolar aynı müşteri kümesinde olmalı (yoksa DUR)."""
    adlar = list(tablo)
    taban = tablo[adlar[0]]["cust_idx"]
    for a in adlar[1:]:
        if not tablo[a]["cust_idx"].equals(taban):
            raise SystemExit(f"DUR: {a} ile {adlar[0]} farklı müşteri kümesinde puanlanmış (K37 eşlenik değil)")
    X = {a: tablo[a]["deger"].to_numpy() for a in adlar}
    n = taban.len()
    idx = np.random.default_rng(seed).integers(0, n, size=(b, n))
    satir = []
    for a, r in ciftler:
        d = X[a] - X[r]
        bs = d[idx].mean(1)
        p = min(1.0, 2 * min((bs <= 0).sum() + 1, (bs >= 0).sum() + 1) / (b + 1))
        satir.append({"karsilastirma": f"{a} − {r}", "a": a, "b": r, "n": n, "a_ort": float(X[a].mean()),
                      "b_ort": float(X[r].mean()), "fark": float(d.mean()),
                      "ci_alt": float(np.percentile(bs, 2.5)), "ci_ust": float(np.percentile(bs, 97.5)), "p_boot": p})
    return pl.DataFrame(satir)


def holm(p: list[float]) -> list[float]:
    """Holm–Bonferroni düzeltilmiş p değerleri (monoton, ≤ 1)."""
    p = np.asarray(p, dtype=float)
    m = p.size
    o = np.argsort(p, kind="stable")
    adj = np.empty(m)
    acc = 0.0
    for k, j in enumerate(o):
        acc = max(acc, (m - k) * p[j])
        adj[j] = min(1.0, acc)
    return adj.tolist()


def onaylayici_aile(modeller: list[str]) -> list[tuple[str, str]]:
    """Önceden yazılı aile (v1.8 madde 5): her model − R4; LightGCN-dikkat − ALS; GraphSAGE-dikkat − ALS."""
    aile = [(m, "R4") for m in modeller]
    for g in ("lightgcn_dikkat", "graphsage_dikkat"):
        if g in modeller and "als" in modeller:
            aile.append((g, "als"))
    return aile


def graf_karsilastirmasi(kok: str | Path, model: str = "lightgcn_dikkat", sample_id: str = "hm-v1-tune") -> pl.DataFrame:
    """v1.8 madde 4: zamansal − standart graf (tune val, seed ortalaması, eşlenik bootstrap). Onaylayıcı ailenin üyesi."""
    t = {g: model_kullanici(kok, sample_id, model, "val", f"graf_{g}")[0] for g in ("zamansal", "standart")}
    return eslenik_bootstrap(t, [("zamansal", "standart")]).with_columns(
        pl.lit(f"{model} graf: zamansal − standart ({sample_id} val)").alias("karsilastirma"))


def sonuc_tablosu(tablo: dict[str, pl.DataFrame], modeller: list[str], ek: pl.DataFrame | None = None) -> pl.DataFrame:
    """Onaylayıcı aile (Holm'lu; `ek` = graf karşılaştırması gibi aileye önceden yazılmış ayrı satırlar) + keşif
    (bütün model çiftleri ve her model − R1..R3; Holm yok)."""
    aile = onaylayici_aile(modeller)
    on = eslenik_bootstrap(tablo, aile)
    if ek is not None and ek.height:
        on = pl.concat([on, ek.select(on.columns)])
    on = on.with_columns(pl.Series("p_holm", holm(on["p_boot"].to_list())), pl.lit("onaylayici").alias("tur"))
    kesif = [(a, b) for k, a in enumerate(modeller) for b in modeller[k + 1:] if (a, b) not in aile]
    kesif += [(m, r) for m in modeller for r in ("R1", "R2", "R3")]
    ke = eslenik_bootstrap(tablo, kesif).with_columns(pl.lit(None, dtype=pl.Float64).alias("p_holm"),
                                                       pl.lit("kesif").alias("tur"))
    return pl.concat([on, ke])


def kod_tutarliligi(kok: str | Path, modeller: list[str]) -> dict:
    """Bütün koşular aynı koddan mı? Kökün altındaki her `{model}/{pencere}/{varyant}/params_seed*.json`'un
    `code` alanı okunur: şablon sha256'sı bütün modellerde tek, model dosyası sha256'sı her modelde tek olmalı;
    değilse DUR (ör. bir hesap eski not defteri sürümüyle sıfırdan başlamış). Devam korumasındaki sha denetimi
    yalnızca atlanan koşularda çalıştığı için bu denetim tablolardan önce bir kez yapılır. Hiç koşu yoksa,
    MODELLER'deki bir modelin hiç koşusu yoksa ya da bir koşuda `code`, `template_sha256` veya `model_sha256`
    eksikse de DUR (eksik sha "tek sürüm" sayılıp denetimi sessizce geçmesin).
    Dönüş: {"template_sha256": ..., "model_sha256": {model: ...}, "n_kosu": ...}."""
    sablon: dict[str, list[str]] = {}
    model: dict[str, dict[str, list[str]]] = {m: {} for m in modeller}
    kosu_sayisi = {m: 0 for m in modeller}
    eksik: list[str] = []
    n = 0
    for f in sorted(Path(kok).rglob("params_seed*.json")):
        m = f.parent.parent.parent.name
        if m not in model:
            continue
        kod = json.loads(f.read_text(encoding="utf-8")).get("code") or {}
        n += 1
        kosu_sayisi[m] += 1
        if not (kod.get("template_sha256") and kod.get("model_sha256")):
            eksik.append(str(f))
            continue
        sablon.setdefault(str(kod["template_sha256"]), []).append(str(f))
        model[m].setdefault(kod["model_sha256"], []).append(str(f))
    if n == 0:
        raise SystemExit(f"DUR: {kok} altında MODELLER'deki modellerin hiç koşusu (params_seed*.json) yok: {modeller}")
    hatalar = []
    kosusuz = [m for m, k in kosu_sayisi.items() if k == 0]
    if kosusuz:
        hatalar.append(f"koşusu olmayan model(ler): {kosusuz} (klasör adı MODELLER'le eşleşmiyor ya da koşu yok)")
    if eksik:
        hatalar.append(f"code / template_sha256 / model_sha256 alanı eksik {len(eksik)} koşu, ör. {eksik[0]}")
    if len(sablon) > 1:
        hatalar.append("şablon sha256 birden çok: " + "; ".join(f"{k[:12]} ({len(v)} koşu, ör. {v[0]})"
                                                              for k, v in sablon.items()))
    for m, d in model.items():
        if len(d) > 1:
            hatalar.append(f"{m} model sha256 birden çok: " + "; ".join(f"{k[:12]} ({len(v)} koşu, ör. {v[0]})"
                                                                     for k, v in d.items()))
    if hatalar:
        raise SystemExit("DUR: koşular farklı ya da belirsiz kod sürümlerinden geliyor; bunlar yeniden koşulur.\n"
                         + "\n".join(hatalar))
    return {"template_sha256": next(iter(sablon), None), "n_kosu": n,
            "model_sha256": {m: next(iter(d), None) for m, d in model.items()}}


def kosu_ozeti(kok: str | Path, sample_id: str, model: str, pencere: str, varyant: str) -> dict:
    """params'tan: seed'ler, sabit/en iyi epoch, süre, GPU (tablo dipnotu için)."""
    ps = sorted(Path(kok).glob(f"**/{sample_id}/{model}/{pencere}/{varyant}/params_seed*.json"))
    rows = [json.loads(p.read_text()) for p in ps]
    return {"model": model, "varyant": varyant, "seedler": sorted({r["seed"] for r in rows}),
            "epoch": sorted({r["best_epoch"] for r in rows}), "gpu": sorted({str(r.get("gpu")) for r in rows}),
            "sure_sn_ort": float(np.mean([r["train_seconds"] for r in rows])) if rows else None}
