"""Kayıtlı bir koşunun ağırlıklarına karışım katmanını uygular (yeniden eğitim YOK). DEGISIKLIKLER §21.

  sec    : yalnız val koşusunda. Sabit ızgarayı tarar, seçilen (beta, gamma, bicim, W) değerini JSON'a yazar.
  uygula : JSON'daki seçimi bir koşuya (val, cv1, cv2 ya da test) uygular; puanlama paketin puanlayıcısıyla (K18).

Örnek:
  python -m hm_model.karisim_kos sec    --paket hm-v1 --kosu <.../model/val/varyant> [--kosu <seed43 klasörü> ...]
  python -m hm_model.karisim_kos uygula --paket hm-v1 --kosu <.../model/cv1/varyant> --seed 42
  python -m hm_model.karisim_kos uygula --paket hm-v1-2019 --test-onay --secim-sha256 <commit edilen JSON'un sha256'sı> \
      --kosu <.../model/test/varyant> --seed 42 --kosu <aynı klasör> --seed 43 --kosu <aynı klasör> --seed 44

Model başına JSON: config/karisim_secim_{model}.json . Test penceresinden ÖNCE commit edilir.

Test kilidi (K6): (a) seçim JSON'u var, sha256'sı --secim-sha256 ile aynı, git deposundaysa izlenen ve değişmemiş;
(b) --test-onay; (c) o model ve test paketi için --cikti ve --onceki altında daha önce karışım sonucu yok.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import pickle
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from hm_model import gecmis_karisim as GK

# Ön kayıtlı ızgara (sonuç görülmeden sabit; §21). Değiştirmek yeni bir tarihli kayıt ister.
# W filtresi ızgarada yok: keşifte (tune val) genişletilmiş ızgarada hiçbir model W seçmedi.
BETA = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
GAMMA = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0]
BICIM = list(GK.BICIMLER)
WLER = [None]
NOKTALAR = [(0.0, "ikili")] + [(g, b) for b in BICIM for g in GAMMA]


SEEDLER = (42, 43, 44)      # optuna_ayar.SEEDLER ile aynı; test 3 seed koşar


def sha256(f: Path) -> str:
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def kod_uyusuyor_mu(prm: dict, modul) -> None:
    """Koşuyu üreten şablon, model ve bağımlı dosyalar bu kodla aynı olmalı; değilse ağırlık yanlış kodla yüklenir."""
    from hm_model import sablon as S

    kod = prm.get("code") or {}
    kok = Path(S.__file__).parent
    fark = []
    if kod.get("template_sha256") and kod["template_sha256"] != sha256(S.__file__):
        fark.append("sablon.py")
    mf = kod.get("model_file")
    if kod.get("model_sha256") and mf and (kok / mf).is_file() and kod["model_sha256"] != sha256(kok / mf):
        fark.append(mf)
    fark += [ad for ad, h in getattr(modul, "BAGIMLI", {}).items() if sha256(kok / ad) != h]
    if fark:
        raise SystemExit(f"DUR: koşu başka bir kod sürümüyle üretilmiş ({', '.join(fark)}). Repoyu güncelleyip "
                         "not defterini yeniden üretin ya da doğru koşu klasörünü verin.")


def paket_uyusuyor_mu(prm: dict, pkg: Path) -> None:
    """Koşu hangi paketle üretildiyse o paketle puanlanır (2019 ağırlığı 2020 paketiyle puanlanmasın)."""
    sid = json.loads((Path(pkg) / "config_hm_v1.json").read_text())["package"]["sample_id"]
    if prm.get("sample_id") != sid:
        raise SystemExit(f"DUR: koşu {prm.get('sample_id')} paketiyle üretilmiş, verilen paket {sid}.")


def git_temiz_mi(yol: Path) -> None:
    """Dosya bir git deposundaysa izlenen ve HEAD ile aynı olmalı. Depo dışında (Kaggle) yalnız sha256 denetlenir."""
    yol = Path(yol).resolve()

    def git(*a):
        return subprocess.run(["git", "-C", str(yol.parent), *a], capture_output=True, text=True)

    try:
        if git("rev-parse", "--is-inside-work-tree").returncode != 0:
            return
    except FileNotFoundError:
        return
    if git("ls-files", "--error-unmatch", yol.name).returncode != 0:
        raise SystemExit(f"DUR (K6): {yol} git'te izlenmiyor; önce commit edin.")
    if git("diff", "--quiet", "HEAD", "--", yol.name).returncode != 0:
        raise SystemExit(f"DUR (K6): {yol} commit edilen hâlinden farklı.")


def onceki_sonuc(dizinler, sample_id: str, model: str) -> list[Path]:
    return [f for d in dizinler for f in (Path(d) / sample_id / model / "test").glob("summary*.csv")]


def test_kilidi(*, yol: Path, test_onay: bool, secim_sha256: str | None, dizinler, sample_id: str, model: str,
                seeds, variant: str | None = None) -> str:
    """Test penceresinde uygulamadan ÖNCE. Bir koşul tutmazsa DUR. Dönüş: seçim JSON'unun sha256'sı."""
    if not test_onay:
        raise SystemExit("DUR (K6): test için --test-onay gerekir")
    if not Path(yol).is_file():
        raise SystemExit(f"DUR (K6): {yol} yok. Seçim testten önce yapılıp commit edilir.")
    h = sha256(yol)
    if not secim_sha256 or secim_sha256.lower() != h:
        raise SystemExit(f"DUR (K6): --secim-sha256 commit edilen JSON'un sha256'sı olmalı (bu dosya: {h}).")
    git_temiz_mi(yol)
    secim = json.loads(Path(yol).read_text())
    if secim.get("sample_id") != "hm-v1":
        raise SystemExit(f"DUR (§21): seçim hm-v1 val'de yapılmalı (JSON: {secim.get('sample_id')}).")
    if model != "modelsiz" and sorted(secim.get("seedler", [])) != list(SEEDLER):
        raise SystemExit(f"DUR (§21): seçim val seed 42/43/44 ile yapılmalı (JSON: {secim.get('seedler')}).")
    if model != "modelsiz" and sorted(seeds) != list(SEEDLER):
        raise SystemExit(f"DUR: test tek seferde seed 42, 43, 44 ile uygulanır (verilen: {sorted(seeds)}).")
    if model != "modelsiz" and secim.get("variant") != variant:
        raise SystemExit(f"DUR (§21): seçim {secim.get('variant')} ayarıyla yapılmış, test koşusu {variant}.")
    var = onceki_sonuc(dizinler, sample_id, model)
    if var:
        raise SystemExit(f"DUR (K6): {model} / {sample_id} için test karışım sonucu zaten var: {var[0]}. Test bir kez koşulur.")
    return h


def kosu_yukle(kosu: Path, paket: str, seed: int, test_onay: bool, device: str | None):
    """aciklama.modeli_yukle ile aynı yükleme; test penceresine yalnız test_onay ile izin verir."""
    import torch

    from hm_model import sablon as S
    from hm_model.aciklama import modul_adi

    prm = json.loads((kosu / f"params_seed{seed}.json").read_text())
    pkg = S.paket_bul(paket)
    paket_uyusuyor_mu(prm, pkg)
    re, tk, sp, cfg = S.puanlayici_yukle(pkg)
    veri = S.veri_yukle(pkg, prm["window"], sp, test_onay=test_onay)      # test_onay yoksa test'te DUR
    np.random.seed(seed)
    M = importlib.import_module(f"hm_model.{modul_adi(prm['model'])}")
    kod_uyusuyor_mu(prm, M)
    c = dict(prm["config"])
    if device:
        c["device"] = device
    model = M.model_kur(replace(veri, wd=None), c, seed)
    pt = kosu / f"best_seed{seed}.pt"
    state = torch.load(pt, map_location=getattr(model, "device", "cpu"), weights_only=False) if pt.exists() \
        else pickle.loads((kosu / f"best_seed{seed}.pkl").read_bytes())
    model.set_state(state)
    return model, replace(veri, wd=None), veri.wd, prm, (re, tk, sp, cfg)


def izgara(model, veri, wd, tk, re, betalar=BETA, wler=WLER, noktalar=NOKTALAR) -> pl.DataFrame:
    """next_distinct / sıcak havuz. Her satır bir (beta, W, gamma, bicim)."""
    rel = wd.relevant("next_distinct", "warm")
    cu = rel["cust_idx"].unique().sort().to_numpy()
    rows = []
    for (b, W), aday in GK.adaylar(model, veri, wd, tk, cu, betalar, wler).items():
        for g, bic in noktalar:
            per = re.metrics_fast(GK.sirala(aday, g, bic, re.tie_key_expr), rel)
            rows.append({"beta": b, "W": W or 0, "gamma": g, "bicim": bic if g > 0 else "-",
                         "ndcg10": float(per["ndcg@10"].mean())})
    return pl.DataFrame(rows)


def secim_yap(tablolar: list[pl.DataFrame]) -> dict:
    """Seed ortalaması en yüksek nokta. Eşitlikte: küçük gamma, küçük beta, W yok."""
    t = (pl.concat(tablolar).group_by("beta", "W", "gamma", "bicim").agg(pl.col("ndcg10").mean())
         .sort(["ndcg10", "gamma", "beta", "W", "bicim"], descending=[True, False, False, False, False]))
    r = t.row(0, named=True)
    return {"beta": r["beta"], "gamma": r["gamma"], "bicim": "ikili" if r["bicim"] == "-" else r["bicim"],
            "W": r["W"] or None, "val_ndcg10": r["ndcg10"], "n_seed": len(tablolar)}


def uygula(model, veri, wd, mods, secim: dict, cikti: Path, seed: int) -> pl.DataFrame:
    """Ham ve karışımlı sonucu aynı ağırlık, aynı cihaz, aynı müşteri kümesiyle tam puanlar."""
    from hm_model import sablon as S

    _re, tk, sp, cfg = mods
    out = []
    sarili = GK.GecmisKarisim(model, veri, beta=secim["beta"], gamma=secim["gamma"], bicim=secim["bicim"],
                              W=secim["W"])
    cikti.mkdir(parents=True, exist_ok=True)
    surumler = (("karisim", sarili),) if isinstance(model, GK.Modelsiz) else (("ham", model), ("karisim", sarili))
    for ad, m in surumler:
        res = S.tam_puanla(m, wd, tk, sp, cfg["data_version"], cfg["package"]["sample_id"])
        out.append(pl.concat([r["summary"] for r in res.values()])
                   .with_columns(pl.lit(ad).alias("surum"), pl.lit(seed).alias("seed")))
        if ad == "ham":
            pl.concat([r["per_user"] for r in res.values()]).write_parquet(cikti / f"per_user_metrics_ham_seed{seed}.parquet")
        if ad == "karisim":
            for pool, r in res.items():
                r["preds"].write_parquet(cikti / f"predictions_top20_{pool}_seed{seed}.parquet")
            pl.concat([r["per_user"] for r in res.values()]).write_parquet(cikti / f"per_user_metrics_seed{seed}.parquet")
    t = pl.concat(out)
    t.write_csv(cikti / f"summary_seed{seed}.csv")
    return t


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Geçmiş + güncellik karışımı (eğitimsiz)")
    p.add_argument("mod", choices=["sec", "uygula"])
    p.add_argument("--paket", required=True)
    p.add_argument("--kosu", type=Path, action="append", required=True)
    p.add_argument("--seed", type=int, action="append", help="her --kosu için bir tane; verilmezse 42")
    p.add_argument("--config", type=Path, default=Path("config"))
    p.add_argument("--cikti", type=Path, default=Path("karisim_sonuc"))
    p.add_argument("--onceki", type=Path, action="append", default=[],
                   help="test kilidi için önceki oturumların karisim_sonuc klasörleri")
    p.add_argument("--device", default=None)
    p.add_argument("--test-onay", action="store_true")
    p.add_argument("--secim-sha256", default=None, help="yalnız test: commit edilen seçim JSON'unun sha256'sı")
    p.add_argument("--modelsiz", action="store_true",
                   help="kontrol: model skoru yerine 0 (β·pop + γ·h). --kosu yalnız pencere ve paket için kullanılır")
    a = p.parse_args(argv)
    seeds = a.seed or [42] * len(a.kosu)
    if len(seeds) != len(a.kosu):
        raise SystemExit("DUR: --seed sayısı --kosu sayısına eşit olmalı")
    if a.modelsiz and a.mod == "uygula" and len(a.kosu) != 1:
        raise SystemExit("DUR: modelsiz uygulama deterministiktir; tek --kosu verin")
    prmler = [json.loads((k / f"params_seed{s}.json").read_text()) for k, s in zip(a.kosu, seeds)]
    for anahtar in ("model", "window", "sample_id", "variant"):
        if len({x.get(anahtar) for x in prmler}) != 1:
            raise SystemExit(f"DUR: verilen koşuların '{anahtar}' alanı aynı değil")
    pencere, sid = prmler[0]["window"], prmler[0]["sample_id"]
    ad = "modelsiz" if a.modelsiz else prmler[0]["model"]
    yol = a.config / f"karisim_secim_{ad}.json"

    if a.mod == "sec":
        if pencere != "val":
            raise SystemExit("DUR: seçim yalnız val koşusunda yapılır (K6, K36)")
        tablolar = []
        for kosu, seed in zip(a.kosu, seeds):
            model, veri, wd, prm, (re, tk, _sp, _c) = kosu_yukle(kosu, a.paket, seed, False, a.device)
            if a.modelsiz:
                model = GK.Modelsiz()
            t = izgara(model, veri, wd, tk, re)
            a.cikti.mkdir(parents=True, exist_ok=True)
            t.write_csv(a.cikti / f"izgara_{ad}_val_seed{seed}.csv")
            tablolar.append(t)
            if a.modelsiz:
                break
        secim = {**secim_yap(tablolar), "model": ad, "sample_id": sid, "variant": None if a.modelsiz else prmler[0].get("variant"),
                 "seedler": sorted(seeds[:len(tablolar)])}
        a.config.mkdir(parents=True, exist_ok=True)
        yol.write_text(json.dumps(secim, indent=2), newline="\n")        # sha256 her işletim sisteminde aynı
        print(ad, secim)
        print(f"{yol}  sha256 = {sha256(yol)}")
        return

    if not yol.exists():
        raise SystemExit(f"DUR: {yol} yok. Önce 'sec' koşun ve dosyayı commit edin.")
    test = pencere == "test"
    if test:
        if "smoke" in sid:
            raise SystemExit(f"DUR (v1.8 madde 2): {sid} testi karışımla koşulmaz.")
        h = test_kilidi(yol=yol, test_onay=a.test_onay, secim_sha256=a.secim_sha256,
                        dizinler=[a.cikti, *a.onceki], sample_id=sid, model=ad, seeds=seeds,
                        variant=prmler[0].get("variant"))
    else:
        h = sha256(yol)
    secim = json.loads(yol.read_text())
    hedef = a.cikti / sid / ad / pencere
    # Bütün seed'ler bitmeden sonuç klasörü oluşmaz: yarıda kesilen test koşusu "sonuç var" sayılmaz.
    yaz = hedef.with_name(hedef.name + ".yarim") if test else hedef
    if test and yaz.exists():
        shutil.rmtree(yaz)
    for kosu, seed in zip(a.kosu, seeds):
        model, veri, wd, prm, mods = kosu_yukle(kosu, a.paket, seed, test and a.test_onay, a.device)
        if a.modelsiz:
            model = GK.Modelsiz()
        t = uygula(model, veri, wd, mods, secim, yaz, seed)
        (yaz / f"karisim_kayit_seed{seed}.json").write_text(json.dumps(
            {"secim_dosyasi": yol.name, "secim_sha256": h, "secim": secim, "kosu": str(kosu),
             "kod": prm.get("code"), "pencere": pencere, "sample_id": sid}, indent=2))
        print(f"seçim sha256 = {h}")
        print(t.filter(pl.col("task") == "next_distinct").select("surum", "scope", "ndcg@10"))
    if test:
        if hedef.exists():
            shutil.rmtree(hedef)          # summary yok (kilit geçti): boş ya da artık klasör
        yaz.rename(hedef)


if __name__ == "__main__":
    main()
