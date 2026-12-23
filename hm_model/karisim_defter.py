"""Karışımın tek komutluk sürücüsü (Kaggle not defteri bunu çağırır; yerelde de koşar).

Koşu klasörlerini girdi kökü altında kendisi bulur, seçilen varyantı tuning/{model}_optuna.csv'deki `selected`
satırından okur, sonra: sec (hm-v1 val seed 42/43/44 + modelsiz) -> uygula (val, cv1, cv2).

    python -m hm_model.karisim_defter --model lightfm_dikkat                       # Kaggle
    python -m hm_model.karisim_defter --model als --girdi ~/hm_data/results_optuna --paket hm-v1 \\
        --paketler ~/hm_data/packages --cikti .
    ... --test-paket hm-v1-2019 --test-onay --secim-sha256 <model> --modelsiz-sha256 <modelsiz>   # planlanan test günü
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from hm_model import karisim_kos as KK

KIPLI = {"lightfm": "hibrit", "lightfm_dikkat": "hibrit", "two_tower": "featid"}     # optuna_ayar.KIPLI
CV_SEEDLER = (42,)


def bul(girdi: Path, desen: str) -> list[Path]:
    return sorted(Path(girdi).glob(f"**/{desen}"))


def secilen_varyant(girdi: Path, ayar_adi: str) -> str:
    bulunan = {}
    for f in bul(girdi, f"tuning/{ayar_adi}_optuna.csv"):
        t = pl.read_csv(f).filter(pl.col("selected").cast(pl.Utf8).str.to_lowercase() == "true")
        if t.height == 1:
            bulunan[int(t["deneme"][0])] = f
    if len(bulunan) != 1:
        raise SystemExit(f"DUR: {ayar_adi}_optuna.csv'de tek bir `selected` deneme bulunamadı (bulunan: "
                         f"{ {k: str(v) for k, v in bulunan.items()} }). `dogrula` bitmiş çıktıyı ekleyin ya da --varyant verin.")
    return f"optuna_{next(iter(bulunan)):03d}"


def kosu_bul(girdi: Path, sample_id: str, ad: str, pencere: str, varyant: str, seed: int) -> Path:
    """Aynı koşu birkaç girdide olabilir; ağırlıkları birebir aynıysa biri alınır, değilse DUR."""
    adaylar = []
    for f in bul(girdi, f"{sample_id}/{ad}/{pencere}/{varyant}/params_seed{seed}.json"):
        d = f.parent
        w = [d / f"best_seed{seed}{u}" for u in (".pt", ".pkl")]
        w = [x for x in w if x.is_file()]
        if w:
            adaylar.append((KK.sha256(w[0]), d))
    if not adaylar:
        raise SystemExit(f"DUR: {sample_id}/{ad}/{pencere}/{varyant} seed {seed} (params + best_seed*) {girdi} altında yok")
    if len({h for h, _ in adaylar}) != 1:
        raise SystemExit(f"DUR: aynı koşunun farklı ağırlıkları var: {[str(d) for _, d in adaylar]}")
    return adaylar[0][1]


def paket_kimligi(paket: str) -> str:
    from hm_model import sablon as S

    return json.loads((S.paket_bul(paket) / "config_hm_v1.json").read_text())["package"]["sample_id"]


def _kosu_arg(dizinler, seedler):
    return [x for d, s in zip(dizinler, seedler) for x in ("--kosu", str(d), "--seed", str(s))]


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--kip", default=None)
    p.add_argument("--varyant", default=None, help="verilmezse tuning CSV'sinden okunur")
    p.add_argument("--girdi", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--paket", default="hm-v1-ana", help="yerelde hm-v1")
    p.add_argument("--paketler", default="", help="paket klasörlerinin üstü; Kaggle'da boş")
    p.add_argument("--cikti", type=Path, default=Path("/kaggle/working"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--test-paket", default=None, help="verilirse YALNIZ test adımı koşar (hm-v1-2019 ya da hm-v1-ana)")
    p.add_argument("--test-onay", action="store_true")
    p.add_argument("--secim-sha256", default=None)
    p.add_argument("--modelsiz-sha256", default=None)
    a = p.parse_args(argv)

    kip = a.kip or KIPLI.get(a.model)
    ad = a.model if kip is None else f"{a.model}_{kip}"
    ayar_adi = f"{a.model}_{KIPLI[a.model]}" if a.model in KIPLI else a.model
    varyant = a.varyant or secilen_varyant(a.girdi, ayar_adi)
    yol = lambda ad_: str(Path(a.paketler) / ad_) if a.paketler else ad_       # noqa: E731
    config, sonuc = a.cikti / "config", a.cikti / "karisim_sonuc"
    ortak = ["--config", str(config), "--cikti", str(sonuc), "--device", a.device]
    print(f"model = {ad}, seçilen varyant = {varyant}")

    if a.test_paket:
        sid = paket_kimligi(yol(a.test_paket))
        dirs = [kosu_bul(a.girdi, sid, ad, "test", varyant, s) for s in KK.SEEDLER]
        onceki = [d for d in bul(a.girdi, "karisim_sonuc") if d.is_dir()]
        config.mkdir(parents=True, exist_ok=True)
        for isim, h in ((ad, a.secim_sha256), ("modelsiz", a.modelsiz_sha256)):
            es = [f for f in [config / f"karisim_secim_{isim}.json", *bul(a.girdi, f"karisim_secim_{isim}.json")]
                  if f.is_file() and h and KK.sha256(f) == h.lower()]
            if not es:
                raise SystemExit(f"DUR (K6): sha256'sı verilenle aynı olan karisim_secim_{isim}.json bulunamadı")
            if es[0] != config / es[0].name:
                (config / es[0].name).write_bytes(es[0].read_bytes())
        ek = [x for d in onceki for x in ("--onceki", str(d))] + (["--test-onay"] if a.test_onay else [])
        modelsiz_var = KK.onceki_sonuc([sonuc, *onceki], sid, "modelsiz")
        # önce iki kilit birlikte denetlenir, sonra koşulur
        KK.test_kilidi(yol=config / f"karisim_secim_{ad}.json", test_onay=a.test_onay, secim_sha256=a.secim_sha256,
                       dizinler=[sonuc, *onceki], sample_id=sid, model=ad, seeds=KK.SEEDLER,
                       variant=varyant)
        KK.main(["uygula", "--paket", yol(a.test_paket), *_kosu_arg(dirs, KK.SEEDLER), *ortak, *ek,
                 "--secim-sha256", a.secim_sha256])
        if not modelsiz_var:
            KK.main(["uygula", "--paket", yol(a.test_paket), *_kosu_arg(dirs[:1], [42]), *ortak, *ek,
                     "--secim-sha256", a.modelsiz_sha256, "--modelsiz"])
    else:
        sid = paket_kimligi(yol(a.paket))
        val = [kosu_bul(a.girdi, sid, ad, "val", varyant, s) for s in KK.SEEDLER]
        cv = {w: [kosu_bul(a.girdi, sid, ad, w, varyant, s) for s in CV_SEEDLER] for w in ("cv1", "cv2")}
        temel = ["--paket", yol(a.paket), *ortak]       # eksik koşu varsa yukarıda, hiçbir şey koşmadan DUR
        KK.main(["sec", *temel, *_kosu_arg(val, KK.SEEDLER)])
        KK.main(["sec", *temel, *_kosu_arg(val[:1], [42]), "--modelsiz"])
        for dirs, seedler in ((val, KK.SEEDLER), (cv["cv1"], CV_SEEDLER), (cv["cv2"], CV_SEEDLER)):
            KK.main(["uygula", *temel, *_kosu_arg(dirs, seedler)])
            KK.main(["uygula", *temel, *_kosu_arg(dirs[:1], seedler[:1]), "--modelsiz"])

    if not a.test_paket:
        from hm_model import karisim_tablo as KT

        tun = [x for d in sorted({f.parent for f in bul(a.girdi, f"tuning/{ayar_adi}_optuna.csv")}) for x in ("--tuning", str(d))]
        try:          # tablo yalnız okur; hata verirse hesaplanan sonuçlar ve özet yine yazılır
            KT.main(["--sonuc", str(sonuc), "--paket", yol(a.paket), *tun, "--cikti", str(a.cikti / "karisim_tablo.csv")])
        except (SystemExit, Exception) as e:
            print(f"UYARI: karisim_tablo yazılamadı ({type(e).__name__}: {e}). Sonuç dosyaları etkilenmez.")

    ozet = []
    for f in bul(sonuc, "summary_seed*.csv"):
        parca = f.relative_to(sonuc).parts
        ozet.append(pl.read_csv(f).with_columns(pl.lit(parca[0]).alias("paket"), pl.lit(parca[1]).alias("model"),
                                                pl.lit(parca[2]).alias("pencere")))
    t = pl.concat(ozet, how="diagonal_relaxed")
    t.write_csv(a.cikti / "karisim_ozet.csv")
    with pl.Config(tbl_rows=100):
        print(t.filter((pl.col("task") == "next_distinct") & (pl.col("scope") == "T1"))
              .select("paket", "model", "pencere", "seed", "surum", "ndcg@10").sort("model", "pencere", "seed", "surum"))


if __name__ == "__main__":
    main()
