"""MLP -- koşu oturumları (Aşama 7, 8, 9). LightFM hibrit ve ALS'nin koşu hücreleriyle aynı protokol.

1. BULGU (İLK TUR) KAYDI: bu dosya ilk turun (K31 sabit tarama) nasıl koşulduğunu belgeler. İkinci turda
(Optuna, Ekip kararları madde 10) not defterinin Hücre 4'ü ya da `python -m hm_model.optuna_ayar` kullanılır.

MLP yerelde (RTX 4060, Windows) bu betikle koşulur; bütün MLP koşuları aynı makinede yapılır. Kaggle'da koşmak
isteyen için aynı döngüler `HM_MLP_kaggle.py` Hücre 1'den sonra kullanılabilir (paket adları hm-v1-tune /
hm-v1-ana, çıktı /kaggle/working/results). Şablon ve model kodu değişmez; betik yalnızca `S.kos(...)` çağrısını
varyant, seed ve pencere üzerinde tekrarlar ve var olan koşuyu atlar.

Kullanım (repo kökünden; Windows'ta PYTHONUTF8=1):
  python kaggle_pasteable/kosular/HM_MLP_kosulari.py --oturum 1
      Aşama 7: hm-v1-tune, val, seed 42, 6 koşu (K31, K32) + tuning/mlp_tuning.csv
  python kaggle_pasteable/kosular/HM_MLP_kosulari.py --oturum 2
      K33 (eşiği aşan varyant varsa hm-v1 val 3 seed, baz da) + Aşama 8: seçilen ayar, val/cv1/cv2 × 42/43/44 (K34);
      sonunda 9 en iyi epoch ve alt medyan (K35, Ekip kararları madde 8) yazdırılır.
  python kaggle_pasteable/kosular/HM_MLP_kosulari.py --oturum 3 --test-onay --sabit-epoch N
      Aşama 9: nihai test, 3 seed, her seed BİR KEZ (K36). Yalnızca N bu dosyaya (SABIT_EPOCH) yazılıp commit edildikten sonra
      (Ekip kararları madde 8; config_hm_v1.json'a yazmak da geçerli).

Kullanılan kod sürümü: sablon.py 3f63a9e3..., mlp.py e0257239... (AGENTS.md sha256 tablosu).
Sonuçlar ve yorum: sonuclar/MLP.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

import polars as pl  # noqa: E402

import hm_model.mlp as P  # noqa: E402  (CUDA'dan önce: deterministik cuBLAS ayarı)
from hm_model import ayar_tablosu as T  # noqa: E402
from hm_model import sablon as S  # noqa: E402

MODEL_ADI = "mlp"
COLD_SUPPORT = "S1"
TUNE_VARYANTLAR = ["baz", "baz_tekrar", "d128", "lr5e-3", "katman3", "dropout0.5"]
SEEDLER = (42, 43, 44)


def kos_pencere(a, paket: str, pencere: str, varyant: str, seed: int, sure_dk: int, **kw) -> None:
    """Bir koşu; sonuç klasöründe params_seed{seed}.json varsa atlar."""
    p = Path(a.sonuclar) / paket / MODEL_ADI / pencere / varyant / f"params_seed{seed}.json"
    if p.exists():
        print(f"ATLA (var): {paket}/{pencere}/{varyant}/seed{seed}", flush=True)
        return
    t = time.time()
    print(f"=== {paket}/{pencere}/{varyant}/seed{seed} ===", flush=True)
    cfg = {**P.BAZ, **P.VARYANTLAR[varyant]}
    S.kos(P.model_kur, model_adi=MODEL_ADI, varyant=varyant, config=cfg, paket=str(Path(a.paketler) / paket),
          pencere=pencere, seed=seed, cikti=a.sonuclar, cold_support=COLD_SUPPORT, sure_butcesi=sure_dk * 60, **kw)
    print(f"   süre: {(time.time() - t) / 60:.1f} dk", flush=True)


def secilen_ayar(a) -> str:
    f = Path(a.tuning) / f"{MODEL_ADI}_tuning.csv"
    sec = pl.read_csv(f).filter(pl.col("selected"))["variant"].to_list()
    if len(sec) != 1:
        raise SystemExit(f"DUR: {f} içinde tek seçilen ayar yok (oturum 2 bitmeli)")
    return sec[0]


def oturum1(a) -> None:
    for v in TUNE_VARYANTLAR:
        kos_pencere(a, "hm-v1-tune", "val", v, 42, 90)                  # K24: ayar koşusu 90 dk
    T.yaz(a.sonuclar, MODEL_ADI, a.tuning, None)


def oturum2(a) -> None:
    df, _ = T.ayar_tablosu(a.sonuclar, MODEL_ADI)
    asanlar = df.filter(pl.col("exceeded"))["variant"].to_list()
    print("Eşiği aşanlar:", asanlar, flush=True)
    for v in ((["baz"] + asanlar) if asanlar else []):                   # K33: baz ve aşan varyant(lar) 3 seed
        for s in SEEDLER:
            kos_pencere(a, "hm-v1", "val", v, s, 150)
    T.yaz(a.sonuclar, MODEL_ADI, a.tuning, a.secim)
    secilen = secilen_ayar(a)
    print("Seçilen ayar:", secilen, flush=True)
    for pencere in ("val", "cv1", "cv2"):                               # Aşama 8 (K34), 3 seed
        for s in SEEDLER:
            kos_pencere(a, "hm-v1", pencere, secilen, s, 150)
    e = []
    for pencere in ("cv1", "cv2", "val"):
        for s in SEEDLER:
            p = Path(a.sonuclar) / "hm-v1" / MODEL_ADI / pencere / secilen / f"params_seed{s}.json"
            b = json.loads(p.read_text(encoding="utf-8"))["best_epoch"]
            print(f"  {pencere} seed{s}: en iyi epoch {b}")
            e.append(b)
    print(f"K35 (madde 8): e = {sorted(e)} -> sabit_epoch = {sorted(e)[(len(e) - 1) // 2]} "
          f"(bu dosyaya yazılıp commit edilmeden test koşulmaz, madde 8)", flush=True)


# Sabit epoch (K35, Ekip kararları madde 8): cv1, cv2, val'in 3'er seed'lik en iyi epoch'larının HEPSİ (9 değer),
# sabit_epoch = sorted(e)[(len(e) - 1) // 2]  (alt medyan). Oturum 2 çıktısı (hm-v1, baz, sablon 3f63a9e3, mlp e0257239):
#   val 42/43/44: 12, 6, 17   cv1 42/43/44: 20, 24, 12   cv2 42/43/44: 21, 25, 33
# MLP: e = [6, 12, 12, 17, 20, 21, 24, 25, 33] -> SABIT_EPOCH = 20.
# Bu sayı test hücresinden ÖNCE bu dosyaya yazılıp git'e gönderildi; testten sonra değiştirilmez.
SABIT_EPOCH = 20


def oturum3(a) -> None:
    if not a.test_onay or a.sabit_epoch is None:
        raise SystemExit("DUR (K6, K35, K36): test için --test-onay ve --sabit-epoch gerekir")
    if a.sabit_epoch != SABIT_EPOCH:
        raise SystemExit(f"DUR (K35): --sabit-epoch {a.sabit_epoch}, kayıtlı SABIT_EPOCH {SABIT_EPOCH} ile aynı değil")
    secilen = secilen_ayar(a)
    for s in SEEDLER:
        kos_pencere(a, "hm-v1", "test", secilen, s, 150, test_onay=True, sabit_epoch=a.sabit_epoch)


def main(argv=None) -> None:
    ev = Path.home() / "hm_data"
    ap = argparse.ArgumentParser()
    ap.add_argument("--oturum", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--paketler", default=str(ev / "packages"), help="hm-v1-tune ve hm-v1 klasörlerinin üstü")
    ap.add_argument("--sonuclar", default=str(ev / "results"))
    ap.add_argument("--tuning", default=str(ev / "results" / "tuning"))
    ap.add_argument("--secim", default=None, help="K33: birden çok varyant doğrulanırsa en ucuzu (yargı kararı)")
    ap.add_argument("--test-onay", action="store_true")
    ap.add_argument("--sabit-epoch", type=int, default=None)
    a = ap.parse_args(argv)
    {1: oturum1, 2: oturum2, 3: oturum3}[a.oturum](a)


if __name__ == "__main__":
    main()
