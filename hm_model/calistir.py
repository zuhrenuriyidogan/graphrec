"""Yerel/komut satırı koşucusu: bir modelin varyantlarını ve seed'lerini sırayla şablondan (kos) geçirir.
Kaggle not defterleriyle aynı kod yolunu kullanır; yalnızca döngüyü kolaylaştırır.
İkinci turda (Optuna, Ekip kararları madde 10) ayar, Aşama 8 ve test `python -m hm_model.optuna_ayar` ile yapılır;
aşağıdaki 6 koşuluk tarama 1. bulgunun (ilk tur) yoludur. Tek koşu / duman testi için kullanılabilir.

Örnekler (repo kökünden):
  # Aşama 7: 6 ayar koşusu (baz, baz_tekrar, 4 varyant), hm-v1-tune / val / seed 42
  python -m hm_model.calistir --model als --paket ~/hm_data/packages/hm-v1-tune --sonuclar ~/hm_data/results
  python -m hm_model.calistir --model lightfm --kip hibrit --paket ~/hm_data/packages/hm-v1-tune --sonuclar ~/hm_data/results
  # Aşama 8: seçilen ayar, hm-v1 / val, 3 seed
  python -m hm_model.calistir --model lightgcn --varyant baz --seed 42 43 44 --paket ~/hm_data/packages/hm-v1 ...
Test penceresi bu betikten çalıştırılamaz (K6): test yalnızca not defterinde TEST_ONAY ve SABIT_EPOCH ile.
"""

from __future__ import annotations

import argparse
import importlib

from hm_model import sablon as S

COLD = {"als": "none", "lightgcn": "none", "lightfm_id": "none", "lightfm_hibrit": "S1", "mlp": "S1"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="hm_model altındaki modül: als | lightgcn | lightfm | mlp")
    ap.add_argument("--kip", default=None, help="lightfm için: hibrit | id")
    ap.add_argument("--paket", required=True)
    ap.add_argument("--pencere", default="val", choices=["cv1", "cv2", "val"])
    ap.add_argument("--varyant", nargs="*", default=None, help="boşsa VARYANTLAR'ın hepsi (K31: 6 koşu)")
    ap.add_argument("--seed", nargs="*", type=int, default=[42])
    ap.add_argument("--sonuclar", required=True)
    ap.add_argument("--sure-dk", type=int, default=None, help="varsayılan: tune 90, diğer 150 dk (K24)")
    a = ap.parse_args(argv)

    mod = importlib.import_module(f"hm_model.{a.model}")
    ad = a.model if a.kip is None else f"{a.model}_{a.kip}"
    ekstra = {} if a.kip is None else {"kip": a.kip}
    varyantlar = a.varyant or list(mod.VARYANTLAR)
    sure = a.sure_dk or (90 if "tune" in str(a.paket) else 150)
    for v in varyantlar:
        for s in a.seed:
            config = {**mod.BAZ, **mod.VARYANTLAR[v], **ekstra}
            S.kos(mod.model_kur, model_adi=ad, varyant=v, config=config, paket=a.paket, pencere=a.pencere,
                  seed=s, cikti=a.sonuclar, cold_support=COLD.get(ad, "none"), sure_butcesi=sure * 60)


if __name__ == "__main__":
    main()
