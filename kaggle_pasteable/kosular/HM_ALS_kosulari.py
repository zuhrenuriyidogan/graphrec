"""ALS -- Kaggle'da kullanılan koşu hücreleri (Aşama 7, 8, 9).

1. BULGU (İLK TUR) KAYDI: bu dosya ilk turun (K31 sabit tarama) nasıl koşulduğunu belgeler. İkinci turda
(Optuna, Ekip kararları madde 10) not defterinin Hücre 4'ü ya da `python -m hm_model.optuna_ayar` kullanılır.

Not defteri = `kaggle_pasteable/HM_ALS_kaggle.py` (Hücre 1 aynen) + aşağıdaki döngü hücreleri. Şablon ve model kodu
değişmez; döngüler not defterinin kendi `S.kos(...)` çağrısını varyant, seed ve pencere üzerinde tekrarlar.
CPU yeterli (hızlandırıcı gerekmez). Her oturum Save Version -> Save & Run All (Commit) ile kaydedilir.

Kullanılan kod sürümü: sablon.py 3f63a9e3..., als.py bf84f965... (AGENTS.md sha256 tablosu).
Sonuçlar ve yorum: sonuclar/ALS.md.
"""

# =====================================================================================================
# Ortak yardımcı (Hücre 1'den sonra): var olan koşuyu atlar
# =====================================================================================================
import time  # noqa: E402
from pathlib import Path  # noqa: E402

SID = {"hm-v1-tune": "hm-v1-tune", "hm-v1-ana": "hm-v1"}


def kos_pencere(paket, pencere, varyant, seed, sure_dk, test_onay=False):
    p = Path(f"/kaggle/working/results/{SID[paket]}/{MODEL_ADI}/{pencere}/{varyant}/params_seed{seed}.json")  # noqa: F821
    if p.exists():
        print(f"ATLA (var): {paket}/{pencere}/{varyant}/seed{seed}")
        return
    t = time.time()
    cfg = {**A.BAZ, **A.VARYANTLAR[varyant]}  # noqa: F821  (A, S, MODEL_ADI Hücre 1'den)
    S.kos(A.model_kur, model_adi=MODEL_ADI, varyant=varyant, config=cfg, paket=paket, pencere=pencere,  # noqa: F821
          seed=seed, cold_support="none", sure_butcesi=sure_dk * 60, test_onay=test_onay)
    print(f"   süre: {(time.time() - t) / 60:.1f} dk", flush=True)


# =====================================================================================================
# OTURUM 1 -- Aşama 7: ayar, hm-v1-tune (%10), val, seed 42, 6 koşu (K31, K32); Hücre 1'de PAKET = "hm-v1-tune"
# =====================================================================================================
for v in ["baz", "baz_tekrar", "tau14", "tau_yok", "f256", "alpha40"]:
    kos_pencere("hm-v1-tune", "val", v, 42, 90)

# =====================================================================================================
# OTURUM 2 -- K33 doğrulaması + Aşama 8: hm-v1-ana (%20); Hücre 1'de PAKET = "hm-v1-ana"
# Oturum 1'in results/hm-v1-tune klasörü Add Input ile (önceki not defterinin çıktısı) eklenip kopyalanır.
# =====================================================================================================
import glob  # noqa: E402
import importlib  # noqa: E402
import shutil  # noqa: E402

import polars as pl  # noqa: E402

hits = glob.glob("/kaggle/input/**/results/hm-v1-tune", recursive=True)
shutil.copytree(hits[0], "/kaggle/working/results/hm-v1-tune", dirs_exist_ok=True)

import hm_model.ayar_tablosu as T  # noqa: E402

importlib.reload(T)
df, _ = T.ayar_tablosu("/kaggle/working/results", MODEL_ADI)  # noqa: F821
asanlar = df.filter(pl.col("exceeded"))["variant"].to_list()
print("Eşiği aşanlar:", asanlar)                     # ALS: ['f256']
for v in ["baz"] + asanlar:                          # K33: baz ve aşan varyant(lar) 3 seed
    for s in (42, 43, 44):
        kos_pencere("hm-v1-ana", "val", v, s, 150)
T.yaz("/kaggle/working/results", MODEL_ADI, "/kaggle/working/tuning", None)  # noqa: F821
# Sonuç: f256 3 seed ortalamasında eşiği aşmadı (+0,00069 < 0,001) -> seçilen = "baz".

for pencere in ("cv1", "cv2"):                       # Aşama 8: seçilen ayar, 3 seed (K34)
    for s in (42, 43, 44):
        kos_pencere("hm-v1-ana", pencere, "baz", s, 150)

# =====================================================================================================
# OTURUM 3 -- Aşama 9: nihai test, hm-v1-ana, 3 seed (K36). Hücre 1'de PENCERE = "test", TEST_ONAY = True.
# ALS epoch'suz: SABIT_EPOCH gerekmez. Her seed BİR KEZ; sonuca bakıp hiçbir şey değiştirilmez.
# =====================================================================================================
for s in (42, 43, 44):
    kos_pencere("hm-v1-ana", "test", "baz", s, 150, test_onay=True)
