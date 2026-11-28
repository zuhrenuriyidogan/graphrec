"""LightFM hibrit -- Kaggle'da kullanılan koşu hücreleri (Aşama 7, 8, 9).

1. BULGU (İLK TUR) KAYDI: bu dosya ilk turun (K31 sabit tarama) nasıl koşulduğunu belgeler. İkinci turda
(Optuna, Ekip kararları madde 10) not defterinin Hücre 4'ü ya da `python -m hm_model.optuna_ayar` kullanılır.

Not defteri = `kaggle_pasteable/HM_LightFM_kaggle.py` (üç hücre, `# %%` satırlarından bölünür) + aşağıdaki
değişiklikler. Şablon ve model kodu değişmez; yalnızca Hücre 1'in başındaki ayarlar ve Hücre 2'nin içi
değişir (Hücre 2, not defterinin kendi `S.kos(...)` çağrısının döngüye alınmış hâlidir). Hücre 3 yalnızca
Oturum 1'de açılır.

Kurulum: Settings -> Accelerator -> GPU T4 x1; Add Input -> `hm-v1-tune` ve `hm-v1-ana`
(kaggle.com/datasets/zhrenurydoan/<ad>; paylaşılmış private Dataset'ler aramada çıkmaz, adresle açılır).
Her oturum Save Version -> Save & Run All (Commit) ile arka planda koşar; sonuçlar sürümün Output'unda kalır.

Kullanılan kod sürümü: sablon.py 3f63a9e3..., lightfm.py 50e6109f... (AGENTS.md sha256 tablosu).
Sonuçlar ve yorum: sonuclar/LIGHTFM_HIBRIT.md.

LightFM id kipi için aynı hücreler `KIP = "id"` ile kullanılır (Oturum 1 yok: seçilen ayar hibritten gelir).
Bu dosya not defterine bütün olarak yapıştırılmaz; her oturumun bölümü ilgili hücreye konur.
"""

# =====================================================================================================
# OTURUM 1 -- Aşama 7: ayar taraması, hm-v1-tune (%10), val, seed 42, 6 koşu (K31, K32)
# =====================================================================================================

# --- Hücre 1'in başındaki ayarlar ---
PAKET = "hm-v1-tune"
PENCERE = "val"
KIP = "hibrit"
VARYANT = "baz"
SEED = 42
TEST_ONAY = False
SABIT_EPOCH = None
SURE_BUTCESI_DK = 90          # K24: ayar koşusu başına 90 dk

# --- Hücre 2 (içi silinir, yerine) ---
import torch  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("cihaz:", DEV)
for v in ["baz", "baz_tekrar", "d128", "lr5e-3", "id_drop0.5", "l2_1e-5"]:
    cfg = {**F.BAZ, **F.VARYANTLAR[v], "kip": KIP}  # noqa: F821  (F, S, pl, model_kur Hücre 1'den)
    s = S.kos(model_kur, model_adi=MODEL_ADI, varyant=v, config=cfg, paket=PAKET, pencere=PENCERE,  # noqa: F821
              seed=42, cold_support=COLD_SUPPORT, sure_butcesi=90 * 60, device=DEV)  # noqa: F821
    print(v, pl.read_csv(s["out"] / "summary_seed42.csv"))  # noqa: F821

# --- Hücre 3 ---
AYAR_TABLOSU = True
#   ... (not defterindeki T.yaz(...) çağrısının altına:)
#   print(pl.read_csv("/kaggle/working/tuning/lightfm_hibrit_tuning.csv"))
# Sonuç: hiçbir varyant eşiği (0,001) aşmadı -> seçilen = "baz"; K33 doğrulaması gerekmedi.

# =====================================================================================================
# OTURUM 2 -- Aşama 8: hm-v1-ana (%20), seçilen ayar, val + cv1 + cv2, seed 42/43/44 (9 koşu, K34)
# =====================================================================================================

# --- Hücre 1'in başındaki ayarlar ---
PAKET = "hm-v1-ana"
PENCERE = "val"
KIP = "hibrit"
VARYANT = "baz"
SEED = 42
TEST_ONAY = False
SABIT_EPOCH = None
SURE_BUTCESI_DK = 150         # K24: seed başına 150 dk

# --- Hücre 2 (içi silinir, yerine) ---
import glob  # noqa: E402
import json  # noqa: E402

import torch  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("cihaz:", DEV)
SECILEN = "baz"
ISLER = [(p, s) for p in ("val", "cv1", "cv2") for s in (42, 43, 44)]
for pencere, seed in ISLER:
    cfg = {**F.BAZ, **F.VARYANTLAR[SECILEN], "kip": KIP}  # noqa: F821
    s = S.kos(model_kur, model_adi=MODEL_ADI, varyant=SECILEN, config=cfg, paket=PAKET, pencere=pencere,  # noqa: F821
              seed=seed, cold_support=COLD_SUPPORT, sure_butcesi=150 * 60, device=DEV)  # noqa: F821
    print(pencere, seed, pl.read_csv(s["out"] / f"summary_seed{seed}.csv").head(1))  # noqa: F821

# sabit epoch için (K35): her pencere ve seed'in en iyi epoch'u
for p in sorted(glob.glob(f"/kaggle/working/results/hm-v1/{MODEL_ADI}/*/{SECILEN}/params_seed*.json")):  # noqa: F821
    print(p.split("/")[-4], p.split("/")[-1], json.load(open(p))["best_epoch"])

# --- Hücre 3 ---
AYAR_TABLOSU = False

# Sabit epoch (K35): cv1, cv2, val'in 3'er seed'lik en iyi epoch'larının HEPSİ (9 değer) alınır,
# sabit_epoch = sorted(e)[(len(e) - 1) // 2]  (alt medyan).
# LightFM hibrit: e = [1, 2, 2, 4, 5, 6, 7, 9, 12] -> SABIT_EPOCH = 5.
# Oturum 3'ten ÖNCE (K35): 9 değer ve SABIT_EPOCH Kişi 1'e verilir, config_hm_v1.json'a yazılır;
# test ancak bundan sonra koşulur (AGENTS.md "Ekip kararları" madde 8).

# =====================================================================================================
# OTURUM 3 -- Aşama 9: nihai test, hm-v1-ana, test penceresi, sabit epoch, seed 42/43/44 (K36)
# Her seed BİR KEZ koşulur; sonuca bakıp hiçbir şey değiştirilmez.
# =====================================================================================================

# --- Hücre 1'in başındaki ayarlar ---
PAKET = "hm-v1-ana"
PENCERE = "test"
KIP = "hibrit"
VARYANT = "baz"
SEED = 42
TEST_ONAY = True
SABIT_EPOCH = 5
SURE_BUTCESI_DK = 150

# --- Hücre 2 (içi silinir, yerine) ---
import torch  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("cihaz:", DEV)
SECILEN = "baz"
for seed in (42, 43, 44):
    cfg = {**F.BAZ, **F.VARYANTLAR[SECILEN], "kip": KIP}  # noqa: F821
    s = S.kos(model_kur, model_adi=MODEL_ADI, varyant=SECILEN, config=cfg, paket=PAKET, pencere="test",  # noqa: F821
              seed=seed, cold_support=COLD_SUPPORT, sure_butcesi=150 * 60, test_onay=True,  # noqa: F821
              sabit_epoch=SABIT_EPOCH, device=DEV)
    print("test", seed, pl.read_csv(s["out"] / f"summary_seed{seed}.csv").head(1))  # noqa: F821

# --- Hücre 3 ---
AYAR_TABLOSU = False
