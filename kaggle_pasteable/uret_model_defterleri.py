"""hm_model/*.py değişince Kaggle model not defterlerini yeniden üretir (şablon ve model kodu gömülü).

Kullanım (repo kökünden):  python kaggle_pasteable/uret_model_defterleri.py .
Model not defterlerine Hücre 3 (Optuna ile ayar, Ekip kararları madde 10) eklenir; optuna_ayar.py gömülür.
Eski sabit tarama dosyaları eski_dosyalar/ altındadır; bu üretici onları kullanmaz.
Üretir: HM_Model_Sablonu_kaggle.py, HM_LightGCN_kaggle.py, HM_ALS_kaggle.py, HM_LightFM_kaggle.py, HM_MLP_kaggle.py,
        HM_LightFM_zaman_kaggle.py, HM_MLP_zaman_kaggle.py, HM_LightGCN_zaman_kaggle.py (madde 11; τ + mevsim),
        HM_SASRec_kaggle.py, HM_BERT4Rec_kaggle.py, HM_SRGNN_kaggle.py, HM_GraphSAGE_kaggle.py, HM_TwoTower_kaggle.py
        (yeni modeller; K56 f-g)
"""
import sys
R=sys.argv[1]
sablon=open(f"{R}/hm_model/sablon.py", encoding="utf-8").read()
optuna_kod=open(f"{R}/hm_model/optuna_ayar.py", encoding="utf-8").read()
lgcn=open(f"{R}/hm_model/lightgcn.py", encoding="utf-8").read()

def optuna_hucre(modul, kip_ifadesi="None"):
    return f'''

# %% [Hücre 3 (Ekip kararları madde 10): Optuna ile ayar -> K33 doğrulaması -> Aşama 8 -> test]
# Sırayla bir adım seçip Save & Run All (Commit). Her adım bir önceki adımın sonuç klasörünü ister: önceki sürümün
# çıktısını Add Input ile ekleyin; aşağıdaki döngü onu /kaggle/working/results altına kopyalar (Optuna
# çalışması da {{sonuclar}}/optuna/*.db içinde, kaldığı yerden sürer). Paketler: hm-v1-tune ve hm-v1-ana.
OPTUNA_ADIM = None           # "ayar" | "dogrula" | "ana" | "test"
OPTUNA_SABIT_EPOCH = None    # yalnızca "test" (epoch'lu model): Aşama 8'in alt medyanı, test öncesi commit edilmiş
# Kaggle oturumu 12 saat: her commit en fazla bu kadar yeni koşu yapıp normal biter (ayar koşusu <= 90 dk, diğerleri
# <= 150 dk, K24). "OTURUM SINIRI" yazarsa aynı adımı önceki çıktıyı Add Input ile ekleyip yeniden commit edin.
OPTUNA_KOSU_SINIRI = 7 if OPTUNA_ADIM == "ayar" else 4
if OPTUNA_ADIM:
    import glob
    import shutil

    for _onceki in glob.glob("/kaggle/input/**/results/optuna", recursive=True):   # önceki oturumun sonuçları
        shutil.copytree(Path(_onceki).parent, "/kaggle/working/results", dirs_exist_ok=True)
    import hm_model.optuna_ayar as O
    importlib.reload(O)
    _arg = [OPTUNA_ADIM, "--model", "{modul}", "--paketler", "", "--paket-ana", "hm-v1-ana",
            "--sonuclar", "/kaggle/working/results"]
    if {kip_ifadesi} is not None:
        _arg += ["--kip", {kip_ifadesi}]
    _arg += ["--en-fazla-kosu", str(OPTUNA_KOSU_SINIRI)]
    if OPTUNA_ADIM == "test":
        _arg += ["--test-onay"] + ([] if OPTUNA_SABIT_EPOCH is None else ["--sabit-epoch", str(OPTUNA_SABIT_EPOCH)])
    O.main(_arg)
'''


def notebook(baslik, ayarlar, model_blok, ekstra_dosya=""):
    return f'''"""{baslik}

Hücre 1: ayarlar, ortak şablon kodu, veri yükleme + kesim kontrolleri (K26), model.
Hücre 2: eğitim (K21 erken durdurma, K22 sabit doğrulama örneği, K25 epoch 0 kontrolü), top-20 tahmin
         dosyaları (K16), tek puanlayıcıyla metrikler (K18), kayıtlar (K28), sorgu anı testi (K27).
Add Input ile paketi ekleyin (hm-v1-smoke / hm-v1-tune / hm-v1-ana).
Çıktı: /kaggle/working/results/{{paket}}/{{MODEL_ADI}}/{{PENCERE}}/{{VARYANT}}/ (dosya adları _seed{{SEED}} ekli;
paket = hm-v1-smoke | hm-v1-tune | hm-v1).
Hücre 3: Optuna ile ayar ve sonrası (Ekip kararları madde 10). Hücre 1'i çalıştırın, sonra Hücre 3'te OPTUNA_ADIM
sırayla "ayar" (20 Optuna denemesi) -> "dogrula" (K33) -> "ana" (val/cv1/cv2 × 3 seed, sabit epoch) -> "test";
her adım ayrı Save & Run All (Commit), önceki oturumun çıktısı Add Input ile eklenir. Hücre 2 tek koşu/duman
testi içindir.
Test kipi (K6, K35, K36): PENCERE="test" yalnızca TEST_ONAY=True ve (epoch'lu modelde) SABIT_EPOCH ile;
testte epoch arası değerlendirme yoktur, son epoch puanlanır.
"""

# %% [Hücre 1: ayarlar, şablon, veri + kesim kontrolleri, model]
import sys
from pathlib import Path

{ayarlar}
TEST_ONAY = False            # K6: test penceresi yalnızca nihai testte True
SABIT_EPOCH = None           # K35/K36: nihai testte cv1/cv2/val en iyi epoch'larının alt medyanı (int)
SURE_BUTCESI_DK = 150        # K24: seed başına 150 dk; ayar koşusunda 90

_SABLON = {sablon!r}
Path("/kaggle/working/hm_model").mkdir(parents=True, exist_ok=True)
Path("/kaggle/working/hm_model/__init__.py").write_text("")
Path("/kaggle/working/hm_model/sablon.py").write_text(_SABLON)
_OPTUNA = {optuna_kod!r}
Path("/kaggle/working/hm_model/optuna_ayar.py").write_text(_OPTUNA)
{ekstra_dosya}if "/kaggle/working" not in sys.path:
    sys.path.insert(0, "/kaggle/working")
import importlib  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import hm_model.sablon as S  # noqa: E402

importlib.reload(S)

# Veri yükleme ve kesim kontrolleri (K26: assert + 3.000 örneğin düz dilimlemeyle doğrulanması)
_pkg = S.paket_bul(PAKET)
_re, _tk, _sp, _cfg = S.puanlayici_yukle(_pkg)      # puanlayıcı sha256 kontrolü (K18)
_veri = S.veri_yukle(_pkg, PENCERE, _sp, test_onay=TEST_ONAY)
print(f"paket={{_pkg}}  pencere={{PENCERE}}  eğitim olayı={{_veri.train.height:,}}  müşteri={{_veri.n_customers:,}}  "
      f"sıcak havuz={{_veri.wd.pools['warm'].len():,}}  -> K26 kontrolleri geçti")

{model_blok}


# %% [Hücre 2: eğitim, tahmin dosyaları, kayıtlar]
sonuc = S.kos(model_kur, model_adi=MODEL_ADI, varyant=VARYANT, config=CONFIG, paket=PAKET, pencere=PENCERE,
              seed=SEED, cold_support=COLD_SUPPORT, sure_butcesi=SURE_BUTCESI_DK * 60, test_onay=TEST_ONAY,
              sabit_epoch=SABIT_EPOCH,
              device="cuda" if "torch" in sys.modules and sys.modules["torch"].cuda.is_available() else "cpu")
print(pl.read_csv(sonuc["out"] / f"summary_seed{{SEED}}.csv"))

# K27: her model ailesi için en az bir kez; küçük yapılandırma ve CPU ile (test tek iş parçacığında çalışır).
SORGU_ANI_TESTI = False
if SORGU_ANI_TESTI:
    assert S.sorgu_ani_testi(model_kur, K27_CONFIG, PAKET, pencere="val"), "DUR: K27 sorgu anı testi geçmedi"
'''

genel_ayar='''PAKET = "hm-v1-smoke"        # duman testi: hm-v1-smoke | ayar: hm-v1-tune | asıl deney: hm-v1-ana
PENCERE = "val"              # "cv1" | "cv2" | "val"   ("test" yalnızca nihai testte)
MODEL_ADI = "populerlik"     # ör. "lightgcn", "sasrec", "als"
VARYANT = "baz"              # Bölüm 3 tablosundaki yapılandırma adı; ayarda ayrıca "baz_tekrar" (K32)
SEED = 42                    # K23: 42, 43, 44
CONFIG = {"kolon": "n_last14"}   # modelinizin ayarları (params.json'a yazılır)
K27_CONFIG = CONFIG          # K27 testi için küçük yapılandırma
COLD_SUPPORT = "none"        # "native" | "S1" | "S2" | "none" (params.json)'''
genel_model='''# ---------------- SİZİN MODELİNİZ ----------------
# Modelin göreceği veri (hedefler modele VERİLMEZ, veri.wd = None):
#   veri.train       : cust_idx, item_idx, date, day_idx, ord_key, price   (yalnızca date < cut)
#   veri.item_static : ürün özellikleri (*_idx, 0 = bilinmiyor)    veri.item_dyn: bu pencerenin ürün istatistikleri
#   veri.cust_static : müşteri özellikleri                          veri.n_items = 105.542, veri.n_customers
# Arayüz (ayrıntı: S.ModelArayuzu): epoch_based, loss_type ("bpr" | "softmax" | "none"), initial_loss(),
#   n_softmax_classes(), fit_epoch(epoch) -> ortalama kayıp, score_batch(cust_idx, item_idx) -> numpy skor
#   matrisi, get_state() (GERÇEK KOPYA: copy.deepcopy(model.state_dict())) / set_state(state).
# Maskeleme, top-20, puanlama ve kayıtları şablon yapar; model metrik hesaplamaz (K16).
class Model(S.PopulerlikModeli):
    """Hazır örnek: R2 popülerliği. Kendi modelinizi bu sınıfın yerine yazın.
    Beklenen (smoke, val): next_distinct / T1 NDCG@10 = 0,016275 (refs_val.csv, R2)."""
    pass


def model_kur(veri, config, seed):
    return Model(veri, config, seed)
# -------------------------------------------------'''
open(f"{R}/kaggle_pasteable/HM_Model_Sablonu_kaggle.py", "w", encoding="utf-8", newline="\n").write(
    notebook("HM model not defteri şablonu (Aşama 6-9): iki hücre (Aşama 6 madde 1).\n\nYalnızca ayarları ve \"SİZİN MODELİNİZ\" bölümünü değiştirin. Hazır gelen model popülerliktir (R2); önce\nonu çalıştırıp şablonun uçtan uca çalıştığını görün.\n\nYeni model için Optuna (Hücre 3): model `hm_model/<ad>.py` olarak repoya eklenir, `BAZ` ve `ARAMA_ALANI` yazılır\nve bu üreticiye kendi not defteri eklenir (ALS/LightFM/MLP/LightGCN örnek).\nYeni modeller zaman bilgisini kullanır (madde 11, K56 f-g): çift tabanlılar `hm_model/zaman.py` (örnek\n`hm_model/graphsage.py`), dizi modelleri alışveriş sırası (`hm_model/dizi.py`).", genel_ayar, genel_model))

lgcn_ayar='''PAKET = "hm-v1-smoke"        # duman testi: hm-v1-smoke | ayar: hm-v1-tune | asıl deney: hm-v1-ana
PENCERE = "val"              # "cv1" | "cv2" | "val"   ("test" yalnızca nihai testte)
MODEL_ADI = "lightgcn"
VARYANT = "baz"              # Hücre 2 tek koşu (duman testi); ayar Hücre 3 (Optuna) ile yapılır
SEED = 42                    # K23: 42, 43, 44
COLD_SUPPORT = "none"        # S2 Aşama 10'da eklenince "S2"'''
lgcn_model='''# ---------------- LightGCN (hm_model/lightgcn.py) ----------------
import hm_model.lightgcn as L  # noqa: E402

importlib.reload(L)
CONFIG = {**L.BAZ, **L.VARYANTLAR[VARYANT]}             # params.json'a tam yapılandırma yazılır
K27_CONFIG = {"d": 8, "katman": 1, "batch": 65536, "device": "cpu"}   # K27: küçük, CPU
model_kur = L.model_kur
# Hızlandırıcı: Session options -> Accelerator -> GPU (T4). Smoke'ta CPU da yeterli.'''
lgcn_dosya=f'''_LIGHTGCN = {lgcn!r}
Path("/kaggle/working/hm_model/lightgcn.py").write_text(_LIGHTGCN)
'''
LGCN_SURE = '''

# %% [Hücre 4 (isteğe bağlı): batch süre ölçümü -- PAKET = "hm-v1-tune", GPU açık]
# Ana paketteki batch kararı için: 8192 ve 32768 ile birer epoch süresi (lr değişmez, Bölüm 3).
SURE_OLCUMU = False
if SURE_OLCUMU:
    import time
    from dataclasses import replace as _replace
    for _b in (8192, 32768):
        _m = L.LightGCN(_replace(_veri, wd=None), {**CONFIG, "batch": _b}, SEED)
        _t = time.time(); _l = _m.fit_epoch(1)
        print(f"batch={_b}: 1 epoch {time.time() - _t:.1f} sn, kayıp={_l:.4f}, cihaz={_m.device}")
        del _m
'''
open(f"{R}/kaggle_pasteable/HM_LightGCN_kaggle.py", "w", encoding="utf-8", newline="\n").write(
    notebook("DİKKAT (Ekip kararları madde 11): yeni eğitimler zaman sürümüyle yapılır -> HM_LightGCN_zaman_kaggle.py.\nBu zamansız not defteri yalnızca biten koşuların kaydı ve karşılaştırma içindir.\n\nHM LightGCN not defteri (Bölüm 3, model 6; Kişi 1) -- ortak şablon + hm_model/lightgcn.py.\n\nVaryantı VARYANT ile seçin. Baz: d64, 2 katman, BPR, lr 1e-3, L2 1e-4, batch 8192.\nCold ürünler -1e9 skor alır (S2 Aşama 10'da).", lgcn_ayar, lgcn_model, lgcn_dosya) + optuna_hucre("lightgcn") + LGCN_SURE)

als=open(f"{R}/hm_model/als.py", encoding="utf-8").read()
als_ayar='''PAKET = "hm-v1-smoke"        # duman testi: hm-v1-smoke | ayar: hm-v1-tune | asıl deney: hm-v1-ana
PENCERE = "val"              # "cv1" | "cv2" | "val"   ("test" yalnızca nihai testte)
MODEL_ADI = "als"
VARYANT = "baz"              # Hücre 2 tek koşu (duman testi); ayar Hücre 3 (Optuna) ile yapılır
SEED = 42                    # K23: 42, 43, 44
COLD_SUPPORT = "none"        # S2 Aşama 10'da eklenince "S2"'''
als_model='''# ---------------- ALS (hm_model/als.py) ----------------
try:
    import implicit  # noqa: F401
except ImportError:   # Kaggle'da yüklü gelmeyebilir (Internet açık olmalı)
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "implicit"], check=True)
import hm_model.als as A  # noqa: E402

importlib.reload(A)
CONFIG = {**A.BAZ, **A.VARYANTLAR[VARYANT]}             # params.json'a tam yapılandırma yazılır
K27_CONFIG = {"factors": 16, "num_threads": 1}          # K27: küçük, tek iş parçacığı (deterministik)
model_kur = A.model_kur
# CPU yeterli (Bölüm 3: "ALS CPU'da koşar"); hızlandırıcı gerekmez.'''
als_dosya=f'''_ALS = {als!r}
Path("/kaggle/working/hm_model/als.py").write_text(_ALS)
'''
open(f"{R}/kaggle_pasteable/HM_ALS_kaggle.py", "w", encoding="utf-8", newline="\n").write(
    notebook("HM ALS not defteri (Bölüm 3, model 1; Kişi 4) -- ortak şablon + hm_model/als.py.\n\nGüven 1 + α·w, w = exp(-yaş_gün/τ); yaş_gün = çiftin son alışverişinden kesime gün. Epoch yok:\niterasyon sayısı ayar parametresi (K21). Cold ürünler -1e9 skor alır (S2 Aşama 10'da).", als_ayar, als_model, als_dosya) + optuna_hucre("als"))

lfm=open(f"{R}/hm_model/lightfm.py", encoding="utf-8").read()
lfm_ayar='''PAKET = "hm-v1-smoke"        # duman testi: hm-v1-smoke | ayar: hm-v1-tune | asıl deney: hm-v1-ana
PENCERE = "val"              # "cv1" | "cv2" | "val"   ("test" yalnızca nihai testte)
KIP = "hibrit"               # "hibrit" (kimlik + özellikler) | "id" (yalnızca kimlik)  -- ikisi de koşulur
MODEL_ADI = f"lightfm_{KIP}"
VARYANT = "baz"              # Hücre 2 tek koşu (duman testi); ayar Hücre 3 (Optuna) ile yapılır
SEED = 42                    # K23: 42, 43, 44
COLD_SUPPORT = "S1" if KIP == "hibrit" else "none"   # hibrit: cold ürün özellikleriyle puanlanır; id: S2 Aşama 10'da'''
lfm_model='''# ---------------- LightFM (hm_model/lightfm.py) ----------------
import hm_model.lightfm as F  # noqa: E402

importlib.reload(F)
CONFIG = {**F.BAZ, **F.VARYANTLAR[VARYANT], "kip": KIP}  # params.json'a tam yapılandırma yazılır
K27_CONFIG = {"kip": KIP, "d": 8, "batch": 65536, "device": "cpu"}   # K27: küçük, CPU
model_kur = F.model_kur
# Hızlandırıcı: GPU (T4) önerilir; smoke'ta CPU da yeterli.'''
lfm_dosya=f'''_LIGHTFM = {lfm!r}
Path("/kaggle/working/hm_model/lightfm.py").write_text(_LIGHTFM)
'''
open(f"{R}/kaggle_pasteable/HM_LightFM_kaggle.py", "w", encoding="utf-8", newline="\n").write(
    notebook("DİKKAT (Ekip kararları madde 11): yeni eğitimler zaman sürümüyle yapılır -> HM_LightFM_zaman_kaggle.py.\nBu zamansız not defteri yalnızca biten koşuların kaydı ve karşılaştırma içindir.\n\nHM LightFM not defteri (Bölüm 3, model 2; Kişi 4) -- ortak şablon + hm_model/lightfm.py.\n\nKIP ile hibrit / id seçin; ikisi de koşulur. Baz: d64, lr 2e-3, L2 1e-4, id_drop 0,2, BPR, batch 8192.\nHibrit: ürün = kimlik + ürün tipi + departman + bölüm + renk grubu + desen gömmeleri; cold ürün yalnızca\nözelliklerle puanlanır (S1). id kipi: cold ürünler -1e9 (S2 Aşama 10'da).", lfm_ayar, lfm_model, lfm_dosya) + optuna_hucre("lightfm", "KIP"))

mlp=open(f"{R}/hm_model/mlp.py", encoding="utf-8").read()
mlp_ayar='''PAKET = "hm-v1-smoke"        # duman testi: hm-v1-smoke | ayar: hm-v1-tune | asıl deney: hm-v1-ana
PENCERE = "val"              # "cv1" | "cv2" | "val"   ("test" yalnızca nihai testte)
MODEL_ADI = "mlp"
VARYANT = "baz"              # Hücre 2 tek koşu (duman testi); ayar Hücre 3 (Optuna) ile yapılır
SEED = 42                    # K23: 42, 43, 44
COLD_SUPPORT = "S1"          # cold ürün özelliklerle puanlanır (LightFM hibritle aynı ürün temsili)'''
mlp_model='''# ---------------- MLP (hm_model/mlp.py) ----------------
import hm_model.mlp as P  # noqa: E402

importlib.reload(P)
CONFIG = {**P.BAZ, **P.VARYANTLAR[VARYANT]}             # params.json'a tam yapılandırma yazılır
K27_CONFIG = {"d": 8, "katmanlar": [16, 8], "batch": 65536, "device": "cpu"}   # K27: küçük, CPU
model_kur = P.model_kur
# Hızlandırıcı: GPU (T4) önerilir; smoke'ta CPU da yeterli.'''
mlp_dosya=f'''_MLP = {mlp!r}
Path("/kaggle/working/hm_model/mlp.py").write_text(_MLP)
'''
open(f"{R}/kaggle_pasteable/HM_MLP_kaggle.py", "w", encoding="utf-8", newline="\n").write(
    notebook("DİKKAT (Ekip kararları madde 11): yeni eğitimler zaman sürümüyle yapılır -> HM_MLP_zaman_kaggle.py.\nBu zamansız not defteri yalnızca biten koşuların kaydı ve karşılaştırma içindir.\n\nHM MLP not defteri (NCF-tarzı; danışmanın istediği ek klasik model) -- ortak şablon + hm_model/mlp.py.\n\nVaryantı VARYANT ile seçin. Baz: d64, katmanlar [128, 64], dropout 0,2, lr 2e-3, L2 1e-4, id_drop 0,2,\nBPR, batch 8192, Adam. Ürün = kimlik + ürün tipi + departman + bölüm + renk grubu + desen gömmeleri (LightFM\nhibritle aynı); skor = MLP([müşteri ; ürün]) + ürün sapması. Cold ürün yalnızca özelliklerle puanlanır (S1).", mlp_ayar, mlp_model, mlp_dosya) + optuna_hucre("mlp"))

# ---------------- Zaman ağırlıklı sürümler (Ekip kararları madde 11) ----------------
# Her biri ana model dosyasını ve *_zaman.py'yi gömer; baz zamanlı (K56 d, v1.5), bileşenler kapalıyken (yalnızca birim
# testinde) ana modelle birebir aynıdır.
READOUT_NOTU = ("\nPooled readout (K56): readout = 'havuz' iken müşteri vektörü = kimlik + son 50 tekil ürününün\n"
                "exp(-yaş/τ) ağırlıklı ortalaması (puanlanan ürün havuzdan çıkarılır, eğitimde ve tahminde); LightGCN'de komşuluk\n"
                "kenarları exp(-yaş/τ) ağırlıklı. Readout her zaman açıktır (K56 d, v1.5).")
ZAMAN_NOTU = ("\n\nZaman ağırlığı (madde 11): her epoch'ta (müşteri, ürün) çiftleri w = exp(-yaş_gün/τ) ile orantılı\n"
              "olasılıkla çekilir (yaş_gün = çiftin son alışverişinden kesime gün, ALS ile aynı). τ Optuna'da\n"
              "{7, 14, 28, 56} içinden aranır; baz τ 14. Baz zamanlıdır, sonuç her zaman zamanlıdır (K56 d, v1.5).")
MEVSIM_NOTU = ("\nMevsim (madde 11, K56; ürün özelliği kullanan modellerde): mevsim = 'ay' iken skora ay × ürün özelliği\n"
               "terimi eklenir (eğitim birimi (müşteri, ürün, ay) üçlüsü, tahminde hedef haftasının ortasının ayı = cut + 3 gün).\n"
               "Mevsim her zaman açıktır (K56 d, v1.5).")


AYNI_SEED_NOTU = ("\nHücre 2b: GPU aynı seed kontrolü (GPU_AYNI_SEED_KONTROLU = True); ilk Optuna denemesinden önce GPU açıkken\n"
                  "bir kez: aynı seed iki kısa koşu. MLP-zaman'da birebir aynı olmalı.")


def ayni_seed_hucre(zaman_mod):
    """Zaman not defterlerinde Hücre 2b: GPU'da aynı seed iki kısa koşu (ilk Optuna denemesinden önce bir kez)."""
    sart = zaman_mod == "mlp_zaman"      # MLP deterministik algoritmalarla birebir aynı olmalı (ekip kararı madde 9)
    return f'''

# %% [Hücre 2b: GPU aynı seed kontrolü (ilk Optuna denemesinden önce bir kez, GPU açıkken)]
# Aynı seed ve ayarla iki kısa eğitim (2 epoch); en çok kod yolunu sınamak için tau 14, readout havuz (ve varsa
# mevsim ay). {"MLP deterministik algoritmalarla çalışır: kayıp ve skorlar BİREBİR aynı olmalı, değilse DUR." if sart else
"Bu modelde GPU'da küçük farklar olabilir (deterministik algoritmalar açık değil); fark raporlanır, K32 eşiği bu gürültüyü ölçer."}
GPU_AYNI_SEED_KONTROLU = False
if GPU_AYNI_SEED_KONTROLU:
    import torch
    _c = {{**CONFIG, "tau": 14.0, "readout": "havuz", "device": "cuda" if torch.cuda.is_available() else "cpu",
          **({{"mevsim": "ay"}} if "mevsim" in CONFIG else {{}})}}
    _cu = np.arange(min(500, _veri.n_customers))
    _it = _veri.wd.pools["warm"].to_numpy()

    def _iki_epoch():
        m = model_kur(_veri, _c, SEED)
        k = [m.initial_loss()] + [m.fit_epoch(e) for e in (1, 2)]
        return np.array(k), np.asarray(m.score_batch(_cu, _it))

    (_k1, _s1), (_k2, _s2) = _iki_epoch(), _iki_epoch()
    _fark = float(np.abs(_s1 - _s2).max())
    print(f"cihaz={{_c['device']}}  kayıplar aynı={{np.array_equal(_k1, _k2)}}  skor en büyük fark={{_fark:.3g}}")
    {"assert np.array_equal(_k1, _k2) and np.array_equal(_s1, _s2), 'DUR: aynı seed GPU koşuları farklı'" if sart else "pass"}
'''


def zaman_defteri(dosya, baslik, ana_mod, zaman_mod, kisa, ayar, model_ek, k27, kip_ifadesi="None", mevsim=False):
    ana = open(f"{R}/hm_model/{ana_mod}.py", encoding="utf-8").read()
    zm = open(f"{R}/hm_model/{zaman_mod}.py", encoding="utf-8").read()
    ortak = open(f"{R}/hm_model/zaman.py", encoding="utf-8").read()
    ekstra = (f'_ANA = {ana!r}\nPath("/kaggle/working/hm_model/{ana_mod}.py").write_text(_ANA)\n'
              f'_ORTAK_ZAMAN = {ortak!r}\nPath("/kaggle/working/hm_model/zaman.py").write_text(_ORTAK_ZAMAN)\n'
              f'_ZAMAN = {zm!r}\nPath("/kaggle/working/hm_model/{zaman_mod}.py").write_text(_ZAMAN)\n')
    blok = f'''# ---------------- {baslik.split(" not defteri")[0]} (hm_model/{zaman_mod}.py) ----------------
{model_ek}import hm_model.{ana_mod}  # noqa: E402
import hm_model.zaman  # noqa: E402
import hm_model.{zaman_mod} as {kisa}  # noqa: E402

importlib.reload(hm_model.zaman)
importlib.reload({kisa})
CONFIG = {{**{kisa}.BAZ, **{kisa}.VARYANTLAR[VARYANT]{", 'kip': KIP" if kip_ifadesi != "None" else ""}, "tau": TAU}}   # params.json'a tam yapılandırma; mevsim ve readout BAZ'dan (hep açık)
K27_CONFIG = {k27}
model_kur = {kisa}.model_kur
# Hızlandırıcı: GPU (T4) önerilir; smoke'ta CPU da yeterli.'''
    open(f"{R}/kaggle_pasteable/{dosya}", "w", encoding="utf-8", newline="\n").write(
        notebook(baslik + ZAMAN_NOTU + (MEVSIM_NOTU if mevsim else "") + READOUT_NOTU + AYNI_SEED_NOTU, ayar, blok, ekstra)
        + ayni_seed_hucre(zaman_mod) + optuna_hucre(zaman_mod, kip_ifadesi))


_ORTAK = '''VARYANT = "baz"              # Hücre 2 tek koşu (duman testi); ayar Hücre 3 (Optuna) ile yapılır
TAU = 14.0                   # Hücre 2 için: 7.0 | 14.0 | 28.0 | 56.0 (baz 14; Optuna τ'yu kendisi arar; mevsim ve readout hep açık)
SEED = 42                    # K23: 42, 43, 44'''
_MEVSIM = ""                 # K56 d (v1.5): mevsim her zaman açık (BAZ); LightFM id kipinde yok sayılır
_UST = '''PAKET = "hm-v1-smoke"        # duman testi: hm-v1-smoke | ayar: hm-v1-tune | asıl deney: hm-v1-ana
PENCERE = "val"              # "cv1" | "cv2" | "val"   ("test" yalnızca nihai testte)
'''
zaman_defteri("HM_LightFM_zaman_kaggle.py", "HM LightFM-zaman not defteri (zaman ağırlıklı LightFM) -- ortak şablon + "
              "hm_model/lightfm.py + hm_model/lightfm_zaman.py.\n\nKIP ile hibrit / id seçin; ayar hibrit kipte, id "
              "kipi hibritin seçimini kullanır (madde 6).", "lightfm", "lightfm_zaman", "FZ",
              _UST + 'KIP = "hibrit"               # "hibrit" | "id"\nMODEL_ADI = f"lightfm_zaman_{KIP}"\n' + _ORTAK +
              _MEVSIM + '\nCOLD_SUPPORT = "S1" if KIP == "hibrit" else "none"', "",
              '{"kip": KIP, "d": 8, "batch": 65536, "device": "cpu", "tau": 14.0, "mevsim": "ay", "readout": "havuz"}', "KIP", mevsim=True)
zaman_defteri("HM_MLP_zaman_kaggle.py", "HM MLP-zaman not defteri (zaman ağırlıklı MLP) -- ortak şablon + "
              "hm_model/mlp.py + hm_model/mlp_zaman.py.", "mlp", "mlp_zaman", "PZ",
              _UST + 'MODEL_ADI = "mlp_zaman"\n' + _ORTAK + _MEVSIM + '\nCOLD_SUPPORT = "S1"', "",
              '{"d": 8, "katmanlar": [16, 8], "batch": 65536, "device": "cpu", "tau": 14.0, "mevsim": "ay", "readout": "havuz"}',
              mevsim=True)
zaman_defteri("HM_LightGCN_zaman_kaggle.py", "HM LightGCN-zaman not defteri (zaman ağırlıklı LightGCN) -- ortak şablon + "
              "hm_model/lightgcn.py + hm_model/lightgcn_zaman.py.\n\nGraf değişmez; yalnızca BPR'a giren çiftler "
              "zamanla ağırlıklı çekilir.", "lightgcn", "lightgcn_zaman", "LZ",
              _UST + 'MODEL_ADI = "lightgcn_zaman"\n' + _ORTAK + '\nCOLD_SUPPORT = "none"', "",
              '{"d": 8, "katman": 1, "batch": 65536, "device": "cpu", "tau": 14.0, "readout": "havuz"}')

# ---------------- Yeni modeller (K56 f-g: zaman baştan; dizi modelleri alışveriş sırasıyla) ----------------
def yeni_ayni_seed_hucre(sart, zaman):
    """Hücre 2b (yeni modeller): GPU'da aynı seed iki kısa koşu; sart=True ise birebir aynı olmalı."""
    ek = ""                                   # zaman bileşenleri CONFIG'de (baz zamanlı, K56 d)
    return f'''

# %% [Hücre 2b: GPU aynı seed kontrolü (ilk Optuna denemesinden önce bir kez, GPU açıkken)]
# Aynı seed ve ayarla iki kısa eğitim (2 epoch){"; zaman bileşenleri bazdaki gibi açık" if zaman else ""}.
# {"Model deterministik algoritmalarla çalışır: kayıp ve skorlar BİREBİR aynı olmalı, değilse DUR." if sart else
"CPU'da birebir aynıdır; GPU'da seyrek çarpım yüzünden küçük farklar olabilir; fark raporlanır, K32 eşiği bu gürültüyü ölçer."}
GPU_AYNI_SEED_KONTROLU = False
if GPU_AYNI_SEED_KONTROLU:
    import torch
    _c = {{**CONFIG{ek}, "device": "cuda" if torch.cuda.is_available() else "cpu"}}
    _cu = np.arange(min(500, _veri.n_customers))
    _it = _veri.wd.pools["warm"].to_numpy()

    def _iki_epoch():
        m = model_kur(_veri, _c, SEED)
        k = [m.initial_loss()] + [m.fit_epoch(e) for e in (1, 2)]
        return np.array(k), np.asarray(m.score_batch(_cu, _it))

    (_k1, _s1), (_k2, _s2) = _iki_epoch(), _iki_epoch()
    _fark = float(np.abs(_s1 - _s2).max())
    print(f"cihaz={{_c['device']}}  kayıplar aynı={{np.array_equal(_k1, _k2)}}  skor en büyük fark={{_fark:.3g}}")
    {"assert np.array_equal(_k1, _k2) and np.array_equal(_s1, _s2), 'DUR: aynı seed GPU koşuları farklı'" if sart else "pass"}
'''


def yeni_defter(dosya, baslik, mod, kisa, ortak_dosyalar, ayar, k27, sart, zaman=False, kip_ifadesi="None", hiz=""):
    ekstra = ""
    for f in ortak_dosyalar + [mod]:
        txt = open(f"{R}/hm_model/{f}.py", encoding="utf-8").read()
        ekstra += f'_DOSYA_{f.upper()} = {txt!r}\nPath("/kaggle/working/hm_model/{f}.py").write_text(_DOSYA_{f.upper()})\n'
    ice = "".join(f"import hm_model.{f}  # noqa: E402\n" for f in ortak_dosyalar)
    yen = "".join(f"importlib.reload(hm_model.{f})\n" for f in ortak_dosyalar)
    cfg = (f"{{**{kisa}.BAZ, **{kisa}.VARYANTLAR[VARYANT]" + (", 'kip': KIP" if kip_ifadesi != "None" else "")
           + (', "tau": TAU' if zaman else "") + "}")
    blok = f'''# ---------------- {baslik.split(" not defteri")[0].replace("HM ", "")} (hm_model/{mod}.py) ----------------
{ice}import hm_model.{mod} as {kisa}  # noqa: E402

{yen}importlib.reload({kisa})
CONFIG = {cfg}   # params.json'a tam yapılandırma
K27_CONFIG = {k27}
model_kur = {kisa}.model_kur
# Hızlandırıcı: {hiz or "GPU (T4) önerilir; smoke'ta CPU da yeterli."}'''
    open(f"{R}/kaggle_pasteable/{dosya}", "w", encoding="utf-8", newline="\n").write(
        notebook(baslik, ayar, blok, ekstra) + yeni_ayni_seed_hucre(sart, zaman) + optuna_hucre(mod, kip_ifadesi))


_DIZI_NOTU = ("\n\nZaman (K56 c, f; v1.6): alışveriş sırası (gün sepetleri, sepet içinde ord_key) + pooled readout: temsil +\n"
              "son 50 tekil ürünün exp(-yaş/τ) ağırlıklı gömme ortalaması (eğitimde tahmin edilen sepetten önceki olaylar,\n"
              "sorgu anı o sepetin günü; tahminde kesim; puanlanan ürün havuzdan çıkarılır). Baz τ 14, Optuna yalnızca τ\n"
              "{7, 14, 28, 56} arar; mevsim yok. Ortak dizi kodu hm_model/dizi.py: hedef = sonraki alışveriş gününün\n"
              "sepetinden rastgele ürün, kayıp yalnızca gün sonu pozisyonlarında, sampled softmax + logQ, 4096 negatif\n"
              "(K29); sepet içi ürünler birbirini hedef olarak görmez (K30). K25 (madde 12): ilk kayıp sıcak havuzun\n"
              "tamamındaki softmax, beklenen ln(sıcak ürün sayısı). Cold ürünler -1e9 (S2 Aşama 10'da).\n"
              "Hücre 2b: GPU aynı seed kontrolü (deterministik algoritmalar açık; birebir aynı olmalı).")
_ZAMANLI_NOTU = ("\n\nZaman (K56 f-g, hm_model/zaman.py'deki ortak tanımlar): tau (çiftler exp(-yaş_gün/τ) ile çekilir), mevsim\n"
                 "(ay × ürün özelliği terimi, tahminde ay = cut + 3 gün) ve readout. Baz zamanlıdır (K56 d, v1.5): Bölüm 3'ün\n"
                 "bazı + τ 14, mevsim ay, readout havuz; Optuna yalnızca τ {7, 14, 28, 56} arar, mevsim ve readout hep açık.")
_YENI_ORTAK = '''VARYANT = "baz"              # Hücre 2 tek koşu (duman testi); ayar Hücre 3 (Optuna) ile yapılır
SEED = 42                    # K23: 42, 43, 44'''
_YENI_ZAMAN = '''
TAU = 14.0                   # Hücre 2 için: 7.0 | 14.0 | 28.0 | 56.0 (baz 14; Optuna τ'yu kendisi arar; mevsim ve readout hep açık)'''

yeni_defter("HM_SASRec_kaggle.py", "HM SASRec not defteri (Bölüm 3, model 3) -- ortak şablon + hm_model/dizi.py + "
            "hm_model/zaman.py + hm_model/sasrec.py.\n\nBaz: d128, 2 katman, 2 kafa, dropout 0,2, sampled softmax, AdamW lr 1e-3, wd 0,01, "
            "batch 128, kırpma 5; son 50 olay." + _DIZI_NOTU, "sasrec", "SR", ["zaman", "dizi"],
            _UST + 'MODEL_ADI = "sasrec"\n' + _YENI_ORTAK + _YENI_ZAMAN + '\nCOLD_SUPPORT = "none"        # S2 Aşama 10\'da',
            '{"d": 16, "katman": 1, "batch": 512, "device": "cpu"}', True, zaman=True)
yeni_defter("HM_BERT4Rec_kaggle.py", "HM BERT4Rec not defteri (Bölüm 3, model 4) -- ortak şablon + hm_model/dizi.py + "
            "hm_model/zaman.py + hm_model/bert4rec.py.\n\nBaz: d128, 2 katman, 2 kafa, p_mask 0,3, p_last 0,5, dropout 0,2, sampled softmax, "
            "AdamW lr 1e-3, wd 0,01, batch 128, kırpma 5; son 50 olay.\nSepet maskesi (madde 12): maskelenen gün "
            "sepeti tek MASK jetonu olur, hedef o sepetten rastgele ürün; tahminde dizinin sonuna MASK eklenir." + _DIZI_NOTU,
            "bert4rec", "BR", ["zaman", "dizi"],
            _UST + 'MODEL_ADI = "bert4rec"\n' + _YENI_ORTAK + _YENI_ZAMAN + '\nCOLD_SUPPORT = "none"        # S2 Aşama 10\'da',
            '{"d": 16, "katman": 1, "batch": 512, "device": "cpu"}', True, zaman=True)
yeni_defter("HM_SRGNN_kaggle.py", "HM SR-GNN not defteri (Bölüm 3, model 5) -- ortak şablon + hm_model/dizi.py + "
            "hm_model/zaman.py + hm_model/srgnn.py.\n\nBaz: d128, 1 GGNN adımı, son 20 olayın grafı, sampled softmax, Adam lr 1e-3, wd 1e-5, "
            "batch 256, kırpma 5. Yavaş modeldir (K24 süre bütçesi)." + _DIZI_NOTU, "srgnn", "SG", ["zaman", "dizi"],
            _UST + 'MODEL_ADI = "srgnn"\n' + _YENI_ORTAK + _YENI_ZAMAN + '\nCOLD_SUPPORT = "none"        # S2 Aşama 10\'da',
            '{"d": 16, "batch": 1024, "device": "cpu"}', True, zaman=True, hiz="GPU (T4) gerekli; yavaş model.")
yeni_defter("HM_GraphSAGE_kaggle.py", "HM GraphSAGE not defteri (Bölüm 3, model 7) -- ortak şablon + hm_model/zaman.py + "
            "hm_model/graphsage.py.\n\nHeterojen graf: müşteri-ürün (yalnızca eğitim dönemi) + ürün-özellik kenarları; "
            "ortalama toplayıcı, BPR.\nBaz: d64, 2 katman, id_drop 0,2, L2 1e-4, Adam lr 1e-3, batch 8192. Cold ürün "
            "özellik kenarlarıyla puanlanır (S1).\nHücre 2b: GPU aynı seed kontrolü (seyrek yayılım; fark raporlanır)."
            + _ZAMANLI_NOTU + " readout = havuz: müşteri-ürün\nkenar ortalaması exp(-yaş/τ) ağırlıklı (τ yoksa etkisiz).",
            "graphsage", "GS", ["zaman"],
            _UST + 'MODEL_ADI = "graphsage"\n' + _YENI_ORTAK + _YENI_ZAMAN + '\nCOLD_SUPPORT = "S1"',
            '{"d": 16, "katman": 1, "batch": 65536, "device": "cpu", "tau": 14.0, "mevsim": "ay", "readout": "havuz"}',
            False, zaman=True)
yeni_defter("HM_TwoTower_kaggle.py", "HM Two-Tower not defteri (Bölüm 3, model 8) -- ortak şablon + hm_model/dizi.py + "
            "hm_model/zaman.py + hm_model/two_tower.py.\n\nKIP: \"featid\" (ayar bütçesi) | \"feat\" (kimliksiz, ablation "
            "A2; featid'in seçtiği ayarla).\nBaz: d64, sıcaklık 0,1, id_drop 0,2, sampled softmax + logQ, AdamW "
            "lr 1e-3, wd 0,01, batch 2048.\nÜrün kulesi: özellikler + fiyat bandı (item_dyn price_mean ondalıkları) + "
            "log göreli fiyat (+ kimlik); kullanıcı kulesi:\nK56 (c) havuzu (readout hep açık; γ kullanılmaz) + geçmiş uzunluğu; puanlanan ürün "
            "geçmişten çıkarılır. Cold ürün özelliklerle (S1).\nHücre 2b: GPU aynı seed kontrolü (birebir aynı olmalı)."
            + _ZAMANLI_NOTU + " readout = havuz: kullanıcı\nkulesinin geçmişi son 50 tekil ürün, exp(-yaş/τ) ağırlıklı.",
            "two_tower", "TT", ["dizi", "zaman"],
            _UST + 'KIP = "featid"               # "featid" | "feat"\nMODEL_ADI = f"two_tower_{KIP}"\n' + _YENI_ORTAK
            + _YENI_ZAMAN + '\nCOLD_SUPPORT = "S1"',
            '{"kip": KIP, "d": 16, "batch": 8192, "device": "cpu", "tau": 14.0, "mevsim": "ay", "readout": "havuz"}',
            True, zaman=True, kip_ifadesi="KIP")
