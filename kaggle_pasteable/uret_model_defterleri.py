"""hm_model/*.py değişince Kaggle model not defterlerini yeniden üretir (şablon ve model kodu gömülü).

Kullanım (repo kökünden):  python kaggle_pasteable/uret_model_defterleri.py .
Model not defterlerine Hücre 3 (Optuna ile ayar, Ekip kararları madde 10) eklenir; optuna_ayar.py gömülür.
Eski sabit tarama dosyaları eski_dosyalar/ altındadır; bu üretici onları kullanmaz.
Üretir: kaggle_pasteable/HM_*_kaggle.py; öğrenilen readout'lu sekiz modelin Kaggle'a Import edilecek .ipynb'leri
        kaggle_notebooklari/ altında; HM_Aciklama, HM_Tablolar. ALS, FunkSVD ve ItemKNN not defteri değil, yerel CPU'da
        `python3 -m hm_model.optuna_ayar` ile koşulur.
Önce modellerdeki BAGIMLI sha256'larını ve AGENTS.md'deki sha256 tablosunu günceller.
"""
import hashlib
import json
import os
import re
import sys
R=sys.argv[1]


def _sha(f):
    with open(f"{R}/hm_model/{f}", "rb") as h:
        return hashlib.sha256(h.read()).hexdigest()


def surumleri_guncelle():
    """Ortak dosya değişince modelin BAGIMLI sözlüğü, dolayısıyla modelin kendi sha256'sı da değişir."""
    def yaz(yol, eski, yeni):
        if yeni != eski:
            with open(yol, "w", encoding="utf-8", newline="\n") as h:
                h.write(yeni)
    for f in sorted(os.listdir(f"{R}/hm_model")):
        if f.endswith(".py"):
            with open(f"{R}/hm_model/{f}", encoding="utf-8") as h:
                t = h.read()
            yaz(f"{R}/hm_model/{f}", t, re.sub(r"^BAGIMLI = \{.*\}$", lambda m: re.sub(
                r'"(\w+\.py)": "[0-9a-f]*"', lambda x: f'"{x[1]}": "{_sha(x[1])}"', m[0]), t, flags=re.M))
    if not os.path.exists(f"{R}/AGENTS.md"):
        return
    with open(f"{R}/AGENTS.md", encoding="utf-8") as h:
        t = h.read()
    yaz(f"{R}/AGENTS.md", t, re.sub(r"(\| hm_model/(\w+\.py) \| `)[0-9a-f]{64}", lambda m: m[1] + _sha(m[2]), t))


surumleri_guncelle()
sablon=open(f"{R}/hm_model/sablon.py", encoding="utf-8").read()
optuna_kod=open(f"{R}/hm_model/optuna_ayar.py", encoding="utf-8").read()

def optuna_hucre(modul, kip_ifadesi="None"):
    return f'''

# %% [Hücre 3 (Ekip kararları madde 10): Optuna ile ayar -> K33 doğrulaması -> Aşama 8 -> test]
# Sırayla bir adım seçip Save & Run All (Commit). Her adım bir önceki adımın sonuç klasörünü ister: önceki sürümün
# çıktısını Add Input ile ekleyin; aşağıdaki döngü onu /kaggle/working/results altına kopyalar (Optuna
# çalışması da {{sonuclar}}/optuna/*.db içinde, kaldığı yerden sürer). Paketler: hm-v1-tune ve hm-v1-ana.
# OPTUNA_ADIM ve OPTUNA_SABIT_EPOCH Hücre 1'in başında. Önceki oturumun çıktısı (yalnızca sonuncusu yeter)
# sıralı ve çelişki denetimiyle kopyalanır. Oturum süresi (11,5 sa) korunur: sığmayan koşu başlatılmaz,
# "OTURUM SINIRI" yazar; aynı adımı önceki çıktıyı Add Input ile ekleyip yeniden commit edin.
if OPTUNA_ADIM:
    import glob

    import hm_model.optuna_ayar as O
    importlib.reload(O)
    O.girdileri_birlestir([str(Path(p).parent) for p in glob.glob("/kaggle/input/**/results/optuna", recursive=True)],
                          "/kaggle/working/results")
    _adim = "test" if OPTUNA_ADIM == "test_2019" else OPTUNA_ADIM
    _arg = [_adim, "--model", "{modul}", "--paketler", "", "--paket-ana", "hm-v1-ana",
            "--sonuclar", "/kaggle/working/results", "--oturum-saat", "11.5", "--oturum-basi", str(OTURUM_BASI)]
    if {kip_ifadesi} is not None:
        _arg += ["--kip", {kip_ifadesi}]
    if _adim == "test":
        _arg += ["--test-onay"] + ([] if OPTUNA_SABIT_EPOCH is None else ["--sabit-epoch", str(OPTUNA_SABIT_EPOCH)])
    if OPTUNA_ADIM == "test_2019":
        _arg += ["--paket-test", "hm-v1-2019"]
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
Hücre 3: Optuna ile ayar ve sonrası (Ekip kararları madde 10). Hücre 1'in başındaki OPTUNA_ADIM sırayla
"ayar" (Optuna denemeleri) -> "dogrula" (K33) -> "ana" (val/cv1/cv2, sabit epoch) -> "test_2019" (birincil test)
-> "test" (2020, ikincil); her adım ayrı Save & Run All (Commit), önceki oturumun çıktısı Add Input ile eklenir.
OPTUNA_ADIM doluyken Hücre 2/2b ve smoke paketi atlanır. Hücre 2 tek koşu/duman testi içindir (OPTUNA_ADIM = None).
Test kipi (K6, K35, K36): PENCERE="test" yalnızca TEST_ONAY=True ve (epoch'lu modelde) SABIT_EPOCH ile;
testte epoch arası değerlendirme yoktur, son epoch puanlanır.
"""

# %% [Hücre 1: ayarlar, şablon, veri + kesim kontrolleri, model]
import sys
import time
from pathlib import Path

OTURUM_BASI = time.time()
OPTUNA_ADIM = None           # None (Hücre 2/2b) | "olcum" (Faz 2: baz ×2, bütçe raporu) | "ayar" | "dogrula" | "ana" | "test_2019" | "test" | "graf" (yalnızca LightGCN: zamansal/standart graf, 6 koşu)
OPTUNA_SABIT_EPOCH = None    # yalnızca test adımları (epoch'lu model): Talha'nın commit ettiği sabit epoch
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

# Veri yükleme ve kesim kontrolleri (K26: assert + 3.000 örneğin düz dilimlemeyle doğrulanması); yalnızca
# Hücre 2/2b için (Hücre 3 her koşuda paketi kendisi yükler, smoke paketi gerekmez)
if OPTUNA_ADIM is None:
    _pkg = S.paket_bul(PAKET)
    _re, _tk, _sp, _cfg = S.puanlayici_yukle(_pkg)      # puanlayıcı sha256 kontrolü (K18)
    _veri = S.veri_yukle(_pkg, PENCERE, _sp, test_onay=TEST_ONAY)
    print(f"paket={{_pkg}}  pencere={{PENCERE}}  eğitim olayı={{_veri.train.height:,}}  müşteri={{_veri.n_customers:,}}  "
          f"sıcak havuz={{_veri.wd.pools['warm'].len():,}}  -> K26 kontrolleri geçti")

{model_blok}


# %% [Hücre 2: eğitim, tahmin dosyaları, kayıtlar (yalnızca OPTUNA_ADIM = None iken)]
if OPTUNA_ADIM is None:
    sonuc = S.kos(model_kur, model_adi=MODEL_ADI, varyant=VARYANT, config=CONFIG, paket=PAKET, pencere=PENCERE,
                  seed=SEED, cold_support=COLD_SUPPORT, sure_butcesi=SURE_BUTCESI_DK * 60, test_onay=TEST_ONAY,
                  sabit_epoch=SABIT_EPOCH,
                  device="cuda" if "torch" in sys.modules and sys.modules["torch"].cuda.is_available() else "cpu")
    print(pl.read_csv(sonuc["out"] / f"summary_seed{{SEED}}.csv"))

# K27: her model ailesi için en az bir kez; küçük yapılandırma ve CPU ile (test tek iş parçacığında çalışır).
SORGU_ANI_TESTI = False
if SORGU_ANI_TESTI and OPTUNA_ADIM is None:
    assert S.sorgu_ani_testi(model_kur, K27_CONFIG, PAKET, pencere="val"), "DUR: K27 sorgu anı testi geçmedi"
'''

_UST = '''PAKET = "hm-v1-smoke"        # duman testi: hm-v1-smoke | ayar: hm-v1-tune | asıl deney: hm-v1-ana
PENCERE = "val"              # "cv1" | "cv2" | "val"   ("test" yalnızca nihai testte)
'''

# ---------------- Öğrenilen readout'lu modeller (madde 14) ----------------
def ayni_seed_hucre(sart):
    """Hücre 2b (yeni modeller): GPU'da aynı seed iki kısa koşu; sart=True ise birebir aynı olmalı."""
    return f'''

# %% [Hücre 2b: GPU aynı seed kontrolü (ilk Optuna denemesinden önce bir kez, GPU açıkken)]
# Aynı seed ve ayarla iki kısa eğitim (2 epoch), baz ayarla.
# {"Model deterministik algoritmalarla çalışır: kayıp ve skorlar BİREBİR aynı olmalı, değilse DUR." if sart else
"GPU'da küçük farklar olabilir (seyrek çarpım ya da deterministik olmayan toplama); fark raporlanır, K32 eşiği bu gürültüyü ölçer."}
# AYNI_SEED_SARTI: True ise fark çıkınca DUR. Fark çıkarsa Talha'nın söylemesiyle False yapılır (v1.8 madde 12 devam
# kuralı: fark raporlanır, K32 eşiği gürültüyü kapsar); model kodu ve sha256 değişmez.
GPU_AYNI_SEED_KONTROLU = False
AYNI_SEED_SARTI = {sart}
if GPU_AYNI_SEED_KONTROLU and OPTUNA_ADIM is None:
    from dataclasses import replace

    import torch
    _c = {{**CONFIG, "device": "cuda" if torch.cuda.is_available() else "cpu"}}
    _cu = np.arange(min(500, _veri.n_customers))
    _it = _veri.wd.pools["warm"].to_numpy()

    def _iki_epoch():
        m = model_kur(replace(_veri, wd=None), _c, SEED)      # model hedeflere erişemez (şablondaki gibi)
        k = [m.initial_loss()] + [m.fit_epoch(e) for e in (1, 2)]
        return np.array(k), np.asarray(m.score_batch(_cu, _it))

    (_k1, _s1), (_k2, _s2) = _iki_epoch(), _iki_epoch()
    _fark = float(np.abs(_s1 - _s2).max())
    print(f"cihaz={{_c['device']}}  kayıplar aynı={{np.array_equal(_k1, _k2)}}  skor en büyük fark={{_fark:.3g}}")
    if AYNI_SEED_SARTI:
        assert np.array_equal(_k1, _k2) and np.array_equal(_s1, _s2), "DUR: aynı seed GPU koşuları farklı"
'''


def ipynb_yaz(metin, ipynb_dosya):
    """`# %%` hücreli not defterini .ipynb'ye çevirir (baştaki belge metni markdown hücresi olur)."""
    import ast
    agac = ast.parse(metin)
    govde = "".join(metin.splitlines(keepends=True)[agac.body[0].end_lineno:])
    parca = ["# %%" + p for p in ("\n" + govde).split("\n# %%")[1:]]
    hucre = [{"cell_type": "markdown", "metadata": {}, "source": ast.get_docstring(agac).splitlines(keepends=True)}]
    hucre += [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
               "source": p.strip("\n").splitlines(keepends=True)} for p in parca]
    for n, h in enumerate(hucre):
        h["id"] = f"hucre-{n}"
    nb = {"cells": hucre, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    with open(ipynb_dosya, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write("\n")


def defter(ad, baslik, mod, kisa, ortak, ayar, k27, sart, tau=False, kip=False, hiz="GPU (T4) önerilir; smoke'ta CPU da yeterli."):
    """Bir modelin not defteri. ortak: gömülen öbür dosyalar (bağımlılık sırasıyla); sart: Hücre 2b birebir aynı olmalı."""
    ekstra = ""
    for f in ortak + [mod]:
        with open(f"{R}/hm_model/{f}.py", encoding="utf-8") as h:
            txt = h.read()
        ekstra += f'_DOSYA_{f.upper()} = {txt!r}\nPath("/kaggle/working/hm_model/{f}.py").write_text(_DOSYA_{f.upper()})\n'
    ice = "".join(f"import hm_model.{f}  # noqa: E402\n" for f in ortak)
    yen = "".join(f"importlib.reload(hm_model.{f})\n" for f in ortak)
    cfg = f"{{**{kisa}.BAZ, **{kisa}.VARYANTLAR[VARYANT]" + (', "kip": KIP' if kip else "") + (', "tau": TAU' if tau else "") + "}"
    ayar = (_UST + ayar + '''
VARYANT = "baz"              # Hücre 2 tek koşu (duman testi); ayar Hücre 3 (Optuna) ile yapılır
SEED = 42                    # K23: 42, 43, 44''' + ('''
TAU = 14.0                   # Hücre 2 için örnekleme τ'su (readout'ta yoktur; Optuna τ'yu kendisi arar)''' if tau else ""))
    blok = f'''# ---------------- {ad} (hm_model/{mod}.py) ----------------
{ice}import hm_model.{mod} as {kisa}  # noqa: E402

{yen}importlib.reload({kisa})
CONFIG = {cfg}   # params.json'a tam yapılandırma
K27_CONFIG = {k27}
model_kur = {kisa}.model_kur
# Hızlandırıcı: {hiz}'''
    metin = notebook(f"HM {ad} not defteri -- ortak şablon + hm_model/{mod}.py.\n\n" + baslik + READOUT_NOTU
                     + (TAU_NOTU if tau else "\nτ ve mevsim yoktur: zaman, alışveriş sırası ve yaş kovalarıyla girer."), ayar, blok, ekstra)
    metin += ayni_seed_hucre(sart) + optuna_hucre(mod, "KIP" if kip else "None")
    with open(f"{R}/kaggle_pasteable/HM_{ad}_kaggle.py", "w", encoding="utf-8", newline="\n") as f:
        f.write(metin)
    ipynb_yaz(metin, f"{R}/kaggle_notebooklari/HM_{ad}.ipynb")


READOUT_NOTU = ("\n\nPooled readout ağırlıkları ÖĞRENİLİR (hm_model/readout.py): a_j = softmax(qᵀ tanh(W v_j) + b[yaş kovası_j]),\n"
                "havuz = Σ a_j v_j, müşterinin son 50 tekil ürünü. W, q, b modelle birlikte öğrenilir: d = 64'te 4168, d = 128'de\n"
                "16520 ağırlık. exp(-yaş/τ) formülü yoktur. Eğitimde havuz yalnızca tahmin edilen alışverişten önceki günlerden\n"
                "kurulur; puanlanan ürün havuzdan çıkarılır. Her epoch'tan sonra ağırlık sayısı ve yaş ağırlıkları log'a yazılır.")
TAU_NOTU = ("\nτ yalnızca eğitim çiftlerinin örneklenmesindedir (baz 14, Optuna {7, 14, 28, 56} arar).")
os.makedirs(f"{R}/kaggle_notebooklari", exist_ok=True)
_CIFT = ["readout", "dizi", "zaman"]

defter("LightFM_dikkat", "KIP ile hibrit / id seçin; ayar hibrit kipte, id kipi hibritin seçimini kullanır (madde 6).\nBaz: d64, "
       "lr 2e-3, L2 1e-4, id_drop 0,2, BPR, batch 8192.", "lightfm_dikkat", "M", _CIFT + ["cold_s2", "lightfm"],
       'KIP = "hibrit"               # "hibrit" | "id"\nMODEL_ADI = f"lightfm_dikkat_{KIP}"\n'
       'COLD_SUPPORT = "S1" if KIP == "hibrit" else "S2"', '{"kip": KIP, "d": 8, "batch": 65536, "device": "cpu"}', False,
       tau=True, kip=True)
defter("MLP_dikkat", "Baz: d64, katmanlar [128, 64], dropout 0,2, lr 2e-3, L2 1e-4, id_drop 0,2, BPR, batch 8192.", "mlp_dikkat", "M",
       _CIFT + ["mlp"], 'MODEL_ADI = "mlp_dikkat"\nCOLD_SUPPORT = "S1"',
       '{"d": 8, "katmanlar": [16, 8], "batch": 65536, "device": "cpu"}', True, tau=True)
defter("LightGCN_dikkat", "Katman birleştirme ağırlıkları da öğrenilir (katman + 1 parametre; başlangıç 1 / (katman + 1)).\n"
       "Baz: d64, 2 katman, BPR, lr 1e-3, L2 1e-4, batch 8192.", "lightgcn_dikkat", "M", _CIFT + ["cold_s2", "lightgcn"],
       'MODEL_ADI = "lightgcn_dikkat"\nCOLD_SUPPORT = "S2"', '{"d": 8, "katman": 1, "batch": 65536, "device": "cpu"}', False, tau=True)
defter("GraphSAGE_dikkat", "Heterojen graf: müşteri-ürün (yalnızca eğitim dönemi) + ürün-özellik kenarları, BPR.\nBaz: d64, 2 katman, "
       "id_drop 0,2, L2 1e-4, Adam lr 1e-3, batch 8192. Cold ürün özellik kenarlarıyla puanlanır (S1).", "graphsage_dikkat", "M",
       _CIFT, 'MODEL_ADI = "graphsage_dikkat"\nCOLD_SUPPORT = "S1"', '{"d": 8, "katman": 1, "batch": 65536, "device": "cpu"}',
       False, tau=True)
defter("TwoTower", "KIP: \"featid\" (ayar bütçesi) | \"feat\" (kimliksiz, ablation A2; featid'in seçtiği ayarla).\nBaz: d64, sıcaklık "
       "0,1, id_drop 0,2, sampled softmax + logQ, AdamW lr 1e-3, wd 0,01, batch 2048.", "two_tower", "M", _CIFT,
       'KIP = "featid"               # "featid" | "feat"\nMODEL_ADI = f"two_tower_{KIP}"\nCOLD_SUPPORT = "S1"',
       '{"kip": KIP, "d": 16, "batch": 8192, "device": "cpu"}', True, tau=True, kip=True)
_DIZI = ("\nSonraki alışveriş gününün sepeti tahmin edilir; sampled softmax + logQ, 4096 negatif (K29, K30).\n"
         "Cold ürünler S2 ile puanlanır (K40, hm_model/cold_s2.py: en yakın 20 sıcak ürünün gömmelerinden).")
defter("SASRec", "Baz: d128, 2 katman, 2 kafa, dropout 0,2, AdamW lr 1e-3, wd 0,01, batch 128; son 50 olay." + _DIZI, "sasrec", "M",
       ["cold_s2", "readout", "dizi"], 'MODEL_ADI = "sasrec"\nCOLD_SUPPORT = "S2"', '{"d": 16, "katman": 1, "batch": 512, "device": "cpu"}', True)
defter("BERT4Rec", "Baz: d128, 2 katman, 2 kafa, p_mask 0,3, p_last 0,5, dropout 0,2, AdamW lr 1e-3, wd 0,01, batch 128; son 50 olay.\n"
       "Sepet maskesi (madde 12)." + _DIZI, "bert4rec", "M", ["cold_s2", "readout", "dizi"], 'MODEL_ADI = "bert4rec"\nCOLD_SUPPORT = "S2"',
       '{"d": 16, "katman": 1, "batch": 512, "device": "cpu"}', True)
defter("SRGNN", "Baz: d128, 1 GGNN adımı, son 20 olayın grafı, Adam lr 1e-3, wd 1e-5, batch 256." + _DIZI, "srgnn", "M",
       ["cold_s2", "readout", "dizi"], 'MODEL_ADI = "srgnn"\nCOLD_SUPPORT = "S2"', '{"d": 16, "batch": 1024, "device": "cpu"}', True,
       hiz="GPU (T4) gerekli; yavaş model.")


# ---------------- HM_Aciklama (v1.8 C-4: sadakat, anket malzemesi, demo) ----------------
def aciklama_defteri():
    dosyalar = ["sablon", "cold_s2", "readout", "dizi", "zaman", "lightgcn", "lightgcn_dikkat", "graphsage_dikkat", "aciklama"]
    gom = ""
    for f in dosyalar:
        with open(f"{R}/hm_model/{f}.py", encoding="utf-8") as h:
            gom += f'Path("/kaggle/working/hm_model/{f}.py").write_text({h.read()!r})\n'
    metin = f'''"""HM Açıklama not defteri (kural belgesi v1.8, madde 8-9) -- sadakat ölçümü, anket malzemesi, demo verisi.

Input olarak ekleyin: hm-v1-ana paketi; LightGCN-dikkat (ve GraphSAGE-dikkat) not defterinin son çıktısı (results:
tuning/*_optuna.csv ve hm-v1/{{model}}/val/{{seçilen varyant}}/ seed 42 koşusu); H&M yarışma verisi (articles.csv).
Model, Optuna tablosunda SEÇİLEN varyantın hm-v1 val seed 42 ağırlıklarıyla kurulur; test penceresi kullanılmaz.
ADIM:
  "anket"   : LightGCN-dikkat (önceden sabit anket modeli) ile 15 madde + 3 Latin kare formu -> anket/
  "sadakat" : graf silmesi; en yüksek c_j / en yüksek a_j / rastgele, eşlenik Wilcoxon -> sadakat/
  "demo"    : demo_verisi.json (yalnızca sunumda gösterilir, herkese açık yayınlanmaz)
Hata çıkarsa kodu düzeltmeye çalışmayın; ekran görüntüsünü Talha'ya atın.
"""

# %% [Hücre 1: ayarlar ve kod]
import sys
from pathlib import Path

ADIM = "anket"               # "anket" | "sadakat" | "demo"
N_SADAKAT = 1000             # sadakat müşteri sayısı (önceden: hedef 1000, en az 200)
N_MADDE = 15

Path("/kaggle/working/hm_model").mkdir(parents=True, exist_ok=True)
Path("/kaggle/working/hm_model/__init__.py").write_text("")
{gom}if "/kaggle/working" not in sys.path:
    sys.path.insert(0, "/kaggle/working")
import glob  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

import hm_model.aciklama as A  # noqa: E402
import hm_model.sablon as S  # noqa: E402

CIKTI = Path("/kaggle/working")
_art = sorted(glob.glob("/kaggle/input/**/articles.csv", recursive=True))
assert _art, "DUR: articles.csv yok; H&M yarışma verisini Add Input ile ekleyin"
_dev = "cuda" if torch.cuda.is_available() else "cpu"


def _yukle(model):
    kosu = A.secilen_kosu("/kaggle/input", model)
    m, veri, wd = A.modeli_yukle(kosu, "hm-v1-ana", device=_dev)
    print(f"{{model}}: {{kosu}}  cihaz={{_dev}}")
    return kosu, m, veri, wd


# %% [Hücre 2: adım]
if ADIM == "anket":
    kosu, m, veri, wd = _yukle("lightgcn_dikkat")
    ur = A.urun_tablosu(_art[0], pl.read_parquet(S.paket_bul("hm-v1-ana") / "item_index.parquet"))
    mal = A.anket_malzemesi(m, veri, ur, A.oneriler(kosu), n_madde=N_MADDE)
    (CIKTI / "anket").mkdir(exist_ok=True)
    (CIKTI / "anket" / "anket_malzemesi.json").write_text(json.dumps(mal, ensure_ascii=False, indent=1))
    for f in mal["formlar"]:
        (CIKTI / "anket" / f"form_{{f}}.md").write_text(A.form_metni(mal, f))
    print(f"{{len(mal['maddeler'])}} madde ({{mal['bakilan_musteri']}} müşteriye bakıldı) -> {{CIKTI / 'anket'}}")
elif ADIM == "sadakat":
    (CIKTI / "sadakat").mkdir(exist_ok=True)
    for model in ("lightgcn_dikkat", "graphsage_dikkat"):
        try:
            kosu, m, veri, wd = _yukle(model)
        except SystemExit as e:
            print(f"{{model}} atlandı: {{e}}")
            continue
        o = A.oneriler(kosu).filter(pl.col("rank") == 1)
        sec = np.random.default_rng(42).permutation(o.height)[:N_SADAKAT]
        ciftler = [(int(o["cust_idx"][int(k)]), int(o["item_idx"][int(k)])) for k in sec]
        df = A.sadakat(m, ciftler, wd.pools["warm"].to_numpy(), seed=42)
        df.write_csv(CIKTI / "sadakat" / f"{{model}}_silme.csv")
        t = A.sadakat_testi(df)
        t.write_csv(CIKTI / "sadakat" / f"{{model}}_wilcoxon.csv")
        print(model, df["u"].n_unique(), "müşteri")
        if df["atif_payi"].null_count() < df.height:                 # betimsel: skorun havuzdan gelen payı
            print("atıf payı (medyan):", round(float(df["atif_payi"].median()), 3))
        print(t)
elif ADIM == "demo":
    kosu, m, veri, wd = _yukle("lightgcn_dikkat")
    ur = A.urun_tablosu(_art[0], pl.read_parquet(S.paket_bul("hm-v1-ana") / "item_index.parquet"))
    d = A.demo_verisi(m, veri, ur, A.oneriler(kosu, n=10))
    (CIKTI / "demo_verisi.json").write_text(json.dumps(d, ensure_ascii=False, indent=1))
    print("demo_verisi.json yazıldı")
else:
    raise ValueError("ADIM: anket | sadakat | demo")
'''
    with open(f"{R}/kaggle_pasteable/HM_Aciklama_kaggle.py", "w", encoding="utf-8", newline="\n") as f:
        f.write(metin)
    ipynb_yaz(metin, f"{R}/kaggle_notebooklari/HM_Aciklama.ipynb")


aciklama_defteri()


# ---------------- HM_Tablolar (v1.8 madde 5; K37) ----------------
def tablolar_defteri():
    gom = ""
    for f in ["sablon", "optuna_ayar", "tablolar"]:
        with open(f"{R}/hm_model/{f}.py", encoding="utf-8") as h:
            gom += f'Path("/kaggle/working/hm_model/{f}.py").write_text({h.read()!r})\n'
    metin = f'''"""HM Tablolar not defteri (kural belgesi v1.8 madde 5; K37) -- sonuç tabloları yalnızca Input'taki sonuç klasörlerinden.

Input olarak ekleyin: test paketi (hm-v1-2019 ya da hm-v1-ana) ve her modelin not defterinin son çıktısı (results).
Esas değer seed ortalaması; eşlenik kullanıcı-küme bootstrap (2000 tekrar, %95, seed 0); Holm yalnızca önceden yazılı
onaylayıcı ailede (her model − R4, LightGCN-dikkat − ALS, GraphSAGE-dikkat − ALS, zamansal − standart graf).
R1–R4 paketin kendi puanlayıcısıyla burada hesaplanır. Metrik: next_distinct, T1, NDCG@10.
Bir modelin test sonucu yoksa DUR (eksik model sessizce atlanmaz; MODELLER'den çıkarıp nedenini rapora yazın).
"""

# %% [Hücre 1: ayarlar ve kod]
import sys
from pathlib import Path

DONEM = "2019"               # "2019" (birincil) | "2020" (ikincil)
MODELLER = ["als", "funksvd", "itemknn", "lightfm_dikkat_hibrit", "lightfm_dikkat_id", "mlp_dikkat",
            "lightgcn_dikkat", "graphsage_dikkat"]   # ekler yetiştiyse: two_tower_featid, sasrec, bert4rec, srgnn

Path("/kaggle/working/hm_model").mkdir(parents=True, exist_ok=True)
Path("/kaggle/working/hm_model/__init__.py").write_text("")
{gom}if "/kaggle/working" not in sys.path:
    sys.path.insert(0, "/kaggle/working")
import polars as pl  # noqa: E402

import hm_model.tablolar as T  # noqa: E402

# %% [Hücre 2: tablolar]
KOK = "/kaggle/input"
PAKET, SID = ("hm-v1-2019", "hm-v1-2019") if DONEM == "2019" else ("hm-v1-ana", "hm-v1")
kod = T.kod_tutarliligi(KOK, MODELLER)          # bütün koşular aynı şablon/model kodundan mı (değilse DUR)
print("kod tutarlı:", kod["n_kosu"], "koşu, şablon", str(kod["template_sha256"])[:12])
tablo = dict(T.referans_kullanici(PAKET, "test"))
ozet = []
for m in MODELLER:
    v = T.secilen_varyant(KOK, m)
    tablo[m], _s = T.model_kullanici(KOK, SID, m, "test", v)
    ozet.append(T.kosu_ozeti(KOK, SID, m, "test", v))
try:
    graf = T.graf_karsilastirmasi(KOK)
except SystemExit as e:
    print("graf karşılaştırması yok:", e)
    graf = None
sonuc = T.sonuc_tablosu(tablo, MODELLER, graf)
ort = pl.DataFrame([{{"ad": k, "n": v.height, "ndcg10_seed_ort": float(v["deger"].mean())}} for k, v in tablo.items()])
Path("/kaggle/working/tablolar").mkdir(exist_ok=True)
sonuc.write_csv(f"/kaggle/working/tablolar/karsilastirma_{{DONEM}}.csv")
ort.write_csv(f"/kaggle/working/tablolar/ortalamalar_{{DONEM}}.csv")
# liste sütunları (seedler, epoch, gpu) "42,43,44" metnine: polars listeyi Utf8'e çeviremez (sürümden bağımsız)
kosular = [{{k: (",".join(map(str, v)) if isinstance(v, list) else v) for k, v in o.items()}} for o in ozet]
pl.DataFrame(kosular).with_columns(pl.all().cast(pl.Utf8)).write_csv(f"/kaggle/working/tablolar/kosular_{{DONEM}}.csv")
pl.Config.set_tbl_rows(100)
print(ort)
print(sonuc.filter(pl.col("tur") == "onaylayici"))
'''
    with open(f"{R}/kaggle_pasteable/HM_Tablolar_kaggle.py", "w", encoding="utf-8", newline="\n") as f:
        f.write(metin)
    ipynb_yaz(metin, f"{R}/kaggle_notebooklari/HM_Tablolar.ipynb")


tablolar_defteri()
