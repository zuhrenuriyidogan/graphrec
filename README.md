# GraphRec -- H&M veri hattı (Aşama 1-5)

H&M Personalized Fashion Recommendations verisinden, "H&M Projesi: Donmuş Kurallar ve İş Planı"
belgesine (`HM_Donmus_Kurallar_ve_Is_Plani (1).md`, kurallar K1-K56) uygun **veri paketlerini**
üreten kod. Modeller (Aşama 6+) bu paketleri kullanır; kimse kendi veri kopyasını üretmez (K48).

| Aşama | Ne üretir | Durum |
|---|---|---|
| 1 | Ham veri (sabit HF revision + sha256), örneklem, `item_index`, `item_static`, `cust_static` | tamam |
| 2 | Olay tablosu, `cv1/cv2/val/test` pencereleri, `blocks_train`, `item_dyn`, `targets` | tamam |
| 3 | Metrikler, top-20 yardımcısı, tek puanlayıcı, R1-R4 referansları | tamam |
| 4 | 30 kontrollük sızıntı denetimi, enjeksiyon testi, birim testleri | smoke, tune, v1: **30/30** |
| 5 | Yayın paketleri `hm-v1-smoke` (%1), `hm-v1-tune` (%10), `hm-v1` (%20); 2019 test paketleri `hm-v1-smoke-2019`, `hm-v1-2019` (v1.8) | dördü de Kaggle'da (Public; 2019: `hm-v1-2019-paket`), Kaggle'dan indirilip `SHA256SUMS` ile doğrulandı |
| 6-9 | Ortak model şablonu (`hm_model/sablon.py`), Optuna (`hm_model/optuna_ayar.py`), açıklama ve tablolar | Kural belgesi **v1.8** ([`DEGISIKLIKLER_v1.8.md`](DEGISIKLIKLER_v1.8.md)): kod hataları düzeltildi, **bütün eski koşular geçersiz, hepsi baştan**. Kod ve testler hazır; smoke doğrulama turu bütün gruplarla geçti ([`sonuclar/DUMAN_TURU_v1.8.md`](sonuclar/DUMAN_TURU_v1.8.md)); v1.8 ön kaydı 19 Aralık'ta danışmanca onaylandı; Faz 2 kodu `faz2-s2` etiketinde (`main`'de); Faz 2 duman testi ve `olcum` 21 Aralık'ta başladı; zamansal graf düzeltmesi (madde 15) sonrası LightGCN-dikkat ve GraphSAGE-dikkat'in duman testi ve `olcum`'u yinelendi; bütçe kararı 22 Aralık'ta verildi (**N = 8**, cv1/cv2 tek seed; ekler 26 Aralık kotasıyla; GraphSAGE-dikkat ekip sunucusunda; `DEGISIKLIKLER_v1.8.md` §17, §20), Faz 3 (`ayar` → `ana`) sürüyor; `ana` sonrası karışım. Ekip kılavuzu: [`kaggle_notebooklari/KILAVUZ.md`](kaggle_notebooklari/KILAVUZ.md). Eski sonuçlar [`eski_dosyalar/`](eski_dosyalar/) altında arşivli |

Ayrıntılı kararlar ve sonuçlar: [`özet.md`](özet.md). Çalışma kuralları: [`AGENTS.md`](AGENTS.md).

**23 Aralık:** sıra `ana` → karışım (`HM_Karisim`, §21) → seçim dosyaları commit → testler (planlanan 26 Aralık; bütün modeller daha erken biterse 24–25 Aralık). Kimin ne yapacağı ve adım adım anlatım: `kaggle_notebooklari/KILAVUZ.md`, "Şimdi ne yapılacak". MLP-dikkat `ana` bitti (`sabit_epoch = 2`); SR-GNN `ayar` bitti. `HM_Karisim` Kaggle'da henüz koşulmadı.

**23 Aralık (öğleden sonra):** sonuç dalları `main`'de (`sonuclar/{model}_v1.8/`). ALS, FunkSVD, GraphSAGE-dikkat: `ana` + karışım (val/cv) tamam; SR-GNN: `ana` + karışım tamam (`sabit_epoch = 8`); MLP-dikkat: `ana` tamam (`sabit_epoch = 2`), karışım koşuyor; LightFM-dikkat hibrit: `ana` tamam (`sabit_epoch = 15`), `id` kipinin `ana`'sı sürüyor. LightGCN, SASRec, BERT4Rec, Two-Tower için depoda yeni sonuç yok. ALS, FunkSVD, GraphSAGE-dikkat, SR-GNN ve modelsiz seçim dosyaları `config/`'te (MLP ve LightFM bekliyor); sabit epoch'lar testten önce commit edilecek. Test açılmadı.

---

## 1. Depo yapısı

```
hm_pipeline/                 veri hattının kodu (Python paketi)
  config.py                    sabitler (HF revision, kademeler, pencereler, K12/K13 seçimleri)
  download.py                  K1: sabit revision ile indirme + sha256 doğrulama
  item_tables.py               K5/K12: item_index, item_static (Unknown/Undefined -> 0)
  customer_tables.py           cust_static
  sampling.py                  K2: %1 / %10 / %20 / %100 örneklem
  run_stage1.py                Aşama 1 komutu
  events.py, windows.py        Aşama 2: olaylar (K3/K4), blocks_train, item_dyn (K13), targets
  run_stage2.py                Aşama 2 komutu
  refs.py                      Aşama 3 madde 4-5: R1-R4 referansları (K38)
  sizinti_denetimi.py          Aşama 4: 30 kontrol + enjeksiyon testi
  package.py                   Aşama 5: paket hazırlığı
  fingerprint.py               içerik hash'leri
rec_eval_hm.py               metrikler (K15) ve tie_key (K17)
topk_helper_hm.py            top-20 üretimi (K16)
score_predictions_hm.py      tek puanlayıcı (K18 sert kurallar, K19 manifest)
kaggle_pasteable/            Kaggle not defterine yapıştırılacak tek dosya kopyalar (aynı mantık)
  HM_Asama1_kaggle.py ... HM_Asama5_kaggle.py
hm_model/sablon.py           Aşama 6-9: modelden bağımsız ortak şablon (veri, K21-K28, maske, top-20, puanlama, kayıt)
hm_model/lightgcn.py         LightGCN (Bölüm 3, model 6), PyTorch
hm_model/als.py              ALS (Bölüm 3, model 1), implicit (CPU)
hm_model/lightfm.py          LightFM-tarzı (Bölüm 3, model 2): hibrit ve id kipi, PyTorch
hm_model/mlp.py              MLP (NCF-tarzı; danışmanın istediği ek model, Bölüm 3 dışı), PyTorch
hm_model/readout.py          öğrenilen pooled readout (bütün modellerin havuz ağırlıkları; DEGISIKLIKLER_v1.7.md)
hm_model/funksvd.py, itemknn.py   v1.8 klasik modelleri (CPU)
hm_model/aciklama.py         atıf, graf silmesiyle sadakat, anket malzemesi, demo verisi (v1.8)
hm_model/tablolar.py         seed ortalaması, K37 eşlenik bootstrap, Holm (v1.8)
hm_model/dizi.py             gün sepetleri, son 50 tekil ürün ve yaşları, dizi modellerinin kaybı (K29, K30)
hm_model/zaman.py            çift tabanlı modellerin ortak kodu: τ örneklemesi, mevsim, havuzun içeriği, puanlama
hm_model/lightfm_dikkat.py, mlp_dikkat.py, lightgcn_dikkat.py   ana model + öğrenilen readout
hm_model/graphsage_dikkat.py, two_tower.py                      öbür çift tabanlı modeller (öğrenilen readout)
hm_model/sasrec.py, bert4rec.py, srgnn.py                       dizi modelleri (öğrenilen readout)
kaggle_notebooklari/         Kaggle'a Import edilecek .ipynb'ler (sekiz model + HM_Aciklama + HM_Tablolar) ve KILAVUZ.md
hm_model/optuna_ayar.py      Optuna ile ayar -> K33 -> Aşama 8 -> test (Ekip kararları madde 10)
hm_pipeline/onisleme_raporu.py   ONISLEME_RAPORU.md: ham veri -> örneklem -> olaylar -> pencereler, denge, denetim
ONISLEME_RAPORU.md           ön işleme öncesi/sonrası (%20 paketi)
requirements-model.txt       model tarafı bağımlılıkları (torch, scipy, implicit)
kaggle_pasteable/uret_model_defterleri.py   hm_model/*.py değişince model not defterlerini yeniden üretir
araclar/dogrula_tur.py       smoke doğrulama turu: not defterlerini yerelde, smoke paketlerinde adım adım koşar
sonuclar/                    v1.8 koşularının model başına sonuç belgeleri (sonuç dosyaları repoda değil)
eski_dosyalar/               eski koşuların arşivi (1. bulgu ve v1.7 Optuna turu); kullanılmaz
kullanici_calismasi/         anket protokolü, onam metni ve analiz kodu (v1.8)
demo/index.html              demo_verisi.json'u yerelde gösteren sayfa (yalnızca sunumda)
YOL_HARITASI.md              Aşama 6-12: kalan işler, ortak araçların durumu
unit_tests/                  birim testleri (258 test; şablon testleri hm-v1-smoke paketi, LightGCN testleri PyTorch ister)
```

Veri repoda **değildir** (~3,7 GB ham veri). Yerelde `~/hm_data/` altında tutulur:
`raw/` (ham CSV), `stage1/`, `stage2/{smoke,tune,v1,smoke-2019,v1-2019}/`, `packages/` (yayın paketleri).

## 2. Yerelde çalıştırma

Komutlar repo kökünden çalıştırılır (kökteki Aşama 3 dosyaları adıyla import edilir).

```bash
pip install -r requirements-stage1.txt
python -m pytest unit_tests/                       # 258 test (Aşama 1-4: 46)

# Aşama 1 (ilk seferde ham veriyi indirir ve doğrular)
python -m hm_pipeline.run_stage1 --data-dir ~/hm_data/raw --out-dir ~/hm_data/stage1 \
    --revision acde210b0090be673abdba5f989c48925c856f78

# Aşama 2 (her kademe için; v1'de sıcak havuz sapması açıklandığı için --accept-deviation)
python -m hm_pipeline.run_stage2 --data-dir ~/hm_data/raw --stage1-dir ~/hm_data/stage1 \
    --out-dir ~/hm_data/stage2 --tier smoke
python -m hm_pipeline.run_stage2 ... --tier v1 --accept-deviation

# Aşama 3 madde 4-5: referanslar
python -m hm_pipeline.refs --stage1-dir ~/hm_data/stage1 --stage2-dir ~/hm_data/stage2 --tier v1

# Aşama 4: sızıntı denetimi (rapor: ~/hm_data/stage2/{tier}/sizinti_denetimi_cikti.txt)
python -m hm_pipeline.sizinti_denetimi --data-dir ~/hm_data/raw --stage1-dir ~/hm_data/stage1 \
    --stage2-dir ~/hm_data/stage2 --tier v1

# Aşama 5: paket (denetim 30/30 değilse durur)
python -m hm_pipeline.package --stage1-dir ~/hm_data/stage1 --stage2-dir ~/hm_data/stage2 \
    --out-dir ~/hm_data/packages --tier v1

# v1.8: 2019 birincil test paketi (pencereler 364 gün geri; refs adımı yok)
python -m hm_pipeline.run_stage2 ... --tier v1 --donem 2019
python -m hm_pipeline.sizinti_denetimi ... --tier v1 --donem 2019
python -m hm_pipeline.package ... --tier v1 --donem 2019        # -> packages/hm-v1-2019
```

## 3. Kaggle'da çalıştırma

Aynı not defterinde, sırayla, her dosyanın tamamını bir hücreye yapıştırın. Not defteri ayarlarında
**Internet açık** olmalı (Hugging Face'ten indirme için).

| Sıra | Dosya | Süre (yaklaşık) | Son satırlarda beklenen |
|---|---|---|---|
| 1 | `HM_Asama1_kaggle.py` | indirme dahil birkaç dk | `item_static_hash = fa340c025785…` |
| 2 | `HM_Asama2_kaggle.py` | 1-2 dk | v1 test: `hedef müşteri=12575 yeni müşteri=1079 … sıcak havuz=92769` |
| 3 | `HM_Asama3_kaggle.py` | 1-2 dk | `scorer_sha256 = 09fc22f7dcd7…`, R2 için `W=14` |
| 4 | `HM_Asama4_kaggle.py` | 15-30 dk (3 paket) | her paket için `SONUÇ: 30 geçti, 0 başarısız, 0 beklemede` |
| 5 | `HM_Asama5_kaggle.py` | 1-2 dk (+ yükleme) | `SHA256SUMS hatalı satır = 0` (×3), `46 passed`; `PUBLISH = True` ile Dataset'ler oluşur |

Aşama 2-4 smoke, tune ve v1'i (ve 2019 için smoke ile v1'i) birlikte çalıştırır; Aşama 5 2019 paketlerini de üretir. Not defteri yeniden başlarsa `/kaggle/working`
silinir; 1'den başlayın. Uzun sürdüğü için **Save Version → Save & Run All (Commit)** ile arka planda
çalıştırmak da mümkündür.

## 4. Paketler (Aşama 5)

Her paket Bölüm 7.2 düzenindedir:

```
hm-v1/
  README.md  config_hm_v1.json  SHA256SUMS
  rec_eval_hm.py  topk_helper_hm.py  score_predictions_hm.py
  sizinti_denetimi_hm.py  sizinti_denetimi_cikti.txt  unit_tests/  hm_pipeline/
  item_index.parquet  item_static.parquet  cust_static.parquet  customer_index.parquet
  events.parquet  events_stats.txt  window_stats.json
  cv1/ cv2/ val/ test/      blocks_train.parquet, targets.parquet, item_dyn.parquet
  refs/                     refs_{cv1,cv2,val,test}.csv, refs_new_customer.csv
```

| Paket | Müşteri | Olay | Boyut | Denetim |
|---|---|---|---|---|
| `hm-v1-smoke` | 13.624 | 280.462 | 23 MB | 30/30 |
| `hm-v1-tune` | 136.872 | 2.842.634 | 156 MB | 30/30 |
| `hm-v1` | 274.008 | 5.699.733 | 303 MB | 30/30 |
| `hm-v1-smoke-2019` | 13.624 | (aynı olaylar) | 16 MB | 30/30 (2019 tarihleri) |
| `hm-v1-2019` | 274.008 | (aynı olaylar) | 191 MB | 30/30 (2019 tarihleri) |

2019 paketlerinde `refs/` yoktur (R1-R4 `HM_Tablolar`'da testle birlikte hesaplanır, W = 14) ve puanlayıcı paketin
kendi kopyasıdır (yalnızca `WINDOWS` farklı; K18 paketin kendi sha256'sına bakar).

Boyutlar MB (10⁶ bayt) cinsindendir. Puanlayıcı sha256 (üç pakette aynı): `09fc22f7dcd7cb2fd5969633cbae16205aa233797b3284d6e6c55cafd01cf7d3`

## 5. Paketleri Kaggle Dataset olarak yayınlama

**Yayınlanan Dataset'ler (Public):** `zhrenurydoan/hm-v1-smoke`, `zhrenurydoan/hm-v1-tune`,
`zhrenurydoan/hm-v1-ana` (= `hm-v1`), `zhrenurydoan/hm-v1-2019-paket` (2019 birincil test paketi; zip içinde
`hm-v1-2019/` klasörü). Dördünün de bütün dosyaları Kaggle'dan indirilip `SHA256SUMS` ile doğrulandı, içerikleri
yereldeki paketlerle aynı. Not defterinde **Add Input** ile eklenir ve
`/kaggle/input/datasets/zhrenurydoan/<url-adı>/` altına bağlanır. Aşağıdaki adımlar yeniden yayın
(ör. `hm-v1.1`) gerekirse diye duruyor.

Her paket için **ayrı bir Dataset** oluşturulur. İki yol vardır; ikisi de aynı veriyi üretir
(parquet dosyaları bayt bayt aynıdır).

### A) Kaggle not defterinde üretip oradan yayınlama

1. kaggle.com → profil → **Settings → API → Create New Token** (kaggle.json iner).
2. Yeni not defteri → ayarlar: **Internet on** (telefon doğrulaması gerekir).
3. Not defteri menüsü **Add-ons → Secrets**: `KAGGLE_USERNAME` ve `KAGGLE_KEY` ekle
   (değerler kaggle.json'da), ikisini de bu not defterine bağla.
4. `HM_Asama1_kaggle.py` … `HM_Asama5_kaggle.py` dosyalarını sırayla ayrı hücrelere yapıştırıp çalıştır
   (bölüm 3'teki beklenen çıktıları kontrol et).
5. Aşama 5'in son hücresinde `PUBLISH = True` yapıp yalnızca o hücreyi tekrar çalıştır.
   `hm-v1-smoke`, `hm-v1-tune`, `hm-v1` hesabında **Private** Dataset olarak oluşur.
6. Her Dataset → **Settings → Sharing** → ekip üyelerini **Can edit** ile ekle.

### B) Yerelde üretilmiş paketleri web arayüzüyle yükleme

1. Paketi doğrula:
   ```bash
   cd ~/hm_data/packages/hm-v1 && shasum -a 256 -c SHA256SUMS --quiet && echo tamam
   ```
2. kaggle.com → sol menü **Datasets** → **+ New Dataset**.
3. `~/hm_data/packages/hm-v1` klasörünün **içindeki her şeyi** (klasörler dahil) yükleme alanına sürükle.
   Kaggle klasör yapısını korur.
4. Başlık ve URL 6-50 karakter olmalı. Başlık: `hm-v1 H&M %20 paket` (smoke: `hm-v1-smoke H&M %1 paket`,
   tune: `hm-v1-tune H&M %10 paket`). URL: `hm-v1-smoke`, `hm-v1-tune` ve **`hm-v1-ana`** (`hm-v1` 5 karakter;
   paketin adı içeride yine `hm-v1`).
5. Görünürlük: **Private**. **Create**'e bas; yükleme ve işleme birkaç dakika sürer.
6. Dataset sayfası → **Settings → Sharing** → ekip üyelerini **Can edit** ile ekle.
7. Diğer iki paket için 1-6'yı tekrarla.

### Komut satırıyla (isteğe bağlı)

```bash
pip install kaggle      # kaggle.com → Settings → API → Create New Token -> ~/.kaggle/kaggle.json
kaggle datasets init -p ~/hm_data/packages/hm-v1
# oluşan dataset-metadata.json içinde: "title": "hm-v1 H&M %20 paket", "id": "<kullanıcı-adı>/hm-v1-ana"
kaggle datasets create -p ~/hm_data/packages/hm-v1 --dir-mode zip
```

### Yayından sonra (herkes)

1. Not defterinde **Add Input → Datasets → Your Datasets** (ya da paylaşılanlar) → `hm-v1-ana` (ve/veya smoke, tune).
2. Doğrulama hücresi (Kaggle'ın bağlama yolu değişebildiği için klasör glob ile bulunur):
   ```python
   import glob, os, subprocess
   PAKET = "hm-v1-ana"   # Kaggle URL adı: hm-v1-smoke / hm-v1-tune / hm-v1-ana
   d = os.path.dirname([p for p in glob.glob("/kaggle/input/**/SHA256SUMS", recursive=True)
                        if os.path.basename(os.path.dirname(p)) == PAKET][0])
   print(d)
   print(subprocess.run(["sha256sum", "-c", "SHA256SUMS", "--quiet"], cwd=d).returncode == 0 and "tamam")
   ```
3. Puanlayıcı sha256'sının `09fc22f7dcd7…` olduğunu kontrol et (`config_hm_v1.json` → `package.scorer_sha256`).

Bir hata bulunursa düzeltme `hm-v1.1` olarak yayınlanır; eski paketle alınmış sonuçlar karıştırılmaz (K49).

## 6. Model yazma (Aşama 6-9): ortak şablon

Ekip Kaggle'da yalnızca `kaggle_notebooklari/HM_*.ipynb` not defterlerini Import eder ve
`kaggle_notebooklari/KILAVUZ.md`'deki izinli satırları değiştirir (hangi hesabın hangi modeli koşacağı, paketler ve
adımlar orada). ALS, FunkSVD ve ItemKNN yerel CPU'da `python3 -m hm_model.optuna_ayar` ile koşulur.

Yeni bir model `hm_model/<ad>.py` olarak yazılır (`ModelArayuzu`: `epoch_based`, `loss_type`, `initial_loss()`,
`n_softmax_classes()`, `fit_epoch(epoch)`, `score_batch(cust_idx, item_idx)` (numpy skor matrisi),
`get_state()` / `set_state()`; `BAZ`, `VARYANTLAR`, `ARAMA_ALANI`) ve not defteri
`kaggle_pasteable/uret_model_defterleri.py`'ye eklenip üretilir.

Şablonun yaptıkları: paketi bulur ve puanlayıcı sha256'sını doğrular (K18); kesim kontrolleri (K26);
epoch 0 kontrolü (K25); en fazla 200 epoch ve 10 epoch sabırla erken durdurma, en iyi ağırlıkları geri yükleme
(K21); sabit tohumlu 5.000 müşterilik doğrulama örneği (K22); süre bütçesi (K24); maskeler ve havuzlar
puanlayıcıdan (K8, K9); top-20 ortak `topk_helper_hm` ile (K16, K17); metrikler yalnızca puanlayıcıdan (K18);
manifest (K19); test penceresi `TEST_ONAY` olmadan çalışmaz (K6); `sorgu_ani_testi` (K27). Modele hedefler
verilmez (`veri.wd = None`).

Şablonun kendi testlerindeki popülerlik modeli (`S.PopulerlikModeli`) `refs_val.csv`'deki R1/R2 değerlerini
**farksız** üretir (smoke'ta `cv1`, `cv2`, `val`; v1'de `val` ölçüldü; smoke / `val` / `next_distinct` / T1 için
R2 NDCG@10 = 0,016275). Bilinçli hatalı modeller (test penceresi, yanlış ilk kayıp, NaN/şekil
hatası, hedef haftasını diskten okuyan model) testlerde durdurulur. v1'de tam pencere puanlaması ≈ 1,6 GB
bellek ve ≈ 3 dk; epoch başına doğrulama ≈ 7 sn (5.000 müşteri).

Sonuç dosyaları `/kaggle/working/results/{paket}/{model}/{pencere}/{varyant}/` altında, adlarında `_seed{seed}` ile
(Bölüm 11 dosyaları; seed'ler Aşama 11'de birleştirilir). `paket` = sample_id (hm-v1-smoke | hm-v1-tune | hm-v1):
ayar, K33 doğrulaması ve asıl koşular üst üste yazılmaz. Her modelin `VARYANTLAR`'ında `baz_tekrar` (K32) vardır.
`params_seed*.json` içinde `code` (şablon ve model dosyasının sha256'sı; run_manifest'te de) ve modelin gerçek
cihazı (`device`) bulunur.

**Ayar (Aşama 7):** `hm_model/optuna_ayar.py` her modele 20 Optuna denemesi (deneme 0-1 baz, eşik =
max(|baz − baz tekrarı|, 0,001)), K33 doğrulaması, Aşama 8 ve test; `tuning/{model}_optuna.csv`. Not defterinde
Hücre 3 (`OPTUNA_ADIM`). Not defterlerinde Hücre 2b: ilk denemeden önce GPU'da aynı seed kontrolü
(`GPU_AYNI_SEED_KONTROLU = True`; CPU'da bütün modellerde iki koşu birebir aynı, GPU'da fark raporlanır). Eski 6 koşuluk sabit tarama `eski_dosyalar/` altında arşivlidir.

**LightGCN** (zamansız sürüm, kayıt; yeni koşular LightGCN-dikkat ile): not defteri kaldırıldı (git geçmişinde), model `hm_model/lightgcn.py` (`VARYANT` ile Bölüm 3
varyantları). Smoke'ta ilk BPR kaybı 0,6865 (ln 2 = 0,6931, K25), K27 testi küçük yapılandırmayla geçer,
ağırlıklar `best_seed{s}.pt`. GPU (T4) önerilir; CPU'da smoke epoch'u ≈ 18 sn.

**ALS:** `hm_model/als.py`, yerel CPU'da `python3 -m hm_model.optuna_ayar ... --model als` (`implicit` gerekir).
Güven `1 + α·w`, `w = exp(−yaş_gün/τ)`; **yaş_gün = çiftin eğitimdeki son alışverişinden kesime gün** (belge
tanımlamıyor, ekip kararı). Epoch yok; iterasyon sayısı ayar parametresi (K21).

**LightFM** (zamansız sürüm, kayıt; yeni koşular LightFM-dikkat ile): not defteri kaldırıldı (git geçmişinde), model `hm_model/lightfm.py` (`KIP = "hibrit"` ya da
`"id"`, ikisi de koşulur). Hibrit ürün vektörü = kimlik + ürün tipi + departman + bölüm + renk grubu + desen
gömmeleri (`item_static` `*_idx`); eğitimde kimlik kısmı `id_drop` olasılığıyla düşer, cold ürün yalnızca
özelliklerle puanlanır (S1, K39). id kipi cold ürüne −1e9 verir (taban model, değişmez; LightFM-dikkat id S2 kullanır). BPR, batch 8192, Adam (belge
batch/optimizer tanımlamıyor, ekip kararı). Smoke: ilk kayıp 0,695 / 0,693 (K25), K27 iki kipte geçer.

**MLP (ek model, danışman isteği):** `hm_model/mlp.py` (zamansız sürüm; not defteri kaldırıldı, MLP-dikkat'in taban sınıfı). LightFM
hibritle aynı girdi ve eğitim (kimlik + 5 özellik gömmesi, id_drop, BPR, batch 8192, Adam, cold S1); tek fark skor:
`MLP([müşteri ; ürün])` + ürün sapması. Puanlama parça parça (ilk katman ayrık; GPU belleği < 1 GB), dropout
yalnızca eğitimde; GPU'da deterministik algoritmalar açık (aynı seed iki koşuda birebir aynı). L2 yalnızca
gömmelere, MLP ağırlıklarını dropout düzenler. Zamansız MLP'nin v1.7 Optuna koşusu arşivde (`eski_dosyalar/sonuclar/optuna_v1.7/MLP.md`, v1.8'de geçersiz); yeni koşular `--model mlp_dikkat` ile.
Smoke (val, baz, seed 42): ilk kayıp 0,694 (K25), en iyi epoch 9, K27 geçer. RTX 4060'ta epoch + doğrulama:
tune ≈ 12 + 14 sn, v1 ≈ 19 + 14 sn. 1. bulgu (eski sabit tarama, arşiv): test NDCG@10 0,00559
(`eski_dosyalar/sonuclar/MLP.md`).

**Öğrenilen readout ve zaman (Ekip kararları madde 11, 14).** ALS dışındaki her modelde müşterinin son 50 tekil ürünü tek
vektörde toplanır ve **ağırlıklar öğrenilir**: `softmax(qᵀ tanh(W v_j) + b[yaş kovası])` (`hm_model/readout.py`; d 64'te 4168,
d 128'de 16520 ağırlık). `exp(−yaş/τ)` formülü yoktur; b sıfırdan başlar, yakın alımın önemini model veriden bulur. Eğitimde
havuza yalnızca tahmin edilen alışverişten önceki günler girer, puanlanan ürün havuzdan çıkarılır.

| Model | Müşteri temsili | τ (örnekleme) | Mevsim |
|:---|:---|:---|:---|
| LightFM-dikkat (hibrit / id) | kimlik + havuz | var | hibritte |
| MLP-dikkat | kimlik + havuz, skor MLP'den | var | var |
| LightGCN-dikkat | graf temsili + havuz; katman ağırlıkları da öğrenilir | var | yok |
| GraphSAGE-dikkat | graf temsili + havuz (müşteri-ürün-özellik grafı) | var | var |
| Two-Tower (featid / feat) | havuz + geçmiş uzunluğu | var | var |
| SASRec, BERT4Rec, SR-GNN | kodlayıcı çıktısı + havuz | yok (alışveriş sırası) | yok |

τ yalnızca eğitim çiftlerinin ne sıklıkta seçileceğini belirler (baz 14, Optuna {7, 14, 28, 56}). Mevsim, skora ay × ürün özelliği
terimi ekler (tahminde ay = cut + 3 gün). Dizi modelleri gün sonu pozisyonunda sonraki alışveriş gününün sepetini tahmin eder:
sampled softmax + logQ, 4096 negatif (K29), hedef sepetinin öbür ürünleri maskeli (K30); BERT4Rec sepet düzeyinde maskeler.
Softmax modellerinde K25 referansı ln(sıcak ürün sayısı)'dır. Not defterleri `kaggle_notebooklari/HM_*.ipynb`; koşu
`python -m hm_model.optuna_ayar <adım> --model lightfm_dikkat|mlp_dikkat|lightgcn_dikkat|graphsage_dikkat|two_tower|sasrec|bert4rec|srgnn`. Ayar henüz koşulmadı.

**Cold ürünler (eğitimde hiç satılmamış):** S1'li modeller (LightFM-dikkat hibrit, MLP-dikkat, GraphSAGE-dikkat,
Two-Tower) ürünü özellikleriyle puanlar. ID'ye bağlı modeller (ALS, FunkSVD, ItemKNN, LightFM-dikkat id, LightGCN-dikkat,
SASRec, BERT4Rec, SR-GNN) **S2** kullanır (K40, `hm_model/cold_s2.py`; v1.8 madde 14; ekip kararıyla 21 Aralık'ta `main`'e birleştirildi, danışmana bildirildi).
- Cold ürünün vektörü, özellik uzayında ona en yakın 20 sıcak ürünün vektörlerinin ağırlıklı ortalamasıdır.
  Benzerlik `item_static`'in 11 kategorik sütununun kosinüsüdür. Ağırlık softmax(sim/0,1), norm komşuların ortalamasına
  eşitlenir.
- S2 yalnızca tam havuz (T3) puanlanırken kurulur. Eğitimi ve T1'i değiştirmez.
- İstisna (madde 15): zamansal grafta ilk satışı son 7 günde olan ürünler eğitimde hiç geçmez; GraphSAGE-dikkat ve LightGCN-dikkat bunları tahminde cold gibi puanlar (kenar yok; GraphSAGE S1, LightGCN S2, LightGCN'de T1'de de).
- Taban modeller `lightgcn.py` ve `lightfm.py` (id) cold ürüne hâlâ −1e9 verir; bu dosyalar koşulmaz.

**T2 ek analizi:** `python3 -m hm_model.cold_t2 --paket <paket> --sonuclar <sonuçlar> --pencere test --modeller <m> …`
- Modellerin yalnızca cold hedeflerdeki başarısını ölçer: K10'un alt sınırı (tam havuz), K42 üçlüsü, önerilerin cold payı.
- Puanlayıcı değişmez; betik koşuların `predictions_top20_full` dosyalarını paketin kendi puanlayıcı dosyalarıyla okur.
- Çıktı `{sonuclar}/cold/t2_{sample_id}_{pencere}.csv`. 2019 paketinde DUR. Cold hedef 300'den azsa satır `az_hedef`
  olarak işaretlenir; birden çok pencere verilirse havuzlanır.

**LightGCN batch:** belge tanımlamıyor; varsayılan 8192. Smoke/CPU'da 1 epoch: 2048 ≈ 18 sn, 8192 ≈ 4,7 sn,
32768 ≈ 1,4 sn. Karar tune'da (GPU) aynı sürede ulaşılan NDCG@10'a göre verilir; lr değişmez.

**K27 testi** paketin geçici kopyasında kesim sonrası olayları ve bu pencerenin hedeflerini bozar, sonraki
pencerelerin klasörlerini siler; PyTorch tek iş parçacığında çalıştırılır (çok iş parçacıklı toplama ≈ 1e-9
gürültü üretir). Model kenar/örnek sırasını sabitlemelidir (ör. polars `unique()` sıra korumaz).

**Test kipi (K6, K35, K36):** `PENCERE="test"` yalnızca `TEST_ONAY=True` ve epoch'lu modellerde
`SABIT_EPOCH` (cv1/cv2/val en iyi epoch'larının alt medyanı) ile çalışır. Testte epoch 0 metriği, epoch arası
değerlendirme, erken durdurma ve en iyi epoch seçimi yoktur; son epoch puanlanır.

**Ağırlıklar (K28):** PyTorch ağırlıkları `best_seed{s}.pt`, diğerleri `best_seed{s}.pkl`. `get_state()`
gerçek kopya döndürmeli: `copy.deepcopy(model.state_dict())`.

**Şablondaki tanımlar (belge pinlemiyor, ekip kararı):** geçmiş uzunluğu kırılımı = eğitimdeki
**alışveriş günü** sayısı, kovalar 1, 2–4, 5–9, 10–19, 20+; popülerlik yanlılığı top-10 önerileri üzerinden:
kapsama@10 = farklı önerilen ürün / havuz, ilk-100 payı = en çok satan 100 ürünün payı, 5 kova = havuz
`n_train`'e göre azalan (eşitlikte `tie_key`) sıralanıp birikimli **satış payı** %20/40/60/80 sınırlarıyla
bölünür (1 = en popüler; hiç satılmamış ürünler kova 5). Puanlayıcıda T2 kapsamı (`coverage_served`, `served_only`, `all_queries`) yok; Aşama 10'da eklenecek.

## 7. Belgenin açık bıraktığı noktalarda verilen kararlar (özet)

- `item_dyn` ve sıcak havuz paketin kendi örnekleminden.
- K12: null, kod −1 ya da etiketi Unknown/Undefined olan değerler `*_idx = 0`.
- K13: `n_train` olay sayısı; son N gün `day_idx ≤ N`; ürün tipi `product_type_no`; tip ortalaması
  satış ağırlıklı (tipte satış yoksa genel ortalama); satılmamış ürün fiyatı = tip ortalaması;
  `price_last28` boşsa `price_mean`; `first_seen`/`age_days` satılmamış üründe boş.
- K38: R3 ve R4'te müşterinin geçmiş ürünleri R2 popülerliğine göre sıralanır (eşitlikte `tie_key`).
- v1 sıcak havuzu (92.769) Bölüm 7.2 tahmininden (≈100 bin) −%7,2 sapar: %20 örneklemde tüm zamanda
  satılmış ürün sayısı zaten 93.384; tahmin tam veriye göre yazılmış görünüyor.

Bu açıklamalar kural belgesine v1.3 olarak işlendi (belgenin başındaki tablo); gerekçeleri
[`DEGISIKLIKLER_v1.3.md`](DEGISIKLIKLER_v1.3.md). Puanlayıcıdaki `RULES_VERSION = "1.3"`. v1.4 zaman bilgisi kurallarını
(K55-K56) ekledi, veriyi ve puanlayıcıyı değiştirmedi ([`DEGISIKLIKLER_v1.4.md`](DEGISIKLIKLER_v1.4.md)). v1.5
bazı zamanlı yaptı, sonuç her zaman zamanlı (K56 d-f; [`DEGISIKLIKLER_v1.5.md`](DEGISIKLIKLER_v1.5.md)). v1.6
dizi modellerine pooled readout ekledi (K56 f-g; [`DEGISIKLIKLER_v1.6.md`](DEGISIKLIKLER_v1.6.md)). v1.7 readout ağırlıklarını
öğrenilen yaptı ([`DEGISIKLIKLER_v1.7.md`](DEGISIKLIKLER_v1.7.md)). v1.8 kod hatalarını düzeltti, 2019 birincil testini, zamansal
grafı, FunkSVD/ItemKNN'i, açıklama ve kullanıcı çalışmasını ekledi ([`DEGISIKLIKLER_v1.8.md`](DEGISIKLIKLER_v1.8.md)).

## Karışım katmanı (§21)

**Karışım katmanı (§21, 23 Aralık; ekip ve danışman onayladı):** eğitimden sonra skor/σ + β·pop + γ·geçmiş (hm_model/gecmis_karisim.py, karisim_kos.py; yeniden eğitim yok, mevcut dosyalar değişmedi). β, γ hm-v1 val'de seçilir ve testlerden ÖNCE config/karisim_secim_{model}.json olarak commit edilir. Tune val, tek seed: LightFM 0,01397 → 0,02450, modelsiz kontrol 0,01881 (gerçek pakette doğrulandı; 6 test ve K27 geçti). Orijinal sonuçlar aynen raporlanır. Kaggle not defteri HM_Karisim (kaggle_pasteable/uret_karisim_defteri.py ile üretilir) ve test kilidi eklendi; gerçek Kaggle ortamında henüz koşulmadı.

```bash
python -m hm_model.karisim_kos sec    --paket <hm-v1> --kosu <.../val/V> --seed 42 ...
python -m hm_model.karisim_kos uygula --paket <hm-v1> --kosu <.../cv1/V> --seed 42
python -m unit_tests.k27_karisim --paket <paket>
```
