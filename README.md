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
| 5 | Yayın paketleri `hm-v1-smoke` (%1), `hm-v1-tune` (%10), `hm-v1` (%20) | Kaggle'da yayınlandı, doğrulandı |
| 6-9 | Ortak model şablonu (`hm_model/sablon.py`, Kaggle: `HM_Model_Sablonu_kaggle.py`) | hazır. Optuna ile ayar (Ekip kararları madde 10) ALS ve MLP'de bitti ([`sonuclar/`](sonuclar/)); ALS test NDCG@10 0,02129, R4'ün üstünde. Zaman sürümleri (τ + mevsim + pooled readout; K55-K56) hazır, Optuna koşuları sırada: LightFM-zaman hibrit → id → MLP-zaman → LightGCN-zaman. Eski sabit taramanın sonuçları (1. bulgu) [`eski_dosyalar/`](eski_dosyalar/) altında arşivli |

Ayrıntılı kararlar ve sonuçlar: [`özet.md`](özet.md). Çalışma kuralları: [`AGENTS.md`](AGENTS.md).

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
hm_model/zaman.py            zaman bileşenlerinin ortak kodu (τ, mevsim, pooled readout); yeni modeller de bunu kullanır
hm_model/*_zaman.py          LightFM, MLP, LightGCN'in zaman sürümleri (τ + mevsim + readout; madde 11, K56)
hm_model/dizi.py             dizi modellerinin ortak kodu (gün sepetleri, K29 hedef + sampled softmax + logQ, K30)
hm_model/sasrec.py, bert4rec.py, srgnn.py   dizi modelleri (zaman = alışveriş sırası + pooled readout; madde 12)
hm_model/graphsage.py, two_tower.py         çift tabanlı yeni modeller (τ + mevsim + readout zaman.py'den; madde 12)
hm_model/optuna_ayar.py      Optuna ile ayar -> K33 -> Aşama 8 -> test (Ekip kararları madde 10)
hm_pipeline/onisleme_raporu.py   ONISLEME_RAPORU.md: ham veri -> örneklem -> olaylar -> pencereler, denge, denetim
ONISLEME_RAPORU.md           ön işleme öncesi/sonrası (%20 paketi)
requirements-model.txt       model tarafı bağımlılıkları (torch, scipy, implicit)
kaggle_pasteable/uret_model_defterleri.py   hm_model/*.py değişince model not defterlerini yeniden üretir
sonuclar/                    Optuna koşularının model başına sonuç belgeleri (sonuç dosyaları repoda değil)
eski_dosyalar/               1. bulgu (eski sabit tarama) arşivi: sonuç belgeleri, koşu hücreleri, eski not defterleri; kullanılmaz
YOL_HARITASI.md              Aşama 6-12: kalan işler, ortak araçların durumu
unit_tests/                  birim testleri (119 test; şablon testleri hm-v1-smoke paketi, LightGCN testleri PyTorch ister)
```

Veri repoda **değildir** (~3,7 GB ham veri). Yerelde `~/hm_data/` altında tutulur:
`raw/` (ham CSV), `stage1/`, `stage2/{smoke,tune,v1}/`, `packages/` (yayın paketleri).

## 2. Yerelde çalıştırma

Komutlar repo kökünden çalıştırılır (kökteki Aşama 3 dosyaları adıyla import edilir).

```bash
pip install -r requirements-stage1.txt
python -m pytest unit_tests/                       # 46 test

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

Aşama 2-4 smoke, tune ve v1'i birlikte çalıştırır. Not defteri yeniden başlarsa `/kaggle/working`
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

Boyutlar MB (10⁶ bayt) cinsindendir. Puanlayıcı sha256 (üç pakette aynı): `09fc22f7dcd7cb2fd5969633cbae16205aa233797b3284d6e6c55cafd01cf7d3`

## 5. Paketleri Kaggle Dataset olarak yayınlama

**Yayınlanan Dataset'ler (Private):** `zhrenurydoan/hm-v1-smoke`, `zhrenurydoan/hm-v1-tune`,
`zhrenurydoan/hm-v1-ana` (= `hm-v1`). Not defterinde **Add Input** ile eklenir ve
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

Her model sahibi Kaggle'da yeni bir not defterine `kaggle_pasteable/HM_Model_Sablonu_kaggle.py` dosyasının
iki hücresini yapıştırır, **Add Input** ile paketi ekler ve yalnızca iki yeri değiştirir:

1. Hücre 1'in başındaki ayarlar: `PAKET` (`hm-v1-smoke` → `hm-v1-tune` → `hm-v1-ana`), `PENCERE`,
   `MODEL_ADI`, `VARYANT`, `SEED`, `CONFIG`, `COLD_SUPPORT`.
2. "SİZİN MODELİNİZ" bölümü: `Model` sınıfı. Arayüz: `epoch_based`, `loss_type`, `initial_loss()`,
   `n_softmax_classes()`, `fit_epoch(epoch)`, `score_batch(cust_idx, item_idx)` (numpy skor matrisi),
   `get_state()` / `set_state()`.

Şablonun yaptıkları: paketi bulur ve puanlayıcı sha256'sını doğrular (K18); kesim kontrolleri (K26);
epoch 0 kontrolü (K25); en fazla 200 epoch ve 10 epoch sabırla erken durdurma, en iyi ağırlıkları geri yükleme
(K21); sabit tohumlu 5.000 müşterilik doğrulama örneği (K22); süre bütçesi (K24); maskeler ve havuzlar
puanlayıcıdan (K8, K9); top-20 ortak `topk_helper_hm` ile (K16, K17); metrikler yalnızca puanlayıcıdan (K18);
manifest (K19); test penceresi `TEST_ONAY` olmadan çalışmaz (K6); `sorgu_ani_testi` (K27). Modele hedefler
verilmez (`veri.wd = None`).

Hazır gelen örnek model R2 popülerliğidir; şablon onunla `refs_val.csv`'deki R1/R2 değerlerini **farksız**
üretir (smoke'ta `cv1`, `cv2`, `val`; v1'de `val` ölçüldü). Kaggle'da ilk çalıştırmada smoke / `val` /
`next_distinct` / T1 için **NDCG@10 = 0,016275** çıkmalıdır (`refs_val.csv`, R2). Bilinçli hatalı modeller (test penceresi, yanlış ilk kayıp, NaN/şekil
hatası, hedef haftasını diskten okuyan model) testlerde durdurulur. v1'de tam pencere puanlaması ≈ 1,6 GB
bellek ve ≈ 3 dk; epoch başına doğrulama ≈ 7 sn (5.000 müşteri).

Sonuç dosyaları `/kaggle/working/results/{paket}/{model}/{pencere}/{varyant}/` altında, adlarında `_seed{seed}` ile
(Bölüm 11 dosyaları; seed'ler Aşama 11'de birleştirilir). `paket` = sample_id (hm-v1-smoke | hm-v1-tune | hm-v1):
ayar, K33 doğrulaması ve asıl koşular üst üste yazılmaz. Her modelin `VARYANTLAR`'ında `baz_tekrar` (K32) vardır.
`params_seed*.json` içinde `code` (şablon ve model dosyasının sha256'sı; run_manifest'te de) ve modelin gerçek
cihazı (`device`) bulunur.

**Ayar (Aşama 7):** `hm_model/optuna_ayar.py` her modele 20 Optuna denemesi (deneme 0-1 baz, eşik =
max(|baz − baz tekrarı|, 0,001)), K33 doğrulaması, Aşama 8 ve test; `tuning/{model}_optuna.csv`. Not defterinde
Hücre 3 (`OPTUNA_ADIM`). Zaman not defterlerinde Hücre 2b: ilk denemeden önce GPU'da aynı seed kontrolü
(`GPU_AYNI_SEED_KONTROLU = True`; MLP-zaman'da iki koşu birebir aynı olmalı). Eski 6 koşuluk sabit tarama `eski_dosyalar/` altında arşivlidir.

**LightGCN** (zamansız sürüm, kayıt; yeni koşular LightGCN-zaman ile): `kaggle_pasteable/HM_LightGCN_kaggle.py` (şablon + `hm_model/lightgcn.py`; `VARYANT` ile Bölüm 3
varyantları). Smoke'ta ilk BPR kaybı 0,6865 (ln 2 = 0,6931, K25), K27 testi küçük yapılandırmayla geçer,
ağırlıklar `best_seed{s}.pt`. GPU (T4) önerilir; CPU'da smoke epoch'u ≈ 18 sn.

**ALS:** `kaggle_pasteable/HM_ALS_kaggle.py` (şablon + `hm_model/als.py`; `implicit` yoksa kurar, CPU yeterli).
Güven `1 + α·w`, `w = exp(−yaş_gün/τ)`; **yaş_gün = çiftin eğitimdeki son alışverişinden kesime gün** (belge
tanımlamıyor, ekip kararı). Epoch yok; iterasyon sayısı ayar parametresi (K21).

**LightFM** (zamansız sürüm, kayıt; yeni koşular LightFM-zaman ile): `kaggle_pasteable/HM_LightFM_kaggle.py` (şablon + `hm_model/lightfm.py`; `KIP = "hibrit"` ya da
`"id"`, ikisi de koşulur). Hibrit ürün vektörü = kimlik + ürün tipi + departman + bölüm + renk grubu + desen
gömmeleri (`item_static` `*_idx`); eğitimde kimlik kısmı `id_drop` olasılığıyla düşer, cold ürün yalnızca
özelliklerle puanlanır (S1, K39). id kipi cold ürüne −1e9 verir (S2 Aşama 10'da). BPR, batch 8192, Adam (belge
batch/optimizer tanımlamıyor, ekip kararı). Smoke: ilk kayıp 0,695 / 0,693 (K25), K27 iki kipte geçer.

**MLP (ek model, danışman isteği):** `hm_model/mlp.py`, not defteri `kaggle_pasteable/HM_MLP_kaggle.py`. LightFM
hibritle aynı girdi ve eğitim (kimlik + 5 özellik gömmesi, id_drop, BPR, batch 8192, Adam, cold S1); tek fark skor:
`MLP([müşteri ; ürün])` + ürün sapması. Puanlama parça parça (ilk katman ayrık; GPU belleği < 1 GB), dropout
yalnızca eğitimde; GPU'da deterministik algoritmalar açık (aynı seed iki koşuda birebir aynı). L2 yalnızca
gömmelere, MLP ağırlıklarını dropout düzenler. Zamansız MLP'nin Optuna koşusu bitti (`sonuclar/MLP.md`); yeni koşular `--model mlp_zaman` ile.
Smoke (val, baz, seed 42): ilk kayıp 0,694 (K25), en iyi epoch 9, K27 geçer. RTX 4060'ta epoch + doğrulama:
tune ≈ 12 + 14 sn, v1 ≈ 19 + 14 sn. 1. bulgu (eski sabit tarama, arşiv): test NDCG@10 0,00559
(`eski_dosyalar/sonuclar/MLP.md`).

**Zaman ağırlıklı sürümler (Ekip kararları madde 11, danışmanın isteği):** `hm_model/lightfm_zaman.py`,
`mlp_zaman.py`, `lightgcn_zaman.py`; not defterleri `kaggle_pasteable/HM_*_zaman_kaggle.py`. Ana model aynen
kullanılır; her epoch'ta (müşteri, ürün) çiftleri `exp(−yaş_gün/τ)` ile orantılı olasılıkla çekilir, böylece yakın
dönem alışverişleri eğitimde daha sık görülür. Bu, ALS'deki zaman ağırlığıyla aynı fikir. τ Optuna'da
{7, 14, 28, 56} içinden aranır. Ürün özelliği kullanan LightFM hibrit ve MLP'de ayrıca **mevsim** terimi
var (`mevsim` = ay, her zaman açık): skora ay × ürün özelliği terimi eklenir (`<A[ay], özellik toplamı> + Σ_k B_k[ay, özellik_k]`;
eğitim birimi (müşteri, ürün, ay) üçlüsü, tahminde hedef haftasının ortasının ayı = cut + 3 gün). Üç sürümde de
**pooled readout** var (`readout` = havuz, her zaman açık): müşteri vektörü = kimlik + son 50 tekil ürününün `exp(−yaş/τ)`
ağırlıklı ortalaması (puanlanan ürün havuzdan çıkarılır, eğitimde ve tahminde); LightGCN'de komşuluk kenarları aynı ağırlıkla. **Baz zamanlıdır ve sonuç her zaman zamanlıdır**
(kural belgesi K56 d, v1.5): baz τ 14 + mevsim ay + readout havuz; ayarda yalnızca τ aranır. Zamansız ana modellerin
mevcut sonuçları karşılaştırma tabanıdır, ayrı zamansız koşu yapılmaz. Smoke'ta τ = 14 ile
eğitimdeki son 14 gün payı %1,8'den %62'ye çıkıyor. Koşu: `python -m hm_model.optuna_ayar <adım> --model
lightfm_zaman|mlp_zaman|lightgcn_zaman`. **Bundan sonraki her eğitim zamanlıdır:** bu üç model yalnızca zaman
sürümüyle koşulur, yeni modeller de zaman bilgisini kullanır (ortak kod `hm_model/zaman.py`: BPR'lı ve ürün
özellikli modeller `ZamanKarisimi`'ni, diğerleri `zaman_agirligi` / `AgirlikliSira` / `gecmis_havuzu`'nu kullanır).

**Yeni modeller (Ekip kararları madde 12; K56 f-g):** SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower; not defterleri
`kaggle_pasteable/HM_SASRec_kaggle.py`, `HM_BERT4Rec_kaggle.py`, `HM_SRGNN_kaggle.py`, `HM_GraphSAGE_kaggle.py`,
`HM_TwoTower_kaggle.py`; koşu `python -m hm_model.optuna_ayar <adım> --model sasrec|bert4rec|srgnn|graphsage|two_tower`.
Dizi modelleri (`hm_model/dizi.py`) zamanı alışveriş sırası ve pooled readout ile kullanır (K56 f-g, v1.6: temsil +
son 50 tekil ürünün exp(−yaş/τ) ağırlıklı gömme ortalaması; eğitimde havuz tahmin edilen sepetten önceki olaylardan,
sorgu anı o sepetin günü; baz τ 14, ayarda yalnızca τ): gün sepetleri (`date`, `ord_key`), gün sonu
pozisyonunda hedef = sonraki alışveriş gününün sepetinden rastgele ürün, sampled softmax + logQ ile 4096 negatif (K29),
hedef sepetinin öbür ürünleri maskeli (K30). BERT4Rec sepet düzeyinde maskeler (maskelenen sepet tek MASK jetonu).
GraphSAGE (müşteri-ürün-özellik grafı, BPR) ve Two-Tower (özellikli ürün kulesi, K56 c havuzlu kullanıcı kulesi,
sampled softmax + logQ) τ, mevsim ve readout'u `zaman.py`'den alır; baz zamanlıdır (τ 14, mevsim ay, readout havuz),
ayarda yalnızca τ aranır (K56 d-f, v1.5). Two-Tower'da readout hep açık olduğu için γ kullanılmaz ve aranmaz. Softmax modellerinde
K25 referansı sıcak havuzun tamamındaki softmax'tır (ln(sıcak ürün sayısı)). Smoke'ta K25, K27 ve uçtan uca koşu geçti;
ayar henüz koşulmadı.

**Cold ürünler:** ID'ye bağlı modeller (LightGCN, ALS, LightFM id, SASRec, BERT4Rec, SR-GNN) eğitimde hiç satılmamış ürünlere `−1e9` skor verir
(puanlayamaz, K42); T1'i etkilemez, T3'te rastgele gürültüyü önler. S2 gelince (Aşama 10) kaldırılır.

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
dizi modellerine pooled readout ekledi (K56 f-g; [`DEGISIKLIKLER_v1.6.md`](DEGISIKLIKLER_v1.6.md)).
