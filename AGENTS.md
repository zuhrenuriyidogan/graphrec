# AGENTS.md -- Bu repoda çalışan AI asistanları için talimatlar

Bu dosya, bu repoda (GraphRec / H&M Projesi) çalışan herhangi bir AI asistanının
ilk okuması gereken dosyadır. **Her anlamlı adımdan sonra bu dosya ve `özet.md`
otomatik güncellenir** -- kullanıcı tekrar istemek zorunda değildir.

## Bağlayıcı kurallar belgesi

`HM_Donmus_Kurallar_ve_Is_Plani (1).md` bu projenin **dondurulmuş kurallar
belgesidir** (v1.6; v1.3-v1.6 açıklamaları belgenin başında). Kurallar K-numaralıdır (K1, K2, ... K56). Hiçbir kod bu
kuralları değiştirmez; belirsizlik varsa kullanıcıya hangi K-numarasının
belirsiz olduğu sorulur. Bu AGENTS.md o belgeyle çelişirse **belge geçerlidir**.

Kısa hatırlatma (ayrıntı için belgeye bak):
- K1: ham veri HF'den **pinlenmiş revision** ile indirilir, sha256 doğrulanır.
- K2: müşteri örneklemi `bucket = int(customer_id[:8], 16) % 1000`.
- K5: `item_idx`, `article_id` artan sırayla 0..105541 (cold ürünler dahil).
- K12/K14: `item_static` yalnızca `articles.csv`'den; işlemden türeyen hiçbir
  sütun (fiyat, popülerlik, first_seen) içermez -- en sık yapılan sızıntı hatası.
- K6/K7/K26/K27: her pencere kendi kesiminden önceki veriyle baştan eğitilir;
  test pencerelerine ayar sırasında dokunulmaz.

## Depo yapısı

```
hm_pipeline/              # Üretim kodu (paket). Burada mantık yaşar.
  config.py                 sabitler: HF repo, bucket eşikleri, referans sayılar, K12 kolon listesi
  download.py                K1: revision pinleme + get_paths_info ile sha256 doğrulama
  item_tables.py              K5/K12: item_index, item_static
  customer_tables.py          Aşama1 madde4: cust_static
  sampling.py                 K2: %1/%10/%20/%100 örneklem + sample_vs_full raporu
  run_stage1.py               Aşama 1 orkestratörü (CLI)
  fingerprint.py              Aşama 4 içerik hash'leri (content_hash)
  events.py                   Aşama 2: K3/K4 olay tablosu + events_stats
  windows.py                  Aşama 2: blocks_train, item_dyn (K13), targets (Bölüm 2.3)
  run_stage2.py               Aşama 2 orkestratörü (CLI, --tier smoke|tune|v1|full)
  sizinti_denetimi.py         Aşama 4: 30 kontrollük sızıntı denetimi + enjeksiyon testi (CLI)
  refs.py                     Aşama 3 madde 4-5: R1-R4 referansları (K38) + yeni müşteri raporu (CLI)
  package.py                  Aşama 5: paket hazırlığı (Bölüm 7.2 düzeni, SHA256SUMS; denetim 30/30 değilse DUR)

rec_eval_hm.py            Aşama 3: metrikler (K15), tie_key (K17); metrics_one (saf) + metrics_fast (polars)
topk_helper_hm.py         Aşama 3: top-20 üretimi (K16/K17); denetim sözleşmesi top_k()
score_predictions_hm.py   Aşama 3: tek puanlayıcı (K18 sert kurallar, K19 manifest); denetim sözleşmesi score_frame()
                          (Belgedeki paket düzeninde kökte durur; repo kökünden çalıştırınca import edilir.)

hm_model/sablon.py        Aşama 6-9 ortak model şablonu (kos, sorgu_ani_testi, PopulerlikModeli).
hm_model/lightgcn.py      LightGCN (PyTorch), şablon arayüzüne uyar.
hm_model/als.py           ALS (implicit, CPU), şablon arayüzüne uyar.
hm_model/lightfm.py       LightFM-tarzı (hibrit S1 / id), PyTorch, şablon arayüzüne uyar.
hm_model/mlp.py           MLP (NCF-tarzı, danışmanın istediği ek model; S1), PyTorch, şablon arayüzüne uyar.
hm_model/zaman.py         zaman bileşenlerinin ortak kodu (madde 11, K56): yaş, τ ağırlığı, ağırlıklı sıra, mevsim
                          birimleri ve hedef ayı, pooled readout havuzu ve tahminde havuzdan çıkarma (`ZamanKarisimi`).
                          Zamanı kullanan her model (yeni modeller dahil) bunu kullanır; tanımlar tek yerde.
hm_model/lightfm_zaman.py, mlp_zaman.py, lightgcn_zaman.py  zaman sürümleri (madde 11, K56): τ yakın dönem ağırlığı
                          (hepsi) + mevsim terimi (LightFM hibrit, MLP) + pooled readout (hepsi); ana modeli aynen
                          kullanır, zaman kodu `zaman.py`'den gelir; modele özgü kısım yalnızca çift skoru ve tahmin.
hm_model/optuna_ayar.py   Optuna ile ayar -> K33 doğrulaması -> Aşama 8 -> test (madde 10); not defterlerinde Hücre 3.
hm_pipeline/onisleme_raporu.py  ön işleme öncesi/sonrası + örneklem dengesi + denetim özeti -> ONISLEME_RAPORU.md

kaggle_pasteable/         # hm_pipeline ile MANTIK OLARAK BİREBİR AYNI, ama paket
                          # importu olmayan, # %% hücreli, Kaggle not defterine
                          # doğrudan yapıştırılabilir tek-dosya kopyalar.
  HM_Asama1_kaggle.py       Aşama 1'in tek dosyalık kopyası (9 hücre).
  HM_Asama2_kaggle.py       Aşama 2'nin tek dosyalık kopyası (6 hücre); girdisi Aşama 1 Kaggle çıktıları.
  HM_Asama3_kaggle.py       Aşama 3 (rec_eval/topk/puanlayıcı + R1-R4) -- 3 dosyayı /kaggle/working'e aynen
                            yazar, import eder, kaba kuvvet testini ve referansları çalıştırır (4 hücre).
  HM_Asama4_kaggle.py       Aşama 4 sızıntı denetiminin tek dosyalık kopyası (4 hücre).
  HM_Model_Sablonu_kaggle.py  model sahiplerinin iki hücreli not defteri (şablon gömülü).
  HM_LightGCN_kaggle.py     LightGCN not defteri (şablon + lightgcn.py gömülü; Hücre 4 isteğe bağlı batch süre ölçümü).
  HM_ALS_kaggle.py          ALS not defteri (şablon + als.py gömülü).
  HM_LightFM_kaggle.py      LightFM not defteri (şablon + lightfm.py gömülü; KIP = hibrit | id).
  HM_MLP_kaggle.py          MLP not defteri (şablon + mlp.py gömülü).
  HM_LightFM_zaman_kaggle.py, HM_MLP_zaman_kaggle.py, HM_LightGCN_zaman_kaggle.py
                            zaman ağırlıklı sürümlerin not defterleri (ana model + *_zaman.py gömülü; madde 11).
  uret_model_defterleri.py  yukarıdaki 8 model not defterini hm_model/*.py'den yeniden üretir.
  HM_Asama5_kaggle.py       Aşama 5: hm_pipeline/ + unit_tests/ kaynaklarını yazar, paketleri üretir/doğrular,
                            PUBLISH=True ile Kaggle Dataset (Private) oluşturur (3 hücre).
  # Kaggle'da AYNI not defterinde sırayla: Asama1 -> 2 -> 3 -> 4 -> 5 (smoke, tune, v1).
  # hm_pipeline/ veya unit_tests/ değişirse HM_Asama5_kaggle.py yeniden üretilir.
  # Kök dizindeki Aşama 3 dosyaları değişirse HM_Asama3_kaggle.py yeniden üretilir.

eski_dosyalar/            # 1. bulgu (eski sabit tarama) arşivi; KULLANILMAZ, yalnızca kayıt (eski_dosyalar/README.md).
  sonuclar/                 ALS, LightFM hibrit, MLP sonuç belgeleri ve üç modelin karşılaştırması.
  kosular/                  o koşuların Kaggle/yerel oturum hücreleri.
  hm_model/                 ayar_tablosu.py (6 koşuluk tuning csv), calistir.py (varyant/seed koşucusu).
  kaggle_defterleri/        o zamanki not defterleri (commit cbcf12c).
sonuclar/                 Optuna ile yapılan koşuların sonuç belgeleri (model başına bir .md).
  # Her yeni aşama hem hm_pipeline/'a hem buraya (HM_AsamaN_kaggle.py) eklenir.

unit_tests/test_stage1.py Sentetik verilerle birim testleri (gerçek veri gerekmez).
unit_tests/test_stage2.py Aşama 2: elle kurulmuş minik vakalar (birleştirme, ord_key, n_last7 sınırı, hedef günü, bayraklar).
unit_tests/test_stage4.py Aşama 4: sentetik paket üzerinde denetim + enjeksiyon, 14 bayrak vakası, ord_key, pencere sınırı, hash.
                          (Belgedeki adıyla `unit_tests/`; testler hm_pipeline/ ve kökteki Aşama 3 dosyalarını import eder.)
requirements-stage1.txt   polars, huggingface_hub, pytest, numpy.
AGENTS.md                 Bu dosya.
özet.md                   Kronolojik iş günlüğü -- "ne yaptık, ne bulduk, neden".
```

**Veri konumu (repo İÇİNDE DEĞİL):** `~/Desktop` iCloud ile senkronize olduğu
için büyük dosyalar (3,5 GB `transactions_train.csv`) sürekli evict/re-download
döngüsüne giriyordu. Veri bu yüzden repo dışına, iCloud senkronizasyonu
olmayan `~/hm_data/` altına taşındı:
- `~/hm_data/raw/` -- ham CSV'ler (`--data-dir` buraya işaret eder)
- `~/hm_data/stage1/` -- Aşama 1 çıktıları (`--out-dir` buraya işaret eder)
- `~/hm_data/stage2/{smoke,tune,v1}/` -- Aşama 2 çıktıları (events, pencere klasörleri, config, refs/, denetim raporu)
- `~/hm_data/packages/{hm-v1-smoke,hm-v1-tune,hm-v1}/` -- Aşama 5 yayın paketleri (SHA256SUMS ile)

`data/` artık repoda yok ve `.gitignore`'daki eski `data/` satırı artık
kullanılmıyor (zararsız, kalabilir). Yeni bir aşama eklerken `--data-dir`/`--out-dir`
varsayılanlarını veya çağrılarını `~/hm_data/...`'a göre ver.

## Çalışma kuralları (bu proje için)

1. **`hm_pipeline/` ile `kaggle_pasteable/*.py` arasında mantık farkı olmaz.**
   Pakette bir fonksiyon değişirse, karşılığı Kaggle dosyasında da değişir.
   Her ikisi de aynı oturumda güncellenir, tek başına biri güncel kalmaz.
2. **Gerçek veri önce, sentetik veri ikinci.** Yeni bir aşama yazıldığında,
   sentetik birim testi geçmesi yetmez; gerçek H&M verisiyle çalıştırılıp
   Bölüm 1'deki referans sayılarla karşılaştırılır. Sentetik test gerçek veride
   bulunamayacak null/kenar-durum hatalarını kaçırabilir (bkz. özet.md'deki
   `club_member_status` null-join hatası).
3. **HF deposu keşfinde tam liste taramasına güvenme.** Bu depoda ~105k dosya
   var (çoğu ürün görseli); `dataset_info(..., files_metadata=True)` gibi
   "tüm sibling'leri tek seferde getir" çağrıları **sessizce kırpılabiliyor**.
   Belirli bir dosyanın var/yok olduğunu veya özetini öğrenmek için her zaman
   `HfApi().get_paths_info(repo_id, [tam_yol], ...)` kullan (tek tek sorgu),
   `list_repo_files` (sayfalı) ile çapraz doğrula. Bu depoda gerçekten bulunan
   dosyalar: `data/raw/articles.csv`, `data/raw/customers.csv`,
   `data/raw/transactions_train.csv` (ham CSV'ler) + `data/processed/*.parquet`
   (işlenmiş kopyalar, kullanmıyoruz).
4. **K1'deki dosya adları doğru.** `transactions_train.csv`, `customers.csv`,
   `articles.csv` gerçekten `data/raw/` altında var.
5. **polars join'de null==null eşleşmez** (`nulls_equal=False` varsayılan).
   Nullable bir sütunda `group_by().join()` yapılacaksa önce sentinel değerle
   `fill_null` yapılır, join sonrası geri çevrilir (bkz. `sampling.py`
   `sample_vs_full_report`).
6. **"Bitti sayılır" kriterleri kod içinde `assert`/`sys.exit` ile uygulanır**,
   yalnızca yorum olarak yazılmaz -- belgedeki "DUR" kuralları (K1 sha256,
   Aşama1 madde2 referans sayılar, K5 item_idx tekilliği) çalışma zamanında
   gerçekten durdurmalı.
7. **`data/` asla commit edilmez** (`.gitignore`'da). Gerçek veri ~3.7 GB.
8. **Windows'ta satır sonu:** Git for Windows varsayılanı `core.autocrlf=true` dosyaları CRLF ile açar; o zaman
   `hm_model/*.py` sha256'sı (koşuların `template_sha256` / `model_sha256` alanı) ekibinkinden farklı çıkar ve
   koşu "başka kod sürümü" sayılır. Repoda `git config core.autocrlf false` yapılır, dosyalar LF ile açılır;
   not defteri üretici `PYTHONUTF8=1` ile çalıştırılır (üretici UTF-8 ve LF yazar; Linux/Mac çıktısı aynıdır).

## Pinlenmiş revision (şu an bilinen)

HF deposu `einrafh/hnm-fashion-recommendations-data`, doğrulanmış commit sha:
`acde210b0090be673abdba5f989c48925c856f78`

Doğrulanmış dosya özetleri (K1):
- `data/raw/articles.csv` -- sha256 `25f21882053517f7684ea43f524225a9481a7bb9aab9cf0abfc7fe8c4576a72b` (36.127.865 bayt)
- `data/raw/customers.csv` -- sha256 `abf3450c37ee1c16124e0d3379371153f5371148742efdcfe44c97c0445df6b2` (207.135.859 bayt)
- `data/raw/transactions_train.csv` -- sha256 `fff5e3b35c1b26016aa0bf2231be9525bc766eed32c94f1653420b465aef84fa` (3.488.002.253 bayt)

## İçerik hash'leri

Ham dosya sha256'sı (K1) ile çıktı tablolarının **içerik hash'i** farklı şeylerdir. Çıktı
tabloları için parquet byte'ları değil, `hm_pipeline/fingerprint.py::content_hash` kullanılır:
satır sırası sabit bir anahtara göre sort edilir, sütun sırası sabitlenir, `write_csv()`
varsayılanlarıyla CSV'ye serileştirilip sha256 alınır. Parquet byte'ları yazıcı/sürüm farkıyla
değişebilir; içerik hash'i değişmez. Değerler `config_hm_v1.json`'un `content_hashes` alanında.

`cust_idx` hash'e girmez (atanma sırası K5'te pinli değil), yerine `customer_id` kullanılır.
Değerler ve tam tarif: `özet.md` bölüm 2 "İçerik hash'leri".

## Son kararlar -- belgenin pinlemediği seçimler (K12, K13 vb.)

Hepsi `config.py`'de sabit:
- `item_dyn` ve sıcak havuz **paketin örneklemindeki** olaylardan (Bölüm 9 sınırlamalar:
  "havuz ve popülerlik tam veriye göre farklı"; K48; K53).
- `n_train` = eğitimdeki OLAY sayısı (K3 sonrası), ham satır değil.
- "son N gün" = `day_idx <= N`; `day_idx = cut - date` (>= 1). Yani son 7 gün = cut-7..cut-1.
- "ürün tipi" = `product_type_no` (132 kod; `product_type_name` 131 değer).
- Tip ortalaması = tipin eğitim olay fiyatlarının ortalaması (olay ağırlıklı); tipte hiç
  satış yoksa tüm eğitim olaylarının ortalaması. `rel_price = price_mean / tip ortalaması`.
- `price_last28`: son 28 günde satış yoksa `price_mean` (yedekli).
- `in_last_basket`: müşterinin son geçmiş günündeki ürünler.
- K12 `*_idx = 0`: null, kod -1 veya etiketi Unknown/Undefined (`config.UNKNOWN_*`). Veride null
  yok, bilinmeyenler kodla yazılmış; yalnızca null'a bakmak 0'ı hiç kullanmaz.
- Hash tarifleri (`run_stage2.py::stage2_hashes`): `cust_idx` yerine `customer_id`; float
  sütunlar 4 ondalığa yuvarlanıp Float64 yazılır; events/blocks sort `customer_id,item_idx,date`,
  targets sort `customer_id,item_idx`, item_dyn sort `item_idx`, pool = sıcak `item_idx` listesi.

## Sızıntı denetimi (Aşama 4) -- kurallar

- Kontrollerin yeniden hesaplamaları üretici kodu (`events.py`, `windows.py`) KULLANMAZ;
  tanımlar `sizinti_denetimi.py`'de ayrıca yazılı. Tek istisna kontrol 23 (pertürbasyon),
  çünkü üreticinin kendisini sınar.
- Kontrol 21 `n_train`'i ham `transactions_train.csv`'den bağımsız sayar; kontrol 9 örneklemi
  `customers.csv`'den yeniden kurar.
- Enjeksiyonlarda config hash'leri bozuk dosyaya göre yeniden yazılır (tutarlı ama hatalı
  üretici); her enjeksiyon kendi HEDEF kontrolünce yakalanmalıdır, herhangi bir kontrolce değil.
  Yakalanmayan enjeksiyon olursa enjeksiyon silinmez, kontrol eklenir.
- Kontrol 7 olay kümesini ham işlemlerin (müşteri, ürün, gün) kümesiyle iki yönlü karşılaştırır;
  kontrol 21 `item_dyn`'in TÜM sütunlarını (`n_last*`, fiyatlar, `rel_price`, `first_seen`,
  `age_days`) `blocks_train`'den bağımsız yeniden hesaplar (`day_idx < 7` türü hatalar burada yakalanır).
- 26-29 Aşama 3'e bağlı; fonksiyonlar yoksa BEKLEMEDE, asla GEÇTİ değil. Beklemede/başarısız
  varken sonuç "paket YAYINLANAMAZ". Test mantığı denetimde (tie_key, NumPy'sız saf Python kaba
  kuvvet metrikleri, rastgele ve kâhin model); Aşama 3 kendini denetlemez. Aşama 3'ten beklenen
  iki saf fonksiyon (repo kökündeki Aşama 3 dosyalarında var):
  - `topk_helper_hm.top_k(scores, k=20)`: girdi `cust_idx, item_idx, score`; çıktı
    `cust_idx, rank (1..k), item_idx, score`; yüksek skor önce, eşitlikte `tie_key` küçük önce (K17).
  - `score_predictions_hm.score_frame(predictions, relevant)`: girdi `cust_idx, rank, item_idx`
    ve `cust_idx, item_idx` (|R| >= 1); çıktı müşteri başına `cust_idx, recall@5/10/20,
    ndcg@5/10/20, hitrate@10, mrr@10` (K15).
  - Kaggle'da bu fonksiyonlar aynı not defterinde tanımlıysa (globals) kullanılır; değilse import
    denenir. `run(..., stage3={"top_k": f, "score_frame": g})` ile de verilebilir.
- `~/hm_data/stage2/*` veri dosyalarına denetim yazmaz; yalnızca `sizinti_denetimi_cikti.txt`.

## Şu an nerede kaldık

Aşama 1-5 tamam; paketler Kaggle'da (`zhrenurydoan/hm-v1-smoke`, `hm-v1-tune`, `hm-v1-ana`; sample_id
`hm-v1-smoke`, `hm-v1-tune`, `hm-v1`). Aşama 6 (duman testi) LightGCN, ALS, LightFM, MLP için tamam.

**Optuna ile baştan (danışmanın isteği, Ekip kararları madde 10).** ALS, LightFM hibrit (+ id) ve MLP Aşama 7'den
itibaren Optuna ile yeniden koşulur; sonraki modeller (LightGCN-zaman, SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower)
aynı yolla. Veri, paketler
ve puanlayıcı değişmez. Komut: `python -m hm_model.optuna_ayar ayar|dogrula|ana|test --model <model>
[--kip hibrit|id|featid|feat]` (Kaggle: not defterlerinde Hücre 3). Sonuç klasörü yerelde varsayılan `~/hm_data/results_optuna/`;
sonuç belgeleri `sonuclar/` altına yazılır.

**Optuna sonuçları (yerelde, Windows; test = `next_distinct` T1 NDCG@10, 3 seed):**
- **ALS:** `sonuclar/ALS.md`. Deneme 10 seçildi (factors 256, reg 0,874, α 12,48, 5 iterasyon, τ 14). Seçim K33 ile
  doğrulandı: ort3 farkı +0,00199 > eşik 0,001. **Test 0,02129 ± 0,00045**; R4 0,01901'in üstünde, 12 koşunun
  12'sinde kendi penceresinin R4'ünü geçiyor. τ kaldırılınca skor %30-40 düşüyor.
- **MLP:** `sonuclar/MLP.md`. En iyi deneme bazı +0,00078 geçti (eşiğin altında), bu yüzden **baz** seçildi; K33
  gerekmedi. Sabit epoch 20, testten önce commit edildi (`b731345`). **Test 0,00559 ± 0,0002**; baz ve kod
  deterministik olduğu için eski taramanın baz koşularıyla bayt bayt aynı.
- Sırada, hepsi zaman sürümüyle (madde 11, K55-K56): LightFM-zaman hibrit (+ id), MLP-zaman, LightGCN-zaman. Zaman
  sürümleri hazır (`--model lightfm_zaman|mlp_zaman|lightgcn_zaman`, not defterleri `HM_*_zaman_kaggle.py`); hiçbiri
  henüz koşulmadı. Baz zamanlı (K56 d, v1.5): τ 14 + mevsim ay (LightFM hibrit, MLP) + readout havuz; ayarda
  yalnızca τ {7, 14, 28, 56}, mevsim ve readout hep açık; sonuç her zaman zamanlı. MLP-zaman'ın ilk denemesinden önce GPU'da aynı seed iki kısa koşuda birebir aynı çıkmalı: not
  defterinde Hücre 2b, `GPU_AYNI_SEED_KONTROLU = True` (farklıysa DUR verir). LightFM-zaman ve LightGCN-zaman'da
  aynı hücre farkı yalnızca raporlar (deterministik algoritmalar açık değil, gürültüyü K32 eşiği ölçer).
  LightFM için bu kuraldan önce başlatılan bir zaman denemesi (baz τ 28 + mevsim açık, yalnızca val) durduruldu;
  sonuçları kullanılmaz, test görülmedi.
- ALS ve MLP Optuna koşuları `optuna_ayar.py` `abe1639d…` ile yapıldı.
- **Yeni modeller yazıldı (madde 12):** SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower (`--model sasrec|bert4rec|
  srgnn|graphsage|two_tower`, not defterleri `HM_SASRec_kaggle.py`, `HM_BERT4Rec_kaggle.py`, `HM_SRGNN_kaggle.py`,
  `HM_GraphSAGE_kaggle.py`, `HM_TwoTower_kaggle.py`). Smoke'ta K25, K27 ve uçtan uca koşu geçti; ayar koşulmadı.
  Sahipleri (Kişi 2, 3, 4) kodu ortak başlangıç olarak alır; ilk denemeden önce GPU'da Hücre 2b (dizi modelleri ve
  Two-Tower'da birebir aynı olmalı).

**1. bulgu (eski sabit tarama: K31, baz + 4 varyant) `eski_dosyalar/` altında arşivlidir, kullanılmaz ve yeni
sonuçlarla aynı tabloya konmaz.** Testi görülmüş üç model: ALS (test NDCG@10 0,01917), LightFM hibrit (0,00596;
sabit epoch 5), MLP (0,00559; sabit epoch 20); belgeler `eski_dosyalar/sonuclar/`. **Not:** Optuna koşuları bu üç
modelin testi görüldükten sonra başladı; yeni sonuç belgelerinde bu açıkça yazılır.
Kalan aşamaların ayrıntısı ve ortak araçların durumu: `YOL_HARITASI.md`.

**Sabit epoch yöntemi (K35):** "Ekip kararları" madde 8.

**Kaggle koşu düzeni (model sahipleri için):** main'den güncel `kaggle_pasteable/HM_<Model>_kaggle.py` yeni bir
not defterine baştan yapıştırılır (eski not defterleri kullanılmaz). Hücre 1 çalışır, sonra **Hücre 3**'te `OPTUNA_ADIM` sırayla
`"ayar"` (20 deneme) -> `"dogrula"` (K33) -> `"ana"` (val/cv1/cv2 × 3 seed, sabit epoch yazdırılır) -> `"test"`
verilir; Hücre 2 yalnızca duman testi içindir. Her adım ayrı **Save & Run All (Commit)** oturumu; bir önceki oturumun çıktısı Add
Input ile eklenir, Hücre 3 onu `/kaggle/working/results` altına kopyalar (Optuna kaldığı yerden sürer). Paketler:
`hm-v1-tune` ve `hm-v1-ana`. **"ana" ile "test" arasında (K35, madde 8):** 9 en iyi epoch ve `sabit_epoch`
commit edilir; test ancak bundan sonra (`OPTUNA_SABIT_EPOCH`), her seed bir kez (K36). Yerelde aynısı:
`python -m hm_model.optuna_ayar ayar|dogrula|ana|test --model <m>`.

**Herkes aynı kodla eğitir.** Model sahibi yalnızca `ModelArayuzu`'nu yazar; geri kalan her şey
`hm_model/sablon.py`'dedir (README §6). Kaggle not defterleri şablonun ve model dosyasının **gömülü kopyasını**
taşır; `hm_model/*.py` değişince `python kaggle_pasteable/uret_model_defterleri.py .` ile hepsi yeniden üretilir
ve ekip yeni kopyayı kullanır.

**Kod sürümü:** her koşu `params_seed*.json` (`code`) ve `run_manifest_seed*.json` içine
`template_sha256` ve `model_sha256` yazar. Güncel değerler (bu değerlerle üretilmemiş sonuçların kırılım/popbias
tabloları farklı tanımla üretilmiş olabilir; Aşama 11 bunları ayırır):

| Dosya | sha256 |
|:---|:---|
| hm_model/sablon.py | `3f63a9e30f30f4fe2025553ab0c30634af53fb60482d4f137703f264ba4182f2` |
| hm_model/lightgcn.py | `7f147ec58c2ebffb250c90299cc2842aa4c3d6fc73b4b9d9e5faca345e323996` |
| hm_model/als.py | `856bd374cc57adee49c46f14ebd83a6ba294d75b304553512746195f9d751cbc` |
| hm_model/lightfm.py | `f85b92eca24db7f3e44edeaefddaf988eeab5c424f40f282740fd954d041683b` |
| hm_model/mlp.py | `bdce5919e50e48f953576f557b5d45bd2a01a7a88f4b173fb041a24e20e1601e` |
| hm_model/optuna_ayar.py | `cf54c3f9f6e7964ac494b976f0e3079dc00f476daaf17f13e84308d500ca2711` |
| hm_model/zaman.py | `a8b518a6926b60710e37d6802c2a47f229ab51dd3e98ae172408c563ec1fed48` |
| hm_model/lightfm_zaman.py | `b205b9c440631dc33d04d730acb62738bce8ca47bd88af321d032c7c819232b4` |
| hm_model/mlp_zaman.py | `ed70e816b17bb0830ecf8cf2712ffa0abf1b53a85e8d961d617d0640a4112499` |
| hm_model/lightgcn_zaman.py | `c6e8684720e2ff74386292dcc3492e565c07895412fcae7ada3963ec283027dd` |
| hm_model/dizi.py | `2f9e365b2cad669022d54ddbb8b082b9ff727c27d348cc7fef03a5281d65ddc0` |
| hm_model/sasrec.py | `76f336a30c19f5b105ef0e67c697f4c02211138d1789ea80bcbc43da0e9f8816` |
| hm_model/bert4rec.py | `fb81fd7ea9c008af743ecb1966bb4533cfd06ee87a9bae6d66a73c25adfcf229` |
| hm_model/srgnn.py | `01bbe53f99ffb0e3a22c5be11c6dc71b562310cb0e8d4fa658ec7d74175d5a9c` |
| hm_model/graphsage.py | `3a04c1831c48ce0ec614dd4f47cd41dd7be096953183d3d320f94a39c668f9d4` |
| hm_model/two_tower.py | `42c81e8a719b1a801da40e17e28f3a7e2ab366b1f36a21a756345439d2df5987` |

1. bulgunun (eski_dosyalar/) model sha256'ları (yalnızca `ARAMA_ALANI` eklenmeden önceki sürüm; model mantığı aynı): lightgcn
`432a53b8…`, als `bf84f965…`, lightfm `50e6109f…`, mlp `e0257239…`. Optuna koşuları yukarıdaki değerleri taşır. ALS ve MLP Optuna koşuları `optuna_ayar.py` `abe1639d…` ile yapıldı
(sonraki sürümler yalnızca zaman ve yeni modellerin adlarını tanır ve kipli model listesini genelleştirir; ALS/MLP
için davranış aynı). `*_zaman.py` dosyaları
ana model dosyasının ve `zaman.py`'nin sha256'sını içinde taşır; biri değişirse koşu başlamaz. `graphsage.py` ve `two_tower.py`
`zaman.py`'nin sha256'sını taşır (K56 g).

**Çıktı düzeni:** `results/{sample_id}/{model}/{pencere}/{varyant}/`, dosyalar `_seed{s}` ekli.
`params.device` modelin gerçek cihazıdır (`model.device`, yoksa cpu).

**Ekip kararları (onaylı; belgenin açık bıraktığı noktalar, değişirse ayar koşuları yeniden yapılır):**
1. Geçmiş uzunluğu kovaları: alışveriş günü sayısı 1, 2-4, 5-9, 10-19, 20+.
2. Popülerlik kovaları: eşit satış payı (birikimli %20/40/60/80).
3. ALS `yaş_gün` = çiftin eğitimdeki son alışverişinden kesime gün.
4. LightGCN batch 8192.
5. LightFM batch 8192 + Adam.
6. **LightFM tek ayar bütçesi:** ayar hibrit kipte 6 koşu; seçilen ayar id kipinde aynen kullanılır.
   Gerekçe: id kipinde `id_drop` anlamsızdır (kodda `_keep` id kipinde `None` döner, yani `id_drop0.5` varyantı
   id kipinde baz ile birebir aynıdır); K31 ayar sayısının bütün modellerde eşit olmasını ister; Two-Tower'ın
   ikinci sürümü de ayar bütçesi dışında tutulmuştur.
7. **K33 doğrulama ölçütü:** eşiği aşan varyant `hm-v1` val'de 42/43/44 seed'leriyle koşulur, baz da aynı üç
   seed'le; varyant ancak `ort3(varyant) − ort3(baz) > eşik` (K32 eşiği) ise doğrulanır (Optuna'da `hm_model/optuna_ayar.py`).
   Not: aynı paket ve ayarda yalnızca seed değişince NDCG@10 ≈ 0,0008 oynar; aynı seed tekrarı CPU'da birebir aynıdır,
   bu yüzden K32 eşiği pratikte 0,001 tabanındadır.
8. **Sabit epoch yöntemi (K35):** birden çok seed varsa `e`'ye cv1, cv2 ve val'in **bütün seed'lerinin** en iyi
   epoch'ları girer (3 pencere × 3 seed = 9 değer); `sabit_epoch = sorted(e)[(len(e)-1)//2]` (alt medyan). Bütün
   modellerde aynı yöntem; hangi değerlerin girdiği sonuç belgesine yazılır. **Kayıt:** sabit epoch ve 9 değer test
   hücreleri çalıştırılmadan **önce** `config_hm_v1.json`'a ya da repoya tarihli bir commit olarak (koşu dosyası)
   yazılır; ikisi de geçerli kayıttır. Test bundan **sonra** çalıştırılır. Kayıtlı değerler:

   | Model | Sabit epoch | e (9 değer) | Kayıt |
   |:---|---:|:---|:---|
   | LightFM hibrit | 5 | [1,2,2,4,5,6,7,9,12] | test sonuçlarıyla aynı commit (`642580d`); test öncesi ayrı kayıt yok |
   | MLP | 20 | [6,12,12,17,20,21,24,25,33] | test öncesi commit `4b4891b` (push 28.11.2026 09:18), `eski_dosyalar/kosular/HM_MLP_kosulari.py`; test seed 42 hemen ardından başladı, 09:27'de bitti (8,8 dk; koşuyu yapanın beyanı, push saati GitHub'dan ayrıca doğrulanmadı) |
   | ALS | - | epoch'suz (K21) | gerekmez |
   | MLP (Optuna, madde 10) | 20 | [6,12,12,17,20,21,24,25,33] | test öncesi commit (`mlp-optuna` dalı, 02.12.2026); Optuna `baz` (deneme 0) seçti, hm-v1 `optuna_000` |
9. **MLP (ek model, danışman isteği):** Bölüm 3'teki 8 modelin dışında, ayrı satırda "ek model" olarak raporlanır;
   kurallar (K20-K36) aynen uygulanır. LightFM hibritle aynı girdi ve eğitim, skor `MLP([müşteri ; ürün])` + ürün
   sapması; cold desteği S1. Baz: d64, katmanlar [128, 64], dropout 0,2, lr 2e-3, L2 1e-4, id_drop 0,2, batch 8192,
   Adam. Varyantlar (K31): d128; lr 5e-3; 3 katman [256, 128, 64]; dropout 0,5 (+ baz_tekrar).
10. **Optuna ile ayar (danışmanın isteği; K31'in sabit taramasının yerine):** her modele **20
   tamamlanmış deneme** (eşit bütçe ilkesi korunur), `hm-v1-tune`, val, seed 42, denemeler sırayla. Deneme 0 ve 1
   baz ayar: eşik (K32) = max(|d0 − d1|, 0,001). Kalan 18 deneme TPE ile modelin `ARAMA_ALANI`'ndan (alan Bölüm
   3'teki baz ve 4 varyantı içerir, ilk denemeden önce commit edilir, sonradan değişmez); örnekleyici her denemede
   `TPESampler(seed=42 + tamamlanan deneme)`: yarıda kesilip devam eden çalışma kesintisizle aynı denemeleri verir.
   Hedef: tam pencere `next_distinct` T1 NDCG@10. **K33 aynen:** en iyi deneme bazı eşikten fazla geçerse o deneme
   ve baz `hm-v1` val'de 3 seed; ancak ort3 farkı > eşik ise seçilir, yoksa baz. Aşama 8-9 ve madde 8 aynen (sabit
   epoch **her model için** test öncesi commit edilir). LightFM: ayar hibrit kipte, id kipi aynı ayarı
   kullanır (madde 6 sürer). MLP'nin 4 varyantı (madde 9) yerine `ARAMA_ALANI`. Kod: `hm_model/optuna_ayar.py`;
   her koşunun `config`'inde `ayar_yontemi: optuna-v1`, `optuna_deneme`. Puanlayıcı ve paketler değişmez
   (`RULES_VERSION` 1.3 kalır; değişen yalnızca ayar seçme yöntemi).
11. **Zaman bilgisi (danışmanın isteği: "zaman noktalarını kullanın"; kural belgesi K55-K56):** LightFM (hibrit + id),
   MLP ve LightGCN'in zaman sürümleri ayrı model olarak eklenir: `hm_model/lightfm_zaman.py`, `mlp_zaman.py`,
   `lightgcn_zaman.py`. Ana model dosyası aynen kullanılır ve değiştirilmez. Zaman bileşenlerinin kodu ortak
   `hm_model/zaman.py`'dedir (tanımlar tek yerde; yeni modeller de bunu kullanır). Zaman dosyası hem ana dosyanın hem
   `zaman.py`'nin sha256'sını kontrol eder: ikisinden biri değişirse koşu başlamaz ve şablonun koşu kaydına yazdığı
   model sha256'sı da değişir. Üç zaman bileşeni var:
   - **Yakın dönem ağırlığı (bütün zaman sürümleri):** her epoch'ta eğitime giren (müşteri, ürün) çiftleri seçilir:
     çift sayısı kadar çift, w = exp(−yaş_gün/τ) ile orantılı olasılıkla (iadeli) çekilir. yaş_gün = çiftin
     eğitimdeki son alışverişinden kesime gün; ALS'deki tanımın aynısı (madde 3). Kayıp, ürün temsili, negatif
     örnekleme ve LightGCN'in grafı değişmez.
   - **Mevsim (ürün özelliği kullanan modellerde: LightFM hibrit, MLP; kural belgesi K56):** `mevsim = "ay"` iken
     skora s(ürün, ay) = <A[ay], f(ürün)> + Σ_k B_k[ay, özellik_k(ürün)] eklenir; f(ürün) = ürünün özellik
     gömmelerinin toplamı (kimlik hariç), A[ay] ayın vektörü, B_k ay × özellik sapması (ör. Aralık × örgü kazak);
     ikisi de L2'ye girer. Eğitim birimi tekil (müşteri, ürün, ay) üçlüsüdür: aynı ürün farklı aylarda alındıysa her ay
     ayrı birimdir, τ ağırlığı o aydaki son alışverişe göre; pozitif ve negatif aynı ay bağlamında karşılaştırılır.
     Negatif örneklemedeki pozitif çiftler değişmez. Tahminde ay = hedef
     haftasının ortasının ayı (cut + 3 gün), yalnızca kesim tarihinden (K27, K55). Mevsim parametreleri ana modelin
     parametrelerinden sonra kurulur, `mevsim = "yok"` iken model ana modelle birebir aynıdır (testli). Özelliği
     olmayan modellerde (LightGCN, LightFM id) mevsim terimi tanımsızdır: LightFM id, hibritin seçiminden τ'yu, readout'u
     ve ortak ayarları alır, mevsim'i yok sayar.
   - **Pooled readout (bütün zaman sürümleri; danışmanın isteği "son satın alımları ağırlıklandırma"; K56 c):**
     `readout = "havuz"` iken LightFM ve MLP'de müşteri vektörü = kimlik gömmesi + müşterinin eğitimdeki son 50
     tekil ürününün temsillerinin ağırlıklı ortalaması, ağırlık ∝ exp(−yaş_gün/τ) (aynı τ; τ yoksa eşit). Eğitimde
     pozitif ürün, tahminde aday ürün havuzdan çıkarılır (aynı tanım; ezberi ve geçmişteki adayın öz-bonusunu
     önler); ağırlıklar log ölçeğinde (eski müşteride sıfıra inmez); yeni parametre yok. LightFM id'de de
     tanımlıdır, id kipi hibritin readout seçimini alır. LightGCN'de komşuluk kenarları exp(−yaş_gün/τ) ağırlıklı
     normalize edilir (τ yoksa ana modelin grafı).
   - **Baz ve arama (K56 d, v1.5): sonuç her zaman zamanlıdır.** Baz = ana modelin bazı + τ 14, mevsim ay (LightFM
     hibrit, MLP), readout havuz (`zaman.BAZ_ZAMAN`); deneme 0-1 (K32 eşiği) ve K33'ün geri dönüşü bu zamanlı bazdır.
     `ARAMA_ALANI`'na yalnızca τ {7, 14, 28, 56} eklenir (`zaman.TAU_ALANI`); mevsim ve readout her zaman açık, ayarda
     kapatılmaz. τ 14'ün kaynağı: ALS'nin val ayarında eşiği aşan denemelerin hepsi τ 14. Bileşenler kapalıyken sürüm
     ana modelle birebir aynıdır; bu yalnızca birim testidir (kod ana modelin üstüne ekler), koşulmaz. Zamanın katkısı
     için ayrı zamansız koşu yapılmaz; karşılaştırma tabanı ana modellerin mevcut zamansız sonuçlarıdır.
   - **Protokol:** madde 10 aynen, ayrıca LightFM'de madde 6 (id kipi hibritin seçimini kullanır).
   - **Raporlama:** sonuçlar ayrı satırda raporlanır ("LightFM-zaman", "MLP-zaman", "LightGCN-zaman"), seçilen τ
     yazılır. Zamansız sonuçlar karşılaştırma tabanı olarak kalır. Bu sürümler ALS ve MLP'nin Optuna testleri ile LightFM ve MLP'nin
     eski tarama testleri görüldükten sonra eklendi; sonuç belgelerinde bu yazılır.
   - **Bundan sonraki her eğitim zamanlıdır.** LightFM (hibrit + id), MLP ve LightGCN yalnızca zaman sürümüyle
     koşulur; zamansız ayar koşulmaz. ALS zaten zamanlıdır.
     Yeni yazılan her model (SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower) zaman bilgisini kullanır; pooled
     readout (son alımların ağırlıklandırılması) ALS dışındaki bütün modellerdedir (v1.6). Zamansız not defterleri (`HM_LightFM_kaggle.py`, `HM_MLP_kaggle.py`,
     `HM_LightGCN_kaggle.py`) yalnızca biten koşuların kaydıdır.
   - **Yeni modeller için (SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower; K56 f-g):** zaman bilgisi K55'e uyar
     (yalnızca `date < cut` geçmişi ve sorgu anının takvim tarihi). Dizi modelleri alışveriş sırası + pooled readout
     (v1.6; mevsim yok), GraphSAGE ve Two-Tower üç bileşenin hepsini kullanır. Bileşenler aynı tanımla uygulanır: kod
     `hm_model/zaman.py`'den alınır, yeniden yazılmaz (K56 g). Baz ve arama yukarıdaki gibi (K56 d, v1.5-v1.6).
   - **Kapsam dışı (şimdilik):** geçen yılın aynı haftalarının popülerliği gibi `item_dyn` tabanlı mevsim ve güncellik
     özellikleri.

12. **Yeni modeller (SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower; belgenin açık bıraktığı noktalar, K25,
   K29-K30, K56 f-g) -- ONAYLANDI (6 Aralık 2026):** BERT4Rec sepet maskesi, Two-Tower fiyat bandı, K25 softmax
   referansı, belgede olmayan lr/batch/L2/wd ve `ARAMA_ALANI` aralıkları (v1.5-v1.6 zaman alanıyla: τ {7, 14, 28, 56}) kesindir; alan ilk
   denemeden sonra değişmez (madde 10). kod `hm_model/dizi.py` (dizi modellerinin ortak kodu), `sasrec.py`, `bert4rec.py`, `srgnn.py`,
   `graphsage.py`, `two_tower.py`; GraphSAGE ve Two-Tower zaman kodunu `zaman.py`'den alır ve onun sha256'sını kontrol
   eder (K56 g). Not defterleri `HM_SASRec_kaggle.py`, `HM_BERT4Rec_kaggle.py`, `HM_SRGNN_kaggle.py`,
   `HM_GraphSAGE_kaggle.py`, `HM_TwoTower_kaggle.py` (Hücre 1, 2, 2b, 3; Optuna `--model sasrec|bert4rec|srgnn|graphsage|two_tower`).
   - **Dizi düzeni (K4, K29, K30):** `veri.train` açıkça (müşteri, tarih, `ord_key`, ürün) sırasıyla dizilir; gün
     sepeti = müşterinin bir günkü olayları. Hedef = gün sonu pozisyonunda müşterinin sonraki alışveriş gününün
     sepetinden rastgele ürün (her adımda yeniden); kayıp yalnızca gün sonu pozisyonlarında. SASRec/BERT4Rec eğitimi
     müşterinin olaylarını sondan 50'lik parçalara böler (en yeni parça tahmin girdisiyle aynı biçim); SR-GNN'in her
     örneği bir gün sonu pozisyonunda biten son 20 olayın grafıdır. Tahmin girdisi müşterinin eğitimdeki son 50 (SR-GNN
     20) olayıdır.
   - **Sampled softmax (K29):** aday sınıflar = batch'teki tekil hedefler + n_train^0,75 ile orantılı iadeli 4096 negatif;
     logQ = log(q·4096) bütün adaylardan (batch hedefleri dahil) çıkarılır. Hedef sepetinin öbür ürünleri ve hedefin
     negatiflerdeki kopyaları o satırda maskelenir (aynı sepetin ürünü yanlış negatif olmaz, K30). Two-Tower aynı
     örnekleyiciyi kullanır (aynı ürünün kopyası maskelenir).
   - **K25 softmax modellerinde:** `initial_loss` eğitimsiz modelin sıcak havuzun tamamındaki softmax kaybıdır,
     `n_softmax_classes` = sıcak ürün sayısı, beklenen ln(sıcak) (K25: "softmax için ln(havuz)"). Gerekçe: sampled
     softmax + logQ'nun sıfır skordaki değeri pakete göre değişir (ölçüldü: smoke ≈ 9,0, hm-v1 ≈ 9,4) ve ne
     ln(4096 + B)'nin ne ln(havuz)'un ±%10'u içindedir. Eğitim kaybı (eğri) K29 kaybıdır.
   - **BERT4Rec sepet maskesi:** maskeleme gün sepeti düzeyindedir; maskelenen sepet girdide tek bir MASK jetonuna iner
     (sepet boyu sızmaz), hedef o sepetten rastgele ürün, kayıp yalnızca o jetonda. Parçanın son sepeti p_last,
     öbürleri p_mask olasılıkla maskelenir (her adımda yeni maske, K20); hedef ürünün sonraki tekrarları da MASK olur
     (kayıpsız). Tahminde son 49 olayın sonuna bir MASK eklenir. Gerekçe: ürün düzeyinde maske çift yönlü dikkatte
     maskelenen ürünün aynı sepetteki ürünleri görmesine izin verir (K30); sepet maskesi sonraki sepeti tahmin eden
     görevle ve K29'un hedef tanımıyla aynı biçimdedir.
   - **Zaman (K56 f-g, v1.6):** dizi modelleri alışveriş sırası + pooled readout: temsil = kodlayıcı çıktısı (SASRec
     son pozisyon, BERT4Rec MASK, SR-GNN oturum temsili) + son 50 tekil ürünün exp(−yaş/τ) ağırlıklı gömme ortalaması
     (`dizi.havuz_logit`). Eğitim örneğinin sorgu anı tahmin edilen sepetin günü (SASRec/SR-GNN sonraki sepet,
     BERT4Rec maskelenen sepet), havuz yalnızca o günden önceki olaylar; tahminde kesim ve havuz `zaman.gecmis_havuzu`
     ile birebir aynı (testli). Puanlanan her aday havuzdan çıkarılır (eğitimde bütün aday sütunları; ağırlıklar
     `zaman.havuz_agirligi` ile yeniden normalize). Baz τ 14, ayarda yalnızca τ; mevsim yok. Readout kapalıyken
     (yalnızca testte) üç model önceki kodla bit bit aynı. ALS'de readout yok (kapalı formül; yakın alımlar güvende
     zaten exp(−yaş/τ) ağırlıklı, testi görüldü).
     GraphSAGE ve Two-Tower üç bileşeni de kullanır; baz = Bölüm 3'ün bazı + τ 14, mevsim ay, readout havuz, ayarda
     yalnızca τ {7, 14, 28, 56} (K56 d-f, v1.5). GraphSAGE'de readout = müşteri-ürün kenar ortalamasının
     exp(−yaş/τ) ağırlıklı olması (LightGCN-zaman ile aynı, τ yoksa etkisiz); mevsimin özellik gömmesi = özellik
     düğümlerinin başlangıç gömmesi. Two-Tower'da readout = kullanıcı kulesinin geçmişinin K56 (c) havuzu olması (son 50
     tekil ürün, exp(−yaş/τ)). Readout hep açık olduğu için Bölüm 3'ün son 20 olay + γ ağırlığı kullanılmaz: γ ve iki
     γ varyantı (0,95; 0,7) `ARAMA_ALANI`'nda ve `VARYANTLAR`'da yok (etkisiz parametre aranmaz; γ yolu kodda yalnızca
     testte).
   - **Two-Tower:** Bölüm 3'teki "τ 0,1" softmax sıcaklığıdır, anahtarı `sicaklik` (zamanın `tau`'suyla karışmaz). Ürün
     kulesi: ürün tipi, departman, renk grubu, desen, bölüm, giysi grubu gömmeleri + fiyat bandı + log(`rel_price`) +
     (kip `featid`) kimlik (id_drop); fiyat bandı = pencerenin `item_dyn.price_mean`'inin 10 eşit dilimi (K13, her
     pencerede yeniden). Kullanıcı kulesi: K56 (c) havuzu (son 50 tekil ürün, exp(−yaş/τ)) aynı ürün kulesinden, + geçmiş
     uzunluğu (alışveriş günü kovaları 1, 2-4, 5-9, 10-19, 20+); kullanıcı kimliği yok. Eğitim birimi tekil (müşteri,
     ürün) çifti; puanlanan ürün kullanıcı geçmişinden çıkarılır (eğitimde pozitif, tahminde aday; K56 c/g ile aynı
     tanım). Belgede olmayanlar: AdamW lr 1e-3, wd 0,01, batch 2048. Ayar `featid` kipinde; `feat` (ablation A2)
     onun seçimini kullanır, bütçe dışıdır (madde 6 gibi).
   - **GraphSAGE:** tür başına ağırlıklı ortalama toplayıcı (müşteri←ürün, ürün←müşteri, ürün←özellik, özellik←ürün),
     ara katmanlarda ReLU, skor iç çarpım, BPR. Özellik değeri 0 (bilinmiyor, K12) kenar vermez. Ürün başlangıcı kimlik
     × keep (id_drop; cold'da 0), cold ürün özellik kenarlarıyla puanlanır (S1). Belgede olmayanlar (LightGCN ile aynı):
     L2 1e-4, Adam lr 1e-3, batch 8192. `torch_geometric` gerekmez (düz seyrek matris çarpımı; tam veride de aynı kod).
   - **Belirlenimcilik:** dizi modelleri ve Two-Tower `torch.use_deterministic_algorithms(True)` ile çalışır; Hücre 2b'de
     aynı seed birebir aynı olmalıdır. GraphSAGE de deterministik algoritmaları açar (`warn_only`; geri yayılım önceden
     kurulmuş Aᵀ ile) ve CPU'da birebir aynıdır; GPU'da seyrek çarpım yüzünden Hücre 2b farkı yalnızca raporlar.
     Karışık hassasiyet kullanılmaz (SR-GNN dahil).
   - **Durum:** yazıldı; smoke'ta K25, K27 ve şablonla uçtan uca koşu geçti (`unit_tests/test_yeni_modeller.py`). Hiçbiri
     `hm-v1-tune`/`hm-v1`'de koşulmadı (K46).
   - **İlk denemeden önce (zorunlu):** GPU'da Hücre 2b. SASRec, BERT4Rec, SR-GNN ve Two-Tower deterministik algoritmaları
     katı açar; CUDA'da bu kipte hiç koşulmadı: birebir aynı çıkmalı, deterministik sürümü olmayan bir işlem varsa koşu
     hata verir (o zaman `warn_only=True` ve Hücre 2b'nin eşitlik kontrolü korunur). Bellek: SASRec tam softmax
     varyantı hm-v1'de en kötü batch'te ≈ 1,7 GB (ölçüldü), T4'e sığar.

ALS ve LightFM Kişi 4'ün modelleridir: buradaki kod ortak başlangıçtır, Kişi 4'e haber verilir. Aynısı yeni modeller
için de geçerlidir (SASRec, BERT4Rec: Kişi 3; SR-GNN: Kişi 4; GraphSAGE, Two-Tower: Kişi 2).

13. **K33 "en ucuz" (10 Aralık 2026; ekip onayı bekliyor, PR #6):** eşiği aşan denemelerden en iyinin eşik içinde kalanlar (en iyi dahil) K33
   adayıdır; birden çok aday varsa ayar koşusunda ölçülen saf eğitim süresi (`train_seconds`, seed 42) en kısa
   olan K33'e gider (eşitlikte yüksek NDCG@10, sonra küçük deneme numarası). Süre kaydı yoksa `optuna_ayar.py`
   durur (K46). Önceki sürüm yalnızca en iyi denemeye bakıyordu; ALS'te beş deneme (7, 10, 11, 12, 13) eşiği
   aşıp birbirinden 0,00088 farklıydı ve deneme 10 seçildi, K33'e göre aday 7 ya da 11 (3 iterasyon) olmalıydı.
   ALS sonucu bu not ile raporlanır; yeniden koşulup koşulmayacağı danışmanla kararlaştırılır. `tuning`
   tablosuna `train_seconds` ve `k33_aday` sütunları eklendi, `exceeded` artık eşiği aşan her denemede doğru.
   Test: `unit_tests/test_model_sablonu.py::test_optuna_k33_esik_icindeki_adaylardan_en_ucuz`.
   **Oturum sınırı:** Kaggle'ın 12 saatlik oturumu için `--en-fazla-kosu N` (not defterinde `OPTUNA_KOSU_SINIRI`,
   ayar 7, diğer adımlar 4): commit N yeni koşudan sonra normal biter, aynı adım önceki çıktı Input olarak eklenip
   yeniden çalıştırılınca sürer; parça parça ayar sınırsızla aynı denemeleri verir
   (`test_optuna_oturum_siniri_sonucu_degistirmez`).

**Yerel koşu:** `python -m hm_model.optuna_ayar <adım> --model <m> --paketler ~/hm_data/packages` (not defterinin
Hücre 3'üyle aynı kod yolu; GPU'lu yerel makinede de böyle koşulur).
**Ön işleme raporu:** `python -m hm_pipeline.onisleme_raporu ... --tier v1 --out ONISLEME_RAPORU.md`.
