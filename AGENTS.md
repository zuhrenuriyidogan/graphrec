# AGENTS.md -- Bu repoda çalışan AI asistanları için talimatlar

Bu dosya, bu repoda (GraphRec / H&M Projesi) çalışan herhangi bir AI asistanının
ilk okuması gereken dosyadır. **Her anlamlı adımdan sonra bu dosya ve `özet.md`
otomatik güncellenir** -- kullanıcı tekrar istemek zorunda değildir.

## Bağlayıcı kurallar belgesi

`HM_Donmus_Kurallar_ve_Is_Plani (1).md` bu projenin **dondurulmuş kurallar
belgesidir** (v1.8; v1.3-v1.8 açıklamaları belgenin başında; v1.8'in ayrıntısı `DEGISIKLIKLER_v1.8.md`). Kurallar K-numaralıdır (K1, K2, ... K56). Hiçbir kod bu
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
hm_model/readout.py       ÖĞRENİLEN pooled readout (madde 14): DikkatHavuz (W, q, yaş kovası sapması b). Ağırlıkların tek yeri.
hm_model/dizi.py          gün sepetleri, müşterinin son 50 tekil ürünü + yaşları (bütün modeller), dizi modellerinin kaybı.
hm_model/zaman.py         çift tabanlı modellerin ortak kodu: τ ile örnekleme, mevsim, havuzun içeriği (`Gecmis`),
                          aday çıkarılmış puanlama, `ZamanKarisimi` (BPR + ürün özelliği).
                          Bağımlılık sırası: readout -> dizi -> zaman -> model.
hm_model/lightfm_dikkat.py, mlp_dikkat.py, lightgcn_dikkat.py  ana model + öğrenilen readout (ana model dosyası değişmez).
hm_model/graphsage_dikkat.py, two_tower.py  çift tabanlı modeller; sasrec.py, bert4rec.py, srgnn.py  dizi modelleri.
                          Hepsi öğrenilen readout kullanır; formüllü readout kodu repoda yoktur.
hm_model/optuna_ayar.py   Optuna ile ayar -> K33 doğrulaması -> Aşama 8 -> test (madde 10); not defterlerinde Hücre 3.
                          `graf` adımı: zamansal/standart graf karşılaştırması (v1.8 madde 4).
hm_model/funksvd.py, itemknn.py  v1.8 klasik modelleri (CPU): sapmalı MF + karesel hata; büzmeli kosinüs ItemKNN.
hm_model/aciklama.py      açıklama (atıf c_j, MLP'de gradyan × girdi), graf silmesi ile sadakat, anket malzemesi, demo verisi.
hm_model/tablolar.py      sonuç tabloları: seed ortalaması, K37 eşlenik bootstrap, Holm (önceden yazılı aile), R1-R4.
hm_model/cold_s2.py       S2 cold desteği (K40; v1.8 madde 14): en yakın 20 sıcak ürün (item_static'in
                          11 kategorik sütunu, kosinüs), softmax(sim/0,1), norm eşitleme. ID'ye bağlı 8 model kullanır.
hm_model/cold_t2.py       T2 ek analizi (K10 alt sınır, K42): koşu yapmaz, predictions_top20_full'u paketin kendi
                          puanlayıcı dosyalarıyla cold hedeflerde ölçer. Puanlayıcı değişmez.
kullanici_calismasi/      PROTOKOL.md (anket ön kaydı, onam metni) ve analiz.py (Friedman + Holm'lu Wilcoxon).
demo/index.html           demo_verisi.json'u yerelde gösteren sayfa (yalnızca sunumda; yayınlanmaz).
hm_pipeline/onisleme_raporu.py  ön işleme öncesi/sonrası + örneklem dengesi + denetim özeti -> ONISLEME_RAPORU.md

kaggle_pasteable/         # hm_pipeline ile MANTIK OLARAK BİREBİR AYNI, ama paket
                          # importu olmayan, # %% hücreli, Kaggle not defterine
                          # doğrudan yapıştırılabilir tek-dosya kopyalar.
  HM_Asama1_kaggle.py       Aşama 1'in tek dosyalık kopyası (9 hücre).
  HM_Asama2_kaggle.py       Aşama 2'nin tek dosyalık kopyası (6 hücre); girdisi Aşama 1 Kaggle çıktıları.
  HM_Asama3_kaggle.py       Aşama 3 (rec_eval/topk/puanlayıcı + R1-R4) -- 3 dosyayı /kaggle/working'e aynen
                            yazar, import eder, kaba kuvvet testini ve referansları çalıştırır (4 hücre).
  HM_Asama4_kaggle.py       Aşama 4 sızıntı denetiminin tek dosyalık kopyası (4 hücre).
  HM_{LightFM,MLP,LightGCN,GraphSAGE}_dikkat_kaggle.py, HM_{TwoTower,SASRec,BERT4Rec,SRGNN}_kaggle.py
                            öğrenilen readout'lu sekiz model; Kaggle'a Import edilecek .ipynb'leri `kaggle_notebooklari/` altında.
  uret_model_defterleri.py  not defterlerini, modellerdeki BAGIMLI sha256'larını ve aşağıdaki sha256 tablosunu yeniler.
  HM_Asama5_kaggle.py       Aşama 5: hm_pipeline/ + unit_tests/ kaynaklarını yazar, paketleri üretir/doğrular,
                            PUBLISH=True ile Kaggle Dataset (Private) oluşturur (3 hücre).
  HM_Aciklama_kaggle.py, HM_Tablolar_kaggle.py  açıklama/sadakat/anket/demo ve sonuç tabloları not defterleri.
  # Kaggle'da AYNI not defterinde sırayla: Asama1 -> 2 -> 3 -> 4 -> 5 (smoke, tune, v1; 2019: smoke, v1).
kaggle_notebooklari/KILAVUZ.md  ekibin Kaggle kılavuzu (izinli satırlar, hesaplar, adım sırası).
araclar/dogrula_tur.py    smoke doğrulama turu (`python3 araclar/dogrula_tur.py <grup>`; her adım ayrı oturum,
                          önceki çıktı Input; çalışma klasörü ~/hm_dogrula).
  # hm_pipeline/ veya unit_tests/ değişirse HM_Asama5_kaggle.py yeniden üretilir.
  # Kök dizindeki Aşama 3 dosyaları değişirse HM_Asama3_kaggle.py yeniden üretilir.

eski_dosyalar/            # eski koşuların arşivi; KULLANILMAZ, yalnızca kayıt (eski_dosyalar/README.md).
  sonuclar/                 1. bulgu: ALS, LightFM hibrit, MLP sonuç belgeleri ve üç modelin karşılaştırması.
  sonuclar/optuna_v1.7/     v1.7 Optuna turu: ALS ve MLP belgeleri, bağımsız doğrulama (v1.8'de geçersiz).
  kosular/                  o koşuların Kaggle/yerel oturum hücreleri.
                            Eski not defterleri, ayar_tablosu.py ve calistir.py git'te: commit cbcf12c.
sonuclar/                 v1.8 koşularının sonuç belgeleri (model başına bir .md; henüz yok).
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
- `~/hm_data/stage2/{smoke,tune,v1,smoke-2019,v1-2019}/` -- Aşama 2 çıktıları (events, pencere klasörleri, config, refs/, denetim raporu)
- `~/hm_data/packages/{hm-v1-smoke,hm-v1-tune,hm-v1,hm-v1-smoke-2019,hm-v1-2019}/` -- Aşama 5 yayın paketleri (SHA256SUMS ile)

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
   `.gitattributes` `*.py`, `*.ipynb`, `*.md`, `*.json` için `eol=lf` ister; yeni klonlar ayardan bağımsız LF açılır.
   Daha önce CRLF ile açılmış bir çalışma kopyası düzelmez: yeniden klonlanır ya da `git rm --cached -r .` ve
   `git reset --hard` yapılır. Doğrulama: `hm_model/sablon.py`'nin sha256'sı aşağıdaki tabloyla aynı olmalı.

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

**26 Aralık 2026 (güncel durum; aşağıdaki eski tarihli paragraflar kayıt olarak durur):**
- ALS, FunkSVD, ItemKNN (§22), LightFM-dikkat (iki kip), MLP-dikkat, LightGCN-dikkat ve GraphSAGE-dikkat: 2019 ve 2020
  testleri ile karışım testleri bitti. **Testler yeniden koşulmaz.** SR-GNN testi koşulmadı; SASRec, Two-Tower testi yok;
  BERT4Rec bırakıldı.
- `HM_Tablolar` kodu yerelde koşuldu: `sonuclar/tablolar_v1.8/`. Sonuç tabloları: `sonuclar/README.md`. R4'ü iki yılda
  da anlamlı geçen tek model ALS. Karışım keşiftir.
- **Sunum ve rapor kapsamı:** graf modelleri (LightGCN, GraphSAGE, SR-GNN), açıklanabilirlik ve kullanıcı çalışması
  gelecek döneme; sunuma ve rapora sonuç olarak konmaz.
- Rapor taslağı: `reports/DONEM_RAPORU.md`. Demo: `demo/model_hareket.html` (kayıtlı test tahminleri; canlı model yok).
- Teslim raporu (İngilizce, okul şablonu): `reports/COMP491_Final_Report_GraphRec.docx` / `.pdf`; imzalar boş.
- Kalan: sunum (28 Aralık; 12 dk sunum + 3 dk demo + 3 dk soru), son yükleme 29 Aralık.

**25 Aralık (C hesabı):** LightFM-dikkat hibrit ve id birincil testi (`test_2019`, `hm-v1-2019`) ve iki kipin karışım testi bitti; sonuçlar `sonuclar/lightfm_dikkat_v1.8/` (T1 next_distinct NDCG@10, 3 seed ortalaması: hibrit 0,01671, karışımlı 0,02265; id 0,01415, karışımlı 0,01931; modelsiz 0,01617). İkincil 2020 `test` de bitti: hibrit 0,01797 (karışımlı 0,02800), id 0,01464 (karışımlı 0,02344), modelsiz 0,02058.

**23 Aralık:** sıra `ana` → karışım (`HM_Karisim`, §21) → seçim dosyaları commit → testler (planlanan 26 Aralık; hazır olan model 24 Aralık'tan itibaren). Kimin ne yapacağı ve adım adım anlatım: `kaggle_notebooklari/KILAVUZ.md`, "Şimdi ne yapılacak". MLP-dikkat `ana` bitti (`sabit_epoch = 2`); SR-GNN `ayar` bitti. `HM_Karisim` Kaggle'da henüz koşulmadı.

**23 Aralık (öğleden sonra):** sonuç dalları `main`'de (`sonuclar/{model}_v1.8/`). ALS, FunkSVD, GraphSAGE-dikkat: `ana` + karışım (val/cv) tamam; SR-GNN: `ana` + karışım tamam (`sabit_epoch = 8`); MLP-dikkat: `ana` tamam (`sabit_epoch = 2`), karışım koşuyor; LightFM-dikkat hibrit: `ana` tamam (`sabit_epoch = 15`), `id` kipinin `ana`'sı sürüyor. LightGCN, SASRec, BERT4Rec, Two-Tower için depoda yeni sonuç yok. ALS, FunkSVD, GraphSAGE-dikkat, SR-GNN ve modelsiz seçim dosyaları `config/`'te (MLP ve LightFM bekliyor); sabit epoch'lar testten önce commit edilecek. Test açılmadı.

- **Karışım katmanı (§21, 23 Aralık; ekip ve danışman onayladı):** eğitimden sonra skor/σ + β·pop + γ·geçmiş (hm_model/gecmis_karisim.py, karisim_kos.py; yeniden eğitim yok, mevcut dosyalar değişmedi). β, γ hm-v1 val'de seçilir ve testlerden ÖNCE config/karisim_secim_{model}.json olarak commit edilir. Tune val, tek seed: LightFM 0,01397 → 0,02450, modelsiz kontrol 0,01881 (gerçek pakette doğrulandı; 6 test ve K27 geçti). Orijinal sonuçlar aynen raporlanır. Kaggle not defteri HM_Karisim (kaggle_pasteable/uret_karisim_defteri.py ile üretilir) ve test kilidi eklendi; gerçek Kaggle ortamında henüz koşulmadı.

**v1.8 (17 Aralık 2026; `DEGISIKLIKLER_v1.8.md`, danışmana tarihli ön kayıt, 19 Aralık'ta onaylandı):** Kod taramasında eski koşuları geçersiz
kılan hatalar bulundu ve düzeltildi:
- negatif ürün havuzdaysa havuzdan çıkarılmadan puanlanıyordu (4 yerde);
- graf modelleri eğitimde gelecek kenarları görüyordu (artık zamansal graf);
- Optuna oturum/devam/test korumaları eksikti.

**Bütün modeller (ALS dahil) düzeltilmiş kodla baştan koşulur.** v1.7 Optuna turunun belgeleri
`eski_dosyalar/sonuclar/optuna_v1.7/`, 1. bulgu `eski_dosyalar/sonuclar/` altındadır. Hiçbiri yeni tablolara girmez.
Kaggle'da hiçbir v1.8 ayarı henüz koşulmadı.

**Durum (Faz 1, kod):**
- **Kod:** hazır; birim testleri ve smoke doğrulama turu `özet.md`'de.
- **2019 paketleri** `~/hm_data/packages/hm-v1-smoke-2019`, `hm-v1-2019` (denetim 30/30); Kaggle'da Public Dataset
  `zhrenurydoan/hm-v1-2019-paket` (içindeki paket klasörü ve sample_id `hm-v1-2019`; dört paketin hepsi Kaggle'dan indirilip `SHA256SUMS` ile doğrulandı).
- **Smoke doğrulama turu** (`araclar/dogrula_tur.py`): bütün not defterlerini bütün adımlarıyla smoke paketlerinde
  koşar. 18 Aralık: Mac turu disk dolduğu için yarıda kaldı; Windows turunda **bütün gruplar** (bütün modeller iki
  kipiyle, CPU modelleri, olcum, HM_Aciklama, HM_Tablolar 2019 ve 2020) geçti; son kodda 265 testten 264'ü geçti, kalan ItemKNN testinin kendi bellek
  hatası (`3e24c20`) düzeltildi ve dosyası 15/15 geçti (`sonuclar/DUMAN_TURU_v1.8.md`). Turda bulunan hatalar `özet.md`'de; tek gerçek kod hatası HM_Tablolar'ın
  `kosular_*.csv` yazımıydı (düzeltildi). 2019 test oturumlarının ve `tablolar_2019`'un çıktısı tur betiğinde gizlidir
  (smoke-2019 gerçek 2019 test haftası); gizli oturum yarıda kalırsa çıktısı açılmadan silinir. Hiçbir 2019 sayısı
  okunmadı. 20 Aralık'tan beri kod da korur: `optuna_ayar test` ve `tablolar` smoke-2019'un test penceresinde
  `HM_GIZLI_2019=1` (yalnızca tur betiği koyar) yoksa DUR verir; model ve şablon sha256'ları değişmedi.
- **18 Aralık ek (`DEGISIKLIKLER_v1.8.md` madde 12–13, sonuç görülmeden):** K33 "en ucuz" `fit_seconds` (saf
  `fit_epoch` süresi) ile seçer; yedi model deterministik algoritmaları `warn_only=True` ile açar (GPU eşitliği Hücre
  2b'de); sadakat çıktısında betimsel atıf payı; HM_Tablolar bütün koşuların aynı şablon/model sha256'sından geldiğini
  denetler (`tablolar.kod_tutarliligi`); sınırlamalar ve Faz 5 tanıları yazıldı. Smoke turu bu değişikliklerle
  koşuldu ve geçti.
- **Faz 2 ölçümü ve bütçe kararı (22 Aralık 2026):** duman testleri ve `olcum`'lar koşuldu (A ve B madde 15'ten sonra
  yeniden). Karar (v1.8 madde 6): **N = 8**, cv1/cv2 yalnızca seed 42, val 3 seed (`optuna_ayar.N_DENEME = 8`,
  `CV_SEEDLER = (42,)`, `BUTCE_KARARI = "2026-12-22"`). Kota 26 Aralık'taki Kaggle yenilemesi sayılmadan okundu
  (ifadenin okunuşu, kural değişikliği değil); A'da LightGCN-dikkat N = 12'de ücretsiz sınırı tek başına aşıyor (24,9 > 24 saat; Colab Pro kullanılmaz), kural 8
  verir; GraphSAGE-dikkat Kaggle'a sığmadığı için sunucuda koşar (§20); 8 en alt basamak, 26 Aralık yenilemesi sayılmadığı için öbür hesaplar N'yi değiştiremez. Ek modeller çekirdeklerin `ana`'sından sonra 26 Aralık'ta yenilenen kotayla koşulabilir, yetmezse §10 sırasıyla bırakılır (`DEGISIKLIKLER_v1.8.md` §17). Yalnızca
  `optuna_ayar.py` değişti, model sha256'ları aynı: duman ve `olcum` geçerli. Hesap tablosu `özet.md`'de.
- **LightGCN-dikkat (ekip kararı, 23 Aralık; §20 eki):** sunucuda değil, A'nın Kaggle'ında koşar; bütün adımları aynı cihazda. GraphSAGE-dikkat sunucuda kalır.
- **Faz 3 sonu:** `ana` bitince karışım (`HM_Karisim`, §21), seçim JSON'ları testten önce commit edilir (kılavuz).
- **Sırada (Faz 3):** her hesap not defterini yeni `main`'den içe aktarır; `OPTUNA_ADIM = "ayar"`, kendi `olcum` çıktısı
  Input olarak ekli (deneme 2'den sürer); sonra `dogrula` → `ana` (5 koşu) → sabit epoch (5 değerin alt medyanı).
- **Etiket (Faz 2 kodu):** `faz2-s2` = `8407eae` (`main`, 21 Aralık): S2 birleştirildikten sonraki kod, Windows'ta tam
  test 292/292. Kaggle not defterleri bu etiketten alınır; `faz2-baslangic`'ten alınmış not defteriyle yapılan duman testi
  tekrarlanır.
- **Önceki etiket:** `faz2-baslangic` = `3e24c20` (dal `v1.8-oyku-gelistirme`, GitHub'da): Faz 2'ye başlanan, testleri
  geçen kod. Dal 19 Aralık'ta `main`'e birleştirildi (PR #11). v1.8 ön kaydı danışmana gönderildi ve 19 Aralık
  2026'da onaylandı (hiçbir ayar ya da test sonucu görülmeden); kurallar dondu.
- **Kaggle kılavuzu:** `kaggle_notebooklari/KILAVUZ.md`.
- **S2 + T2 (21 Aralık, ekip kararıyla 21 Aralık'ta `main`'e birleştirildi, danışmana bildirildi; `DEGISIKLIKLER_v1.8.md` madde 14; Windows'ta tam test 292/292):**
  - ID'ye bağlı 8 model (ALS, FunkSVD, ItemKNN, LightFM-dikkat id, LightGCN-dikkat, SASRec, BERT4Rec, SR-GNN) cold ürünü
    artık −1e9 ile dışlamıyor, S2 ile puanlıyor (`cold_support = "S2"`).
  - T1 ve eğitim değişmez. T3'te ID'ye bağlı modeller cold hedeflerden de puan alabilir.
  - T2 yalnızca ek analizdir: `python3 -m hm_model.cold_t2 --paket … --sonuclar … --pencere test --modeller …`
    (çıktı `{sonuclar}/cold/t2_*.csv`).
  - Not defterleri yeniden üretildi. Dal birleşirse dört hesap yeni kopyayı içe aktarır; eski kopyalarla v1.8 koşusu
    yapılmamıştı.
- **§15 düzeltmesi (21 Aralık, dal `zamansal-son-hafta-soguk`; `DEGISIKLIKLER_v1.8.md` madde 15):** GraphSAGE-dikkat tune
  `olcum`'u (val NDCG@10 0,0012, R1'in altında) incelenirken bulundu: zamansal grafta ilk satışı son 7 günde olan ürünler
  eğitimde hiç geçmiyor, tahminde ise sıcak havuzda kenarlarıyla puanlanıyordu (tune top-10'unun %90'ı). Artık
  GraphSAGE-dikkat ve LightGCN-dikkat bu ürünleri tahminde cold gibi puanlar (kenar yok; GraphSAGE S1, LightGCN S2).
  Yalnızca bu iki modelin dosyası ve `aciklama.py` değişti; standart grafta her şey birebir aynı.
  - **Yeniden koşacaklar:** A (LightGCN-dikkat) ve B (GraphSAGE-dikkat): duman testi + `olcum`, yeni not defteriyle,
    yeni oturumda, eski çıktı Input olarak eklenmeden. Öbür modeller ve hesaplar hiçbir şeyi yeniden koşmaz.
  - **Açık sorun:** düzeltmeden sonra da GraphSAGE-dikkat tune top-10'unda 32 farklı ürün var (NDCG 0,0045 < R1 0,0049);
    kod değiştirilmez, sınırlama olarak raporlanır.
- **22 Aralık, A hesabı ve yerel `olcum` (`sonuclar/OLCUM_v1.8.md`, ham kayıt `sonuclar/olcum_v1.8/`):** LightGCN-dikkat
  (§15'ten sonra, Kaggle T4) duman testi geçti, tune val 0,01091, ihtiyaç N 20/12/8: 28,3 / 24,9 / 19,6 saat. ALS
  (yerel CPU) 0,01626, 1,1 / 1,0 / 0,75 saat. FunkSVD yerel GPU'da (`~/hm_data/venv_gpu`, §16) 0,01139, 24,7 / 21,4 /
  16,4 saat. ItemKNN koşulmaz (§16). Yerel paketler Kaggle dataset'leriyle byte byte aynı; `hm-v1-2019` yerelde
  (içi açılmadı). Yerel sonuç klasörü `~/hm_data/results_v18`. Bütçe kararı sonradan verildi (§17).
- **22 Aralık, B ve D `olcum` (aynı rapor):** GraphSAGE-dikkat (§15'ten sonra) duman geçti; tune aynı seed'le farklı
  (0,00709 / 0,00560, K32 eşiği ≈ 0,0015); ihtiyaç 47,9 / 41,4 / 31,7 saat, yani N = 12 B'ye tek başına sığmıyor.
  SR-GNN 0,01075 (25,4 / 21,9 / 16,8), MLP-dikkat 0,01086 (12,1 / 10,5 / 8,0), SASRec 0,01086 (24,2 / 21,0 / 16,1);
  üçü aynı seed'le birebir aynı. B ve D'nin duman testleri geçti (K27; Hücre 2b GraphSAGE dışında birebir). C hesabı
  ve Two-Tower bekleniyor.

| Hesap | Çekirdek | Ek |
|---|---|---|
| A | LightGCN-dikkat (+ `graf` adımı) | Two-Tower |
| B | GraphSAGE-dikkat | SR-GNN |
| C | LightFM-dikkat hibrit + id | BERT4Rec |
| D | MLP-dikkat | SASRec |
| Yerel CPU | ALS, FunkSVD, ItemKNN | — |

**Adım sırası** (`OPTUNA_ADIM`, Hücre 1'in başında):
- `olcum` → `ayar` → (`graf`) → `dogrula` → `ana` → `test_2019` (birincil, `hm-v1-2019`) → `test` (2020, ikincil).
- Her adım ayrı Commit; önceki oturumun çıktısı Add Input ile eklenir.
- Hücre 3 girdileri çelişki denetimiyle birleştirir. Oturum süresi (11,5 sa) her koşudan önce denetlenir.
- `OPTUNA_KOSU_SINIRI` / `--en-fazla-kosu` not defterlerinden kaldırıldı.

**Test koruması:**
- `ana` bitmiş olmalı.
- `--sabit-epoch` hesaplanan alt medyana eşit olmalı.
- Aynı paket altında başka ayarın testi varsa DUR.
- Atlanan koşunun yapılandırması ve kod sha256'ları istenenle aynı olmalı.

**Sabit epoch** (madde 8): test öncesi Talha'ya gönderilir ve git'e işlenir.

**Açıklama ve anket:**
- Anket modeli önceden sabit: LightGCN-dikkat, seçilen ayarın hm-v1 val seed 42 ağırlıkları.
- `HM_Aciklama` (`ADIM` = `anket` | `sadakat` | `demo`) ürünleri fotoğrafsız metin kartlarıyla gösterir.
- Anket protokolü `kullanici_calismasi/PROTOKOL.md`; analiz `kullanici_calismasi/analiz.py`.

**Tablolar:** `HM_Tablolar` (`DONEM` 2019 | 2020). Seed ortalaması esas; K37 aralıkları birincil; Holm yalnızca
önceden yazılı ailede (her model − R4, LightGCN-dikkat − ALS, GraphSAGE-dikkat − ALS, zamansal − standart graf).

Aşama 1-5 tamam. 2020 paketleri Kaggle'da: `zhrenurydoan/hm-v1-smoke`, `hm-v1-tune`, `hm-v1-ana`; sample_id
`hm-v1-smoke`, `hm-v1-tune`, `hm-v1`. Kalan aşamalar: `YOL_HARITASI.md`.

**Yerel komut:** `python -m hm_model.optuna_ayar ayar|graf|dogrula|ana|test --model <m> [--kip …]
[--paket-test hm-v1-2019]`. Varsayılan sonuç klasörü: `~/hm_data/results_optuna/`.

**Herkes aynı kodla eğitir.** Model sahibi yalnızca `ModelArayuzu`'nu yazar; geri kalan her şey
`hm_model/sablon.py`'dedir (README §6). Kaggle not defterleri şablonun ve model dosyasının **gömülü kopyasını**
taşır; `hm_model/*.py` değişince `python kaggle_pasteable/uret_model_defterleri.py .` ile hepsi yeniden üretilir
ve ekip yeni kopyayı kullanır.

**Kod sürümü:** her koşu `params_seed*.json` (`code`) ve `run_manifest_seed*.json` içine
`template_sha256` ve `model_sha256` yazar. Güncel değerler (bu değerlerle üretilmemiş sonuçların kırılım/popbias
tabloları farklı tanımla üretilmiş olabilir; Aşama 11 bunları ayırır):

| Dosya | sha256 |
|:---|:---|
| hm_model/gecmis_karisim.py | `1fbf012e6dd5da6430f92a4999dc0394a20385e755ed0a2f38cbdf3ef3314233` |
| hm_model/karisim_kos.py | `04a59df0044430489fdccd51f087793203b905a630735d01d1fcf610ba8ed4f6` |
| hm_model/karisim_defter.py | `468159ecc6b71dbc632cfbe01357d6db188c841907997b28617de9eef93235a7` |
| hm_model/karisim_tablo.py | `9d89740c02cd03e947cd0d1ed5e08071f3b13d752f992323708fd25b41c4a049` |
| hm_model/sablon.py | `e0348c38b926cdbdaeb6ca10b7972b66b326d923a598fda49f5f53a779a28659` |
| hm_model/lightgcn.py | `7f147ec58c2ebffb250c90299cc2842aa4c3d6fc73b4b9d9e5faca345e323996` |
| hm_model/aciklama.py | `115c6e6d6619b359c512a259c87452dd0b5aa6af22ad1da8a6c11f3bf68cdc18` |
| hm_model/tablolar.py | `8b474961720f6c059cb0bad0b7824142ce301e135ee3933f9d87c78afa0c99ba` |
| hm_model/als.py | `4021ef9b35a2a6269ac00b7bb353a6061888bbf9ee0dbdfee556dff1159c4fab` |
| hm_model/funksvd.py | `9dd2983c39c1f90e48f1c442e6041d7e95f37620623934a946a077df198f5751` |
| hm_model/itemknn.py | `85dca1a212721966a3516f861a726daa6e7737e7ce2bdb666a6b955c94c98d29` |
| hm_model/lightfm.py | `f85b92eca24db7f3e44edeaefddaf988eeab5c424f40f282740fd954d041683b` |
| hm_model/mlp.py | `1681db2acb2d1b517573f9a613bd37084487fa8eee774c4851efc17288802adf` |
| hm_model/optuna_ayar.py | `5e281303899d03c9180a6cf1ba12a878dcfa5dc54c13bcbde897d5cef395f1ae` |
| hm_model/zaman.py | `95b1fb1d28f82907aba2fed32f1cae0bc0f7244d130378d0726b4d115f593c8f` |
| hm_model/dizi.py | `6b3ae2fa9da3463ce701c8f1d611e005a9f04f4abf38865d2756eae45a34fa5a` |
| hm_model/sasrec.py | `88eba9c82e8029c5bb3174023f52fa21909480b6630169435fc064f45833e194` |
| hm_model/bert4rec.py | `7c104f58a48e76c6e9f4edc5debb16fc97ca7065e13315a92d5a023bde36b2dc` |
| hm_model/srgnn.py | `8c99f3d13c2dbb2dec21d2db490298348fe7546eaaf3ab3913fda55316b3c2cd` |
| hm_model/two_tower.py | `9f8d38ce09b79ee25a6cab59a1c36d7a4744b998fcef1ba9883650b71939a46a` |
| hm_model/readout.py | `42bd683ffa3537c78027ecc9b1fb342907e98879734f3162ec5080185fc960ee` |
| hm_model/lightfm_dikkat.py | `d951d4c5390e0b578dc79f87269098adff2f5318fee5e7473016d9436da6753a` |
| hm_model/mlp_dikkat.py | `53ccca4413b545bf66c674c01a05dc776a452add5b28fde1eed6cec68b7ee58c` |
| hm_model/lightgcn_dikkat.py | `ba4edf301377e5367df628466ef5935d0db61f415b715ec904d47c3db90f46a0` |
| hm_model/cold_s2.py | `2a303057110eb7b80956ef252b51842bdfb7b4269424cf2fd0e3c0c325359de0` |
| hm_model/cold_t2.py | `23d5f7c56eda32a92d4e737589cf9e8be6c9908c4e4e5acdc5e785409fff01f1` |
| hm_model/graphsage_dikkat.py | `df54947c5d3b5655e05f49b6a062f20eb4d10fb49884fd576e21e8f830210dba` |

1. bulgunun (eski_dosyalar/) model sha256'ları (yalnızca `ARAMA_ALANI` eklenmeden önceki sürüm; model mantığı aynı): lightgcn
`432a53b8…`, als `bf84f965…`, lightfm `50e6109f…`, mlp `e0257239…`. Optuna koşuları yukarıdaki değerleri taşır. ALS ve MLP Optuna koşuları `optuna_ayar.py` `abe1639d…` ile yapıldı
(sonraki sürümler yalnızca zaman ve yeni modellerin adlarını tanır ve kipli model listesini genelleştirir; ALS/MLP
için davranış aynı). Her model
bağımlı olduğu dosyaların sha256'sını `BAGIMLI` sözlüğünde taşır; biri değişirse model yüklenmez. Değerleri ve bu tabloyu
`kaggle_pasteable/uret_model_defterleri.py` yazar.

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
   `TPESampler(seed=42 + tamamlanan deneme)` (v1.8: hata veren deneme FAIL kaydedilir ve tekrarlanmaz; deneme dizisi
   oturumların nerede kesildiğine bağlı olabilir, bu yüzden "kesintisizle aynı denemeler" iddiası yapılmaz).
   Hedef: tam pencere `next_distinct` T1 NDCG@10. **K33 aynen:** en iyi deneme bazı eşikten fazla geçerse o deneme
   ve baz `hm-v1` val'de 3 seed; ancak ort3 farkı > eşik ise seçilir, yoksa baz. Aşama 8-9 ve madde 8 aynen (sabit
   epoch **her model için** test öncesi commit edilir). LightFM: ayar hibrit kipte, id kipi aynı ayarı
   kullanır (madde 6 sürer). MLP'nin 4 varyantı (madde 9) yerine `ARAMA_ALANI`. Kod: `hm_model/optuna_ayar.py`;
   her koşunun `config`'inde `ayar_yontemi: optuna-v1`, `optuna_deneme`. Puanlayıcı ve paketler değişmez
   (`RULES_VERSION` 1.3 kalır; değişen yalnızca ayar seçme yöntemi).
11. **Zaman bilgisi (danışmanın isteği: "zaman noktalarını kullanın"; kural belgesi K55-K56).** Her eğitim zamanlıdır. Üç yol:
   - **Yakın dönem örneklemesi (çift tabanlı modeller: LightFM, MLP, LightGCN, GraphSAGE, Two-Tower):** her epoch'ta (müşteri,
     ürün) çiftleri w = exp(−yaş_gün/τ) ile orantılı olasılıkla (iadeli) çekilir. yaş_gün = çiftin eğitimdeki son
     alışverişinden kesime gün (ALS ile aynı tanım, madde 3). Baz τ 14; Optuna τ {7, 14, 28, 56} arar (`zaman.TAU_ALANI`). τ
     yalnızca hangi çiftin ne sıklıkta eğitileceğini belirler; readout'ta yoktur (madde 14).
   - **Mevsim (ürün özelliği kullananlar: LightFM hibrit, MLP, GraphSAGE, Two-Tower):** skora <A[ay], f(ürün)> +
     Σ_k B_k[ay, özellik_k(ürün)] eklenir; f = özellik gömmelerinin toplamı (kimlik hariç). Eğitim birimi (müşteri, ürün, ay);
     pozitif ve negatif aynı ayda karşılaştırılır. Tahminde ay = cut + 3 günün ayı, yalnızca kesimden (K27, K55). Her zaman
     açıktır, aranmaz. LightGCN ve LightFM id'de özellik olmadığı için yoktur.
   - **Dizi modelleri (SASRec, BERT4Rec, SR-GNN):** zaman, alışveriş sırası ve readout'un yaş kovalarıyla girer; τ ve mevsim yok.
   - **Raporlama:** zamansız ALS/MLP/LightFM sonuçları karşılaştırma tabanıdır. Bu sürümler ALS ve MLP'nin Optuna testleri ile
     LightFM ve MLP'nin eski tarama testleri görüldükten sonra eklendi; sonuç belgelerinde bu yazılır (K46).
   - **Kapsam dışı:** geçen yılın aynı haftalarının popülerliği gibi `item_dyn` tabanlı mevsim ve güncellik özellikleri.

12. **Yeni modeller (SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower; belgenin açık bıraktığı noktalar, K25,
   K29-K30, K56 f-g) -- ONAYLANDI (6 Aralık 2026):** BERT4Rec sepet maskesi, Two-Tower fiyat bandı, K25 softmax
   referansı, belgede olmayan lr/batch/L2/wd ve `ARAMA_ALANI` aralıkları kesindir; alan ilk
   denemeden sonra değişmez (madde 10). kod `hm_model/dizi.py` (dizi modellerinin ortak kodu), `sasrec.py`, `bert4rec.py`, `srgnn.py`,
   `graphsage_dikkat.py`, `two_tower.py`. Not defterleri `kaggle_notebooklari/` (Hücre 1, 2, 2b, 3). Readout madde 14'te.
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
   - **Two-Tower:** Bölüm 3'teki "τ 0,1" softmax sıcaklığıdır, anahtarı `sicaklik` (zamanın `tau`'suyla karışmaz). Ürün
     kulesi: ürün tipi, departman, renk grubu, desen, bölüm, giysi grubu gömmeleri + fiyat bandı + log(`rel_price`) +
     (kip `featid`) kimlik (id_drop); fiyat bandı = pencerenin `item_dyn.price_mean`'inin 10 eşit dilimi (K13, her
     pencerede yeniden). Kullanıcı kulesi: öğrenilen havuz (madde 14) aynı ürün kulesinden, + geçmiş
     uzunluğu (alışveriş günü kovaları 0, 1, 2-4, 5-9, 10-19, 20+; eğitimde yalnızca o alışverişten önceki günler sayılır).
     Bölüm 3'ün son 20 olay + γ ağırlığı kullanılmaz; kullanıcı kimliği yok. Eğitim birimi tekil (müşteri,
     ürün) çifti; puanlanan ürün kullanıcı geçmişinden çıkarılır (eğitimde pozitif, tahminde aday; K56 c/g ile aynı
     tanım). Belgede olmayanlar: AdamW lr 1e-3, wd 0,01, batch 2048. Ayar `featid` kipinde; `feat` (ablation A2)
     onun seçimini kullanır, bütçe dışıdır (madde 6 gibi).
   - **GraphSAGE:** tür başına ağırlıklı ortalama toplayıcı (müşteri←ürün, ürün←müşteri, ürün←özellik, özellik←ürün),
     ara katmanlarda ReLU, skor iç çarpım, BPR. Özellik değeri 0 (bilinmiyor, K12) kenar vermez. Ürün başlangıcı kimlik
     × keep (id_drop; cold'da 0), cold ürün özellik kenarlarıyla puanlanır (S1). Belgede olmayanlar (LightGCN ile aynı):
     L2 1e-4, Adam lr 1e-3, batch 8192. `torch_geometric` gerekmez (düz seyrek matris çarpımı; tam veride de aynı kod).
   - **Belirlenimcilik (v1.8):** bütün modeller CPU'da aynı seed'le birebir aynıdır (ölçüldü: her model ve kip, 2 epoch,
     kayıplar ve 500 müşterinin skorları). Dizi modelleri, Two-Tower, MLP-dikkat, LightFM-dikkat ve FunkSVD
     deterministik algoritmaları `warn_only=True` ile açar (18 Aralık: deterministik sürümü olmayan bir CUDA işlemi koşuyu
     düşürmesin diye; CPU'da sonuç değişmez, şablon cuBLAS ayarını CUDA başlamadan yapar). LightGCN-dikkat ve
     GraphSAGE-dikkat de `warn_only` ile açar ve geri yayılımı satır paralel CSR çarpımıyla yapar (LightGCN'de komşuluk simetrik,
     GraphSAGE'de önceden kurulmuş Aᵀ). v1.8'den önce LightGCN-dikkat (fark 4,5e-8) ve LightFM-dikkat (3,6e-7) birebir
     aynı değildi. GPU'da Hücre 2b farkı ölçer; kalan fark K32'nin baz/baz tekrarı eşiğine girer.
     Karışık hassasiyet kullanılmaz (SR-GNN dahil).
   - **İlk denemeden önce (zorunlu):** GPU'da Hücre 2b. SASRec, BERT4Rec, SR-GNN ve Two-Tower
     CUDA'da hiç koşulmadı: Hücre 2b bunlarda ve MLP-dikkat'te birebir aynılığı şart koşar (farklıysa duman oturumu durur; önceden yazılı devam kuralı v1.8 madde 12: fark raporlanır,
     not defterinde `AYNI_SEED_SARTI = False`, K32 eşiği gürültüyü kapsar);
     LightFM, LightGCN ve GraphSAGE'de farkı raporlar. Bellek: SASRec tam softmax
     varyantı hm-v1'de en kötü batch'te ≈ 1,7 GB (ölçüldü), T4'e sığar.

13. **K33 "en ucuz" (10 Aralık 2026; ekip onayı bekliyor, PR #6):** eşiği aşan denemelerden en iyinin eşik içinde kalanlar (en iyi dahil) K33
   adayıdır; birden çok aday varsa ayar koşusunda ölçülen saf eğitim süresi (`fit_seconds`: yalnızca `fit_epoch` çağrıları, epoch arası değerlendirme hariç; 18 Aralık'a kadar
   duvar saati `train_seconds` idi; seed 42) en kısa
   olan K33'e gider (eşitlikte yüksek NDCG@10, sonra küçük deneme numarası). Süre kaydı yoksa `optuna_ayar.py`
   durur (K46). Önceki sürüm yalnızca en iyi denemeye bakıyordu; ALS'te beş deneme (7, 10, 11, 12, 13) eşiği
   aşıp birbirinden 0,00088 farklıydı ve deneme 10 seçildi, K33'e göre aday 7 ya da 11 (3 iterasyon) olmalıydı.
   ALS sonucu bu not ile raporlanır; yeniden koşulup koşulmayacağı danışmanla kararlaştırılır. `tuning`
   tablosuna `train_seconds` (v1.8 sonrası ayrıca `fit_seconds`) ve `k33_aday` sütunları eklendi, `exceeded` artık eşiği aşan her denemede doğru.
   Test: `unit_tests/test_model_sablonu.py::test_optuna_k33_esik_icindeki_adaylardan_en_ucuz`.
   v1.8: `params`'a GPU adı ve epoch başına süre yazılır; adayların GPU'ları farklıysa `tablo` uyarır.

14. **Öğrenilen pooled readout (danışmanın geri bildirimi; `DEGISIKLIKLER_v1.7.md`, onaylandı).** ALS dışındaki bütün
   modellerde aynı tanım, tek kod (`hm_model/readout.py`):
   - **Ağırlık:** a_j = softmax(qᵀ tanh(W v_j) + b[yaş kovası_j]), havuz = Σ a_j v_j. W, q, b modelle birlikte öğrenilir: d 64'te
     4096 + 64 + 8 = 4168, d 128'de 16520 ağırlık. b sıfırdan başlar: yakın alımın önemi önceden verilmez. exp(−yaş/τ) yok.
   - **Yaş kovaları (gün):** 1-7, 8-14, 15-28, 29-56, 57-112, 113-224, 225-364, 365+. Havuz = son 50 tekil ürün.
   - **İçerik:** eğitimde yalnızca tahmin edilen alışverişten önceki günler, yaş o güne göre; tahminde kesimden önceki bütün
     geçmiş. Puanlanan ürün havuzdan çıkarılır (eğitimde ve tahminde). Boş havuz sıfır vektördür.
   - **Temsil:** LightFM/MLP müşteri = kimlik + havuz; LightGCN/GraphSAGE müşteri düğümü + son katman ürün vektörlerinin havuzu
     (kenarlar eşit ağırlıklı; LightGCN'de katman ağırlıkları da öğrenilir, katman + 1 parametre); Two-Tower kullanıcı kulesi =
     havuz + geçmiş uzunluğu; dizi modelleri kodlayıcı çıktısı + havuz.
   - **Protokol:** madde 10; LightFM id, hibritin seçimini kullanır (madde 6). Ayar baştan yapılır, eski ayar taşınmaz.
   - ALS'de readout yok: kapalı formül, yakın alımlar güvende zaten ağırlıklı, testi görüldü.

15. **v1.8 (17 Aralık 2026; `DEGISIKLIKLER_v1.8.md`, danışmana tarihli ön kayıt, hiçbir ayar ve test koşulmadan önce):**
   - **Negatif LOO:** BPR negatifi (Two-Tower'da softmax adayı) havuzdaysa havuzdan çıkarılarak puanlanır
     (`zaman.satir_adaylari`, `ortak_adaylar`).
   - **Zamansal graf (LightGCN/GraphSAGE baz `graf="zamansal"`):**
     - eğitim birimi (müşteri, ürün, hafta);
     - hafta k yalnızca ilk alımı H_k'den önce olan kenarların grafıyla yayılır;
     - havuz ve yaşlar H_k'ye göre;
     - negatifler H_k'den önce satılmış ürünlerden, o haftanın alımları hariç;
     - haftalar 8 batch'lik parçalar halinde karıştırılır;
     - k = 0 grafı tahmin grafına eşittir;
     - `standart` yalnızca karşılaştırma için (`graf` adımı).
   - **2019 birincil test** (`hm-v1-2019`; pencereler 364 gün geri, paketin kendi puanlayıcı kopyası, R1-R4 paket
     üretiminde yok, W = 14). Sabit epoch kuralı "epoch sayısı"dır.
   - **İstatistik:** seed ortalaması esas; K37 aralıkları birincil; Holm yalnızca önceden yazılı ailede.
   - **Bütçe kuralı:** N 20/12/8; N = 8'de `ana` cv1/cv2 tek seed.
   - **Yeni modeller:** FunkSVD ve ItemKNN (Surprise kullanılmaz, gerekçe belgede); öz-benzerlik atılır (önceden
     yazılı).
   - **Açıklama:** c_j = a_j·⟨v_j, v_i⟩ (MLP'de gradyan × girdi). Birincil sadakat ölçütü graf silmesidir;
     havuzdan silme nokta çarpımlı modellerde yalnızca tutarlılık kontrolüdür (cebirsel özdeşlik).
   - **Anket:** LightGCN-dikkat, metin kartları, Latin kare.

ALS ve LightFM Kişi 4'ün modelleridir: buradaki kod ortak başlangıçtır, Kişi 4'e haber verilir. Aynısı yeni modeller
için de geçerlidir (SASRec, BERT4Rec: Kişi 3; SR-GNN: Kişi 4; GraphSAGE, Two-Tower: Kişi 2).

**Yerel koşu:** `python -m hm_model.optuna_ayar <adım> --model <m> --paketler ~/hm_data/packages` (not defterinin
Hücre 3'üyle aynı kod yolu; GPU'lu yerel makinede de böyle koşulur).
**Ön işleme raporu:** `python -m hm_pipeline.onisleme_raporu ... --tier v1 --out ONISLEME_RAPORU.md`.
