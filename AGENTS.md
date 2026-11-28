# AGENTS.md -- Bu repoda çalışan AI asistanları için talimatlar

Bu dosya, bu repoda (GraphRec / H&M Projesi) çalışan herhangi bir AI asistanının
ilk okuması gereken dosyadır. **Her anlamlı adımdan sonra bu dosya ve `özet.md`
otomatik güncellenir** -- kullanıcı tekrar istemek zorunda değildir.

## Bağlayıcı kurallar belgesi

`HM_Donmus_Kurallar_ve_Is_Plani (1).md` bu projenin **dondurulmuş kurallar
belgesidir** (v1.3; v1.3 açıklamaları belgenin başındaki tabloda). Kurallar K-numaralıdır (K1, K2, ... K54). Hiçbir kod bu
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
hm_model/ayar_tablosu.py  Aşama 7 tuning csv üretici (K31-K33); not defterlerinde Hücre 3.
hm_model/calistir.py      yerel koşucu: bir modelin varyant/seed'lerini sırayla şablondan geçirir.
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
  HM_LightGCN_kaggle.py     LightGCN not defteri (şablon + lightgcn.py gömülü; Hücre 3 batch süre ölçümü).
  HM_ALS_kaggle.py          ALS not defteri (şablon + als.py gömülü).
  HM_LightFM_kaggle.py      LightFM not defteri (şablon + lightfm.py gömülü; KIP = hibrit | id).
  HM_MLP_kaggle.py          MLP not defteri (şablon + mlp.py gömülü).
  uret_model_defterleri.py  yukarıdaki 5 model not defterini hm_model/*.py'den yeniden üretir.
  kosular/                  modellerin koşu oturumları (ayar, val/CV, test); HM_MLP_kosulari.py yerelde doğrudan çalışır.
  HM_Asama5_kaggle.py       Aşama 5: hm_pipeline/ + unit_tests/ kaynaklarını yazar, paketleri üretir/doğrular,
                            PUBLISH=True ile Kaggle Dataset (Private) oluşturur (3 hücre).
  # Kaggle'da AYNI not defterinde sırayla: Asama1 -> 2 -> 3 -> 4 -> 5 (smoke, tune, v1).
  # hm_pipeline/ veya unit_tests/ değişirse HM_Asama5_kaggle.py yeniden üretilir.
  # Kök dizindeki Aşama 3 dosyaları değişirse HM_Asama3_kaggle.py yeniden üretilir.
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
`hm-v1-smoke`, `hm-v1-tune`, `hm-v1`). Aşama 6 (duman testi) LightGCN, ALS, LightFM için yerelde tamam.
**LightFM hibrit Aşama 7-9'u bitirdi** (ayar -> baz; sabit epoch 5; test NDCG@10 0,00596 ± 0,0002; sonuçlar ve
yorum `sonuclar/LIGHTFM_HIBRIT.md`, Kaggle hücreleri `kaggle_pasteable/kosular/`). **ALS Aşama 7-9'u bitirdi** (ayar ->
baz, K33'te f256 eşiği geçemedi; test NDCG@10 0,01917, 3 seed; `sonuclar/ALS.md`); ALS testi danışmanın isteğiyle
28 Kasım'da, dondurmadan önce koşuldu (epoch'suz, K35 gerekmez). **MLP** (danışmanın istediği ek klasik model,
Bölüm 3'teki 8 modelin dışında; `hm_model/mlp.py`; Ekip kararları madde 9) **Aşama 7-9'u bitirdi**, yerelde (RTX 4060)
`kaggle_pasteable/kosular/HM_MLP_kosulari.py` ile: ayar -> baz (hiçbir varyant eşiği aşmadı); sabit epoch 20
(e = [6,12,12,17,20,21,24,25,33], testten önce commit `4b4891b`); test NDCG@10 0,00559 ± 0,0002 (val/CV'de
LightFM'in biraz üstünde, testte biraz altında); `sonuclar/MLP.md`.
Sırada LightFM id, LightGCN. Kalan aşamaların ayrıntısı ve ortak araçların durumu: `YOL_HARITASI.md`.

**Sabit epoch yöntemi (K35):** "Ekip kararları" madde 8.

**Kaggle koşu düzeni (model sahipleri için):** not defteri `HM_<Model>_kaggle.py`; Hücre 2 bir döngüyle
değiştirilip her oturum **Save & Run All (Commit)** ile arka planda koşulur (`/kaggle/working` oturum kapanınca
silinir). Oturum 1: `hm-v1-tune` 6 ayar koşusu + Hücre 3; Oturum 2: `hm-v1-ana` val/cv1/cv2 × 3 seed;
**Oturum 2 ile 3 arasında (K35):** 9 en iyi epoch ve hesaplanan `SABIT_EPOCH` Kişi 1'e verilir ve
`config_hm_v1.json`'a ya da koşu dosyasına yazılıp commit edilir (madde 8); test ancak bundan sonra koşulur. Oturum 3: test × 3 seed, `TEST_ONAY=True`,
`SABIT_EPOCH`; her seed bir kez, sonuca bakıp hiçbir şey değişmez (K36). Örnek:
`kaggle_pasteable/kosular/HM_LightFM_hibrit_kosulari.py`.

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
| hm_model/lightgcn.py | `432a53b832fe8c3929263ac6d2110233a64393a3daa6ba264071e24ab4616ba0` |
| hm_model/als.py | `bf84f965fdfd88a7fff2e66b82e63a5d35dbcef8490e8e3607a66eb922d61ce8` |
| hm_model/lightfm.py | `50e6109f5e369503621f9c1b7b63f25d5847305553ce60e9ac4f41c4fc9f197c` |
| hm_model/mlp.py | `e02572395e14de86d307ccce4c15f36edd95d92be6cdb0a9a4c5dc256bdf37db` |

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
   seed'le; varyant ancak `ort3(varyant) − ort3(baz) > eşik` (K32 eşiği) ise doğrulanır (`hm_model/ayar_tablosu.py`).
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
   | MLP | 20 | [6,12,12,17,20,21,24,25,33] | test öncesi commit `4b4891b` (push 28.11.2026 09:18), `kosular/HM_MLP_kosulari.py`; test seed 42 hemen ardından başladı, 09:27'de bitti (8,8 dk; koşuyu yapanın beyanı, push saati GitHub'dan ayrıca doğrulanmadı) |
   | ALS | - | epoch'suz (K21) | gerekmez |
9. **MLP (ek model, danışman isteği):** Bölüm 3'teki 8 modelin dışında, ayrı satırda "ek model" olarak raporlanır;
   kurallar (K20-K36) aynen uygulanır. LightFM hibritle aynı girdi ve eğitim, skor `MLP([müşteri ; ürün])` + ürün
   sapması; cold desteği S1. Baz: d64, katmanlar [128, 64], dropout 0,2, lr 2e-3, L2 1e-4, id_drop 0,2, batch 8192,
   Adam. Varyantlar (K31): d128; lr 5e-3; 3 katman [256, 128, 64]; dropout 0,5 (+ baz_tekrar).

ALS ve LightFM Kişi 4'ün modelleridir: buradaki kod ortak başlangıçtır, Kişi 4'e haber verilir.

**Yerel koşucu:** `python -m hm_model.calistir --model <als|lightgcn|lightfm|mlp> [--kip hibrit|id] --paket <paket>
--sonuclar <klasör> [--varyant ...] [--seed ...]` (not defteriyle aynı kod yolu; test penceresi yok). MLP'nin üç oturumu
(test dahil, `--test-onay --sabit-epoch N` ile) `python kaggle_pasteable/kosular/HM_MLP_kosulari.py --oturum 1|2|3`.
**Ön işleme raporu:** `python -m hm_pipeline.onisleme_raporu ... --tier v1 --out ONISLEME_RAPORU.md`.
