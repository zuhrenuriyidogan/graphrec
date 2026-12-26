# Özet -- Son kararlar ve mevcut durum

Bu dosya her anlamlı adımdan sonra güncellenir. Amaç: bir sonraki konuşmanın (insan ya da
AI) "ne yapıldı, neden böyle" sorusunu buradan cevaplayabilmesi. Bağlayıcı kurallar
`HM_Donmus_Kurallar_ve_Is_Plani (1).md`'de, kod/çalışma kuralları `AGENTS.md`'de.

## 1. Durum

**26 Aralık:** testler, karışım testleri ve tablolar tamam (dosyanın sonundaki 26 Aralık kaydı ve `sonuclar/README.md`). Kalan: sunum (28 Aralık) ve son yükleme (29 Aralık). Aşağıdaki eski tarihli paragraflar kayıt olarak durur.

**23 Aralık:** sıra `ana` → karışım (`HM_Karisim`, §21) → seçim dosyaları commit → testler (planlanan 26 Aralık; hazır olan model 24 Aralık'tan itibaren). Kimin ne yapacağı ve adım adım anlatım: `kaggle_notebooklari/KILAVUZ.md`, "Şimdi ne yapılacak". MLP-dikkat `ana` bitti (`sabit_epoch = 2`); SR-GNN `ayar` bitti. `HM_Karisim` Kaggle'da henüz koşulmadı.

- **Aşama 1** (ham veri, örneklem, `item_index`, `item_static`, `cust_static`): tamam.
- **Aşama 2** (olay tablosu, `cv1/cv2/val/test` pencereleri, `blocks_train`, `item_dyn`,
  `targets`): tamam; smoke (%1), tune (%10) ve v1 (%20) için üretildi.
- Her iki aşama hem `hm_pipeline/` paketinde hem `kaggle_pasteable/` tek dosya
  kopyalarında var; ikisi aynı çıktıyı üretiyor (yerelde ve Kaggle'da çalıştırıldı).
- **Aşama 3** dosyaları repo kökünde: `rec_eval_hm.py`, `topk_helper_hm.py`, `score_predictions_hm.py`;
  Kaggle kopyası `kaggle_pasteable/HM_Asama3_kaggle.py` (dosyaları aynen yazıp import eder, çünkü
  puanlayıcı kendi sha256'sını dosyadan okur). scorer_sha256 = `09fc22f7dcd7…`.
- Kaggle çalıştırma sırası (aynı not defteri): Aşama 1 -> 2 -> 3 -> 4.
- **Aşama 4** (sızıntı denetimi, enjeksiyon testi, birim testleri): smoke ve v1'de **30/30 kontrol
  geçti** -> denetim sonucu "paket yayınlanabilir".
- **Aşama 3 madde 4-5** (R1-R4 referansları, yeni müşteri raporu): `hm_pipeline/refs.py` (Kaggle:
  `HM_Asama3_kaggle.py` Hücre 3-4); smoke, tune, v1 için `{tier}/refs/` üretildi.
- **Aşama 5** (paket hazırlığı): `hm_pipeline/package.py`; `~/hm_data/packages/` altında
  `hm-v1-smoke` (23 MB), `hm-v1-tune` (156 MB), `hm-v1` (303 MB). Üçü de denetimden 30/30 geçti,
  `SHA256SUMS` doğrulandı.
- **Yayın:** üç paket Kaggle'da Aşama 1 -> 5 zinciriyle üretilip Private Dataset olarak yayınlandı:
  `zhrenurydoan/hm-v1-smoke`, `zhrenurydoan/hm-v1-tune`, `zhrenurydoan/hm-v1-ana` (hm-v1; Kaggle URL'si
  en az 6 karakter istediği için `-ana`). Kaggle'da her biri `SHA256SUMS` ile doğrulandı (tamam).
  Not defterinde bağlama yolu: `/kaggle/input/datasets/zhrenurydoan/<url-adı>/`.
- Testler (Aşama 1-4): 46 (Aşama 1: 8, Aşama 2: 11, Aşama 3-4: 27), hepsi geçiyor; paket içinden de çalışıyor.
  Model tarafıyla birlikte toplam 71.
- **Aşama 6-9 ortak model şablonu:** `hm_model/sablon.py` (Kaggle: `HM_Model_Sablonu_kaggle.py`, iki hücre).
  Doğrulama: popülerlik modeli R1/R2'yi `refs_val.csv` ile farksız üretti (smoke ve v1); v1 tam pencere
  ≈ 1,6 GB / ≈ 3 dk; hatalı modeller durduruldu (K6, K25, K27, NaN/şekil); 55 test geçiyor.
  Kararlar: modele hedefler verilmez (`veri.wd = None`); K27 testi paketin kopyasında hedef haftasını bozarak
  yapılır (diskten okumayı da yakalar); kırılım ve popbias tanımları README §6'da (sonradan ekipçe onaylandı).
- Şablon düzeltmeleri: geçmiş uzunluğu = alışveriş günü sayısı; popülerlik kovaları eşit satış payı
  (birikimli %20/40/60/80); test kipi (`sabit_epoch` zorunlu, değerlendirme yok, son epoch); ağırlıklar
  `.pt`/`.pkl`; K27 sonraki pencerelerin klasörlerini siler ve tek iş parçacığında çalışır.
  R1/R2 smoke'ta cv1, cv2, val'de farksız. Kaggle'da beklenen: smoke/val/next_distinct/T1 NDCG@10 = 0,016275.
- **LightGCN** (`hm_model/lightgcn.py`, Kaggle: `HM_LightGCN_kaggle.py`): smoke'ta ilk BPR kaybı 0,6865
  (K25), K27 geçti. Bulunan hata: polars `unique()` sıra korumadığı için aynı seed farklı eğitim veriyordu;
  kenarlar sıralandı. 64 test geçiyor.
- **Kaggle duman testi (smoke, val):** şablon/popülerlik NDCG@10 = 0,01627 (= refs R2). LightGCN: ilk kayıp
  0,685 (K25), kayıp 0,685 -> 0,100, en iyi epoch 17, sabırla 27'de durdu, NDCG@10 = 0,00763 (K45: yorumlanmaz),
  puanlayıcıdan hatasız. Kalan: K27 testinin Kaggle'da bir kez çalıştırılması, cihaz/süre kaydı.
- **ALS** (`hm_model/als.py`, Kaggle: `HM_ALS_kaggle.py`): smoke/val NDCG@10 baz (τ 28) 0,01620, τ yok 0,00826
  (yakın dönem ağırlığı belirleyici; K45: yalnızca gözlem). K27 geçti. Şablon düzeltmesi: epoch 0 ölçümü yalnızca
  epoch'lu modellerde (ALS eğitimsiz puanlayamaz).
- **LightGCN:** cold ürünler −1e9 (K42; S2'ye kadar); batch 8192 (smoke/CPU 1 epoch: 2048 18 sn, 8192 4,7 sn,
  32768 1,4 sn); karar tune'da GPU'da. Dizi modelleri için ek nota gerek yok: 4096 negatif, popülerlik^0,75 ve
  logQ zaten K29'da.
- **Karar (veri boyutu):** danışman ana deney için tüm verinin %30–40'ı kadar bir alt küme önerdi; mevcut
  %20 paketi (`hm-v1`, 274.008 müşteri) yeterli kabul edildi, yeni kademe üretilmeyecek (K2 değişmez).
  Öncelik basit modeller (ALS, LightFM; istenirse MLP), sızıntı kanıtı ve ön işleme öncesi/sonrası sunumu.
- **LightFM** (`hm_model/lightfm.py`, Kaggle: `HM_LightFM_kaggle.py`): hibrit (kimlik + 5 özellik gömmesi,
  id_drop 0,2, cold = S1) ve id kipi (cold −1e9). Smoke/val NDCG@10 hibrit 0,00595 (en iyi epoch 8), id 0,00751
  (en iyi epoch 12) (K45: yorumlanmaz). İlk kayıp ≈ ln 2 (K25), K27 iki kipte geçti.
- **Şablon çıktı düzeni:** `results/{sample_id}/{model}/{pencere}/{varyant}/`; ayar koşuları, K33 doğrulaması
  ve asıl koşular üst üste yazılmaz. Her modelde `baz_tekrar` varyantı (K32).
- **Ayar tablosu** (eski `ayar_tablosu.py`, şimdi yalnızca git'te, commit `cbcf12c`): Bölüm 11 sütunları; 6 koşu ve K33
  doğrulaması tamamlanmadan seçim yapmaz. `hm-v1-tune` ALS denemesi: baz = baz_tekrar (CPU,
  deterministik), eşik 0,001 (resmî ALS sayıları aşağıda, K45). 70 test geçiyor.
- **Kod sürümü ve cihaz:** her koşu şablonun ve model dosyasının sha256'sını `params.code` ve run_manifest'e
  yazar (not defterleri şablonun gömülü kopyasını taşıdığı için eski kopyayla üretilen kırılım/popbias tabloları
  ayırt edilir). `params.device` modelin gerçek cihazından (K27 gibi CPU'ya zorlanan koşu "cuda" yazılmaz).
  Not defteri üretici repoda: `kaggle_pasteable/uret_model_defterleri.py`. 71 test geçiyor.
- **Referanslara göre (val, next_distinct T1 NDCG@10; K45: %1 ve %10 ana sonuç değildir):** smoke R2 0,01628,
  R4 0,02181; ALS 0,01620, LightGCN 0,00763, LightFM hibrit 0,00595 / id 0,00751. tune R2 0,01241, R3 0,01519,
  R4 0,01661; ALS baz 0,01626. Ana karşılaştırma `hm-v1` (%20) ve testte yapılır.
- **Ekip kararları kesinleşti** (AGENTS.md "Ekip kararları"): kova tanımları, ALS `yaş_gün`, LightGCN ve
  LightFM batch 8192 (+ Adam), LightFM tek ayar bütçesi, K33 doğrulama ölçütü (3 seed ortalaması farkı > eşik).
  Aşağıdaki ayar sonuçları bu tanımlarla üretildi; yeniden koşu gerekmez.
- **ALS tamamlandı (Aşama 7-9, Kaggle CPU):** ayar (`hm-v1-tune`, 6 koşu): baz = baz_tekrar (0,016261), eşik
  0,001; τ14 0,016149, τ yok 0,010794, f256 0,017371 (eşiği aştı), α40 0,015972. K33 (`hm-v1-ana` val, 3 seed):
  baz 0,01849 / 0,01821 / 0,01888 (ort. 0,01853), f256 0,01943 / 0,01916 / 0,01905 (ort. 0,01921); fark 0,00069 <
  0,001 -> **baz seçildi**. Baz, 3 seed ortalaması: cv1 0,01657, cv2 0,01753, val 0,01853, **test 0,01917**
  (0,01873 / 0,01990 / 0,01887). R1-R3'ü her pencerede açıkça geçiyor; R4'e göre val +0,0024, cv1 +0,0011, cv2 ve
  test +0,0002 (cv2'de üç seed de R4'ün az üstünde; testte R4 0,01901, seed'lerin ikisi altında, başa baş;
  bootstrap K37 ile bakılacak). τ kaldırılınca skor
  %34 düşüyor: zaman ağırlığı ALS'nin ana gücü. Test danışmanın isteğiyle 28 Kasım'da, dondurmadan önce koşuldu;
  seçim testten önce val'de yapılmıştı, ALS epoch'suz olduğundan sabit epoch gerekmez. Ayrıntı: `eski_dosyalar/sonuclar/ALS.md`;
  koşu hücreleri: `eski_dosyalar/kosular/HM_ALS_kosulari.py`.
- **LightFM hibrit tamamlandı (Aşama 7-9, Kaggle T4):** ayar (`hm-v1-tune`, 6 koşu): baz = baz_tekrar
  (0,00692), hiçbir varyant eşiği (0,001) aşmadı -> **baz** seçildi, K33 gerekmedi. `hm-v1-ana` val/cv1/cv2 ×
  seed 42/43/44: NDCG@10 val 0,00621 ± 0,0004, cv1 0,00669, cv2 0,00641. **Sabit epoch = 5** (9 en iyi epoch'un
  hepsi `e`'ye girdi: [1,2,2,4,5,6,7,9,12], alt medyan). **Test (3 seed, next_distinct T1): NDCG@10 0,00596 ±
  0,0002**, Recall@10 0,00947; R1 0,00528 < LightFM < R2 0,01488 < R3 0,01593 < R4 0,01901. Önerilerin %78'i en
  popüler kovadan; tekrar alımlarda NDCG 0,054, yeni ürünlerde 0,0045; 20+ alışveriş günü olan müşterilerde en
  düşük. Yorum: zaman sinyali olmadığı için model popülerliğe çöküyor, yakın dönem kurallarını geçemiyor.
  Ayrıntı ve yorum: `eski_dosyalar/sonuclar/LIGHTFM_HIBRIT.md`; koşu hücreleri: `eski_dosyalar/kosular/HM_LightFM_hibrit_kosulari.py`.
- **MLP (danışmanın istediği ek klasik model; Bölüm 3'teki 8 modelin dışında, ek model olarak raporlanır):**
  `hm_model/mlp.py`. LightFM hibritle aynı girdi ve eğitim düzeni (kimlik + 5 özellik gömmesi,
  id_drop 0,2, BPR, batch 8192, Adam, cold S1); tek fark skor = `MLP([müşteri ; ürün])` + ürün sapması, böylece
  "iç çarpım yerine MLP ne kazandırır?" doğrudan ölçülür. Baz d64, [128, 64], dropout 0,2, lr 2e-3, L2 1e-4;
  varyantlar d128, lr5e-3, katman3 [256, 128, 64], dropout0.5 (ekip kararı, AGENTS.md madde 9). Puanlama parça parça
  (512 müşteri × 92 bin ürün × gizli boyut belleğe sığmaz), dropout yalnızca eğitimde, GPU'da deterministik
  algoritmalar (gömme geri yayılımındaki atomik toplama ~1e-7 fark üretiyordu; şimdi aynı seed birebir aynı).
  Yerelde RTX 4060 ile koşulur (`eski_dosyalar/kosular/HM_MLP_kosulari.py`, test dahil üç oturum). Smoke (val,
  baz, seed 42): ilk kayıp 0,694, en iyi epoch 9 (sabırla 19'da durdu), puanlayıcı hatasız, K27 geçti; aynı
  seed iki GPU koşusunda birebir aynı (K45: sayılar yorumlanmaz). Tune'da epoch 12 sn + doğrulama 14 sn.
- **MLP Aşama 7-9 bitti (yerelde, RTX 4060, 18 koşu).** Ayar (`hm-v1-tune`, val, seed 42): baz = baz_tekrar
  0,00673 (eşik 0,001); d128 ve lr5e-3 +0,0005, katman3 ve dropout0.5 +0,0002; hiçbiri eşiği aşmadı, **baz
  seçildi**. `hm-v1`, 3 seed: NDCG@10 val 0,00674 ± 0,0005, cv1 0,00781 ± 0,0002, cv2 0,00741 ± 0,0003 (üçünde
  de LightFM hibritin +0,0005–0,0011 üstünde). **Sabit epoch = 20** (e = [6,12,12,17,20,21,24,25,33], alt
  medyan; testten önce koşu betiğine yazılıp commit edildi, `4b4891b`; ekip kararı madde 8 bunu geçerli kayıt sayar). **Test (3 seed,
  next_distinct T1): NDCG@10 0,00559 ± 0,0002**, Recall@10 0,00867; R1 0,00528 < MLP < LightFM 0,00596 < R2
  0,01488. Önerilerin %82'si en popüler kovadan (LightFM %78), kapsama %5,4; tekrar alımlarda NDCG 0,049.
  Yorum: iç çarpım yerine MLP koymak sonucu değiştirmiyor, darboğaz girdide (zaman sinyali yok); val/CV'deki
  küçük üstünlüğün testte kaybolması erken durdurmadaki seçim etkisi ya da test haftasının farkı olabilir
  (ölçülmedi). Ayrıntı: `eski_dosyalar/sonuclar/MLP.md`.
- **Windows'ta satır sonu:** Git for Windows `core.autocrlf=true` ile dosyaları CRLF açıyor; şablonun sha256'sı
  `3f63a9e3…` yerine farklı çıkıyor, koşular "başka kod sürümü" sayılacaktı. Çözüm: `core.autocrlf false`, dosyalar
  LF; not defteri üretici UTF-8 ve LF yazar (Linux/Mac çıktısı değişmez). AGENTS.md çalışma kuralı 8.
- **Üç klasik modelin karşılaştırması** (`eski_dosyalar/sonuclar/KARSILASTIRMA.md`): test NDCG@10 ALS 0,01917 ≈ R4 0,01901 >
  LightFM hibrit 0,00596 > MLP 0,00559 > R1 0,00528. Fark zaman bilgisinden: yalnızca ALS yakın alışverişlere
  ağırlık veriyor; LightFM ve MLP popülerliğe çöküyor (önerilerin %78-82'si en popüler kovadan, ALS'de %42).
- **Optuna ile baştan (danışmanın isteği; AGENTS.md madde 10).** ALS, LightFM hibrit (+ id) ve MLP
  Aşama 7'den itibaren yeniden koşulur, sonraki modeller doğrudan bu protokolle. Her modele 20 deneme
  (`hm-v1-tune`, val, seed 42): deneme 0-1 baz (eşik K32), 18 deneme TPE ile modelin `ARAMA_ALANI`'ndan
  (Bölüm 3'teki baz ve 4 varyantı içerir); örnekleyici `TPESampler(seed=42 + tamamlanan deneme)`, yarıda kalan
  çalışma kaldığı yerden aynı denemelerle sürer (smoke'ta doğrulandı: kesintisiz ile 2+1 devam birebir aynı).
  K33 aynen (en iyi deneme 3 seed'de ort3 farkı > eşik ise seçilir). Kod `hm_model/optuna_ayar.py`
  (`ayar|dogrula|ana|test`), Kaggle'da Hücre 3. Veri, paketler, puanlayıcı ve şablon değişmez; model dosyalarına
  yalnızca `ARAMA_ALANI` eklendi (sha256 değişti). Optuna koşuları bu üç modelin testi görüldükten sonra
  başladı.
- **Eski dosyalar arşive taşındı (`eski_dosyalar/`, 1. bulgu):** eski sabit taramanın sonuç belgeleri (ALS,
  LightFM hibrit, MLP, karşılaştırma), koşu hücreleri (`kosular/`), `ayar_tablosu.py` ve `calistir.py`, o zamanki
  not defterleri (commit `cbcf12c`). Kullanılmazlar; yeni sonuçlarla aynı tabloya konmazlar. Not defterleri yeniden
  üretildi: Hücre 1 kurulum, Hücre 2 duman testi, Hücre 3 Optuna; ekip Kaggle'da main'den baştan yapıştırır. Yeni
  sonuç belgeleri `sonuclar/` altına yazılır.
- Kalan aşamaların ayrıntılı planı: `YOL_HARITASI.md`.
- **ALS ve MLP Optuna ile bitti (yerelde; belgeler şimdi `eski_dosyalar/sonuclar/optuna_v1.7/`; v1.8'de geçersiz).**
  - **ALS:** Optuna bazdan belirgin şekilde iyi bir ayar buldu: deneme 10 (factors 256, reg 0,87, α 12,5,
    5 iterasyon, τ 14). Seçim K33'te doğrulandı: 3 seed'de +0,002, eşik 0,001. Test NDCG@10 0,02129; R4 0,01901'i
    geçiyor. Eski taramada R4 ile başa baştı. Zaman ağırlığı τ en belirleyici ayar.
  - **MLP:** 20 denemenin hiçbiri bazı eşikten fazla geçmedi, baz seçildi (sabit epoch 20). Test 0,00559, eski
    taramayla bayt bayt aynı. Ayar MLP'yi sınırlamıyor; darboğaz girdide, yani zaman bilgisinin olmaması.
- **Zaman ağırlıklı sürümler eklendi (madde 11; danışmanın "zaman noktalarını kullanın" isteği).**
  - **Neden:** zamanı kullanmayan LightFM ve MLP son 14 günün popülerliğini (R2) bile geçemiyor; zaman ağırlıklı ALS
    ise R4'ü geçiyor.
  - **Ne:** `lightfm_zaman.py`, `mlp_zaman.py`, `lightgcn_zaman.py` ana modeli aynen kullanır. Her epoch'ta çiftler
    `exp(−yaş_gün/τ)` ile orantılı çekilir (ALS'deki yaş tanımı); τ ∈ {7, 14, 28, 56, yok} Optuna'da aranır, baz
    τ = yok.
  - **Doğrulama:** τ = yok iken üç sürüm de ana modelle birebir aynı: K25 kaybı, epoch kayıpları ve skorlar (testli).
    τ = 14 ile eğitimde son 14 günün payı %1,8'den %62'ye çıkıyor. Üç not defteri smoke'ta baştan sona koştu, K26
    ve K27 geçti.
  - **Raporlama:** ALS ve MLP'nin Optuna testleri görüldükten sonra eklendi; ayrı satırda raporlanır.
- **Mevsim terimi ve kural belgesi v1.4 (K55-K56).**
  - **Neden:** yakın dönem ağırlığı "şu sıralar ne satılıyor"u öğretir, geçen yılın aynı mevsimini öğretmez
    (danışmanın örneği: kışın kazak). Zaman bilgisi en kolay sızıntı yolu olduğu için meşru zaman bilgisi de kurala
    bağlandı.
  - **Ne:** K55: model yalnızca `date < cut` geçmişini ve sorgu anının takvim tarihini kullanır. K56: zaman sürümleri
    = τ (hepsi) + mevsim (ürün özelliği olan LightFM hibrit ve MLP): skora `<A[ay], özellik toplamı> +
    Σ_k B_k[ay, özellik_k]`; eğitim birimi (müşteri, ürün, ay) üçlüsü, tahminde cut + 3 günün ayı; A ve B_k L2'de. Mevsim {yok, ay} Optuna
    alanında; baz zamansız. LightFM id mevsim'i yok sayar (özelliği yok). Veri, paketler, puanlayıcı ve
    `RULES_VERSION` 1.3 değişmez.
  - **Doğrulama:** `unit_tests/test_zaman_mevsim.py` (sentetik): zaman kapalıyken LightFM hibrit, LightFM id ve MLP
    ana modelle birebir aynı; mevsim açıkken K25 ≈ ln 2, aynı seed aynı sonuç, cold ürün kimliksiz (S1), hedef ayı
    yalnızca kesimden ve bütün müşterilere aynı ürün kayması. Gerçek pakette K25/K27: `test_model_sablonu.py`
    (smoke paketi gerekir) ve not defterlerinin Hücre 2'si.
  - Bu kuraldan önce LightFM için başlatılan bir zaman denemesi (baz τ 28 + mevsim, yalnızca hibrit, yalnızca val)
    durduruldu; sonuçları kullanılmaz.
- **Karar: bundan sonraki her eğitim zamanlı.** LightFM, MLP ve LightGCN yalnızca zaman sürümüyle koşulur; zamansız
  model her çalışmanın deneme 0-1'i olarak zaten ölçülür. Yeni modeller de zaman bilgisini kullanır. Test kipi de
  smoke'ta denendi: yaşlar test kesimine göre hesaplanıyor (val haftası testte 1-8 gün yaşında).
- **Mevsim teriminde iki iyileştirme (K56 metni de güncellendi):**
  - **Eğitim birimi:** mevsim açıkken eğitim birimi (müşteri, ürün, ay) üçlüsü. Aynı ürün farklı aylarda alındıysa
    her ay ayrı birim; τ ağırlığı o aydaki son alışverişe göre. Önceki tanımda yalnızca son alışverişin ayı sayılıyor,
    örneğin Aralık bilgisi kayboluyordu.
  - **Düzenlileştirme:** ay × özellik sapmaları (B_k) da L2'ye giriyor (12 kat parametre, seyrek).
  - **Değişmeyen:** mevsim kapalıyken hiçbir şey değişmez; baz eski modelle birebir aynı.
  - **Doğrulama:** 101 test geçti. Üç zaman not defteri smoke'ta τ 14 ve mevsim açıkken koştu, K26 ve K27 geçti; test
    kipi de denendi.
- **Pooled readout eklendi (danışmanın isteği: "son satın alımları ağırlıklandırma"; K56 c).**
  - **Ne:** LightFM ve MLP'de müşteri vektörü = kimlik + son 50 tekil ürününün `exp(−yaş/τ)` ağırlıklı ortalaması.
    Kimlik terimi korunur (SVD++ biçimi), yeni parametre yok, aynı τ. LightGCN'de komşuluk kenarları aynı ağırlıkla
    normalize edilir.
  - **Ezber önlemi:** eğitimde pozitif ürün havuzdan çıkarılıyor; çıkarılmasa model "havuzumdaki ürün" ezberlerdi
    (test hedeflerinin ~%95'i yeni ürün).
  - **Neden:** zamansız kimlik vektörü uzun geçmişi ortalıyordu; 20+ alışveriş günü olan müşteriler en kötü
    sonucu alıyordu.
  - **Doğrulama:** readout kapalıyken baz birebir aynı. Readout açıkken K25 ≈ ln 2, aynı seed aynı sonuç, K27 geçti
    ve havuzun pozitif ürüne bağlı olmadığı test edildi.
- **Pooled readout'ta iki düzeltme (ilk denemeden önce, açık arama sonrası).**
  - **Tahminde de aday havuzdan çıkarılıyor:** `next_distinct` yalnızca son sepeti maskelediği için eski alınan
    ürünler aday kalıyordu; tam geçmişle puanlanınca kendi vektörlerinden eğitimde görülmemiş bir bonus alıyorlardı
    (sentetik testte geçmişteki adayın skoru 0,2523 yerine 0,2615). Artık (müşteri, ürün) skorunda o ürün
    havuzda yok, eğitimle aynı tanım. Test: score_batch her çift için ayrı hesaplanan skora eşit; düzeltme
    kapatılınca test düşüyor.
  - **Log-ağırlık:** `exp(−yaş/τ)` float32'de τ = 7 ve yaş > ~600 günde sıfıra iniyordu (eski müşterinin havuzu
    boşalıyordu). Ağırlık log ölçeğinde, normalize ederken satır maksimumu çıkarılıyor.
  - **Kontrol edilip sorun bulunmayanlar:** eğitimde 12 ayın hepsi var (2018-09-20 → kesim), tahmin ayı Eylül iki
    yılda da eğitimde; LightGCN'de readout eğitimde ve tahminde aynı komşulukla (uyumsuzluk yok).
- **Belgeler son hâle getirildi:** README, AGENTS, YOL_HARITASI ve kural belgesinde zaman sürümleri üç
  bileşenle (τ, mevsim, pooled readout) tutarlı yazıldı; zamansız LightFM/LightGCN/MLP bölümleri "kayıt" olarak
  işaretlendi; YOL_HARITASI'ndaki danışman tablosu güncel durumla yenilendi (veri artırma ertelendi). 119 test geçti.
- **Zaman kodu tek yerde: `hm_model/zaman.py`.** LightFM-zaman ve MLP-zaman'daki ~%90 aynı kod (yaş, τ ağırlığı,
  mevsim, readout havuzu, tahminde havuzdan çıkarma, BPR döngüsü) ortak modüle taşındı; modele özgü kısım yalnızca çift
  skoru ve tahmin. LightGCN-zaman da yaş, ağırlık ve ağırlıklı sırayı buradan alıyor. Zaman dosyaları `zaman.py`'nin
  sha256'sını da kontrol ediyor (değişirse koşu kaydındaki model sha256'sı değişir). Not defterleri `zaman.py`'yi de
  gömüyor. **Doğrulama:** taşımadan önce ve sonra 66 çıktı (4 model × 6 zaman ayarı; ilk kayıp, epoch kayıpları,
  skor matrisi) bit bit aynı. Yeni modeller zamanı doğrudan `zaman.py` ile kullanır.
- **K56'ya (f) ve (g) eklendi.** (f) kalan modeller (SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower) zamanı baştan
  kullanır: dizi modelleri alışveriş sırasıyla, GraphSAGE ve Two-Tower en az τ ile (mevsim ve readout eklenebilir);
  baz zamansız, katkıyı K32/K33 ölçer. (g) zaman bileşenleri bütün modellerde aynı tanımla (aynı yaş, τ kümesi, tahmin
  ayı, havuz boyu, havuzdan çıkarma). (d)'ye LightGCN'de τ = yok iken readout'un etkisiz olduğu eklendi. AGENTS
  madde 11'deki karar artık kural belgesinde.
- **Zaman not defterlerine Hücre 2b (GPU aynı seed kontrolü).** `GPU_AYNI_SEED_KONTROLU = True` iken aynı seed ve
  ayarla (τ 14, readout havuz, varsa mevsim ay) iki kısa koşu (2 epoch) yapılır; MLP-zaman'da kayıp ve skorlar birebir
  aynı değilse DUR verir. LightFM ve LightGCN tabanında deterministik algoritmalar açık değil, farkı yalnızca raporlar
  (bu gürültüyü K32 eşiği ölçer). Yerelde CPU'da üç not defterinde denendi.
- **Beş yeni model yazıldı (AGENTS madde 12; K56 f-g):** SASRec, BERT4Rec, SR-GNN (ortak dizi kodu
  `hm_model/dizi.py`), GraphSAGE ve Two-Tower (`zaman.py`'yi kullanır). Dizi modelleri zamanı alışveriş sırasıyla
  kullanır (gün sepetleri, sepet içinde `ord_key`); gün sonu pozisyonunda hedef = sonraki alışveriş gününün sepetinden
  rastgele ürün, sampled softmax + logQ (4096 negatif, n_train^0,75), hedef sepetinin öbür ürünleri maskeli (K29, K30).
  BERT4Rec'te maskeleme sepet düzeyinde: maskelenen sepet tek MASK jetonu, tahminde dizinin sonuna MASK eklenir
  (ürün düzeyinde maske çift yönlü dikkatte K30'u bozardı). GraphSAGE: müşteri-ürün-özellik grafı, tür başına ortalama
  toplayıcı, BPR, cold ürün özellik kenarlarıyla (S1); `torch_geometric` gerekmez. Two-Tower: özellik + fiyat bandı
  (item_dyn price_mean'in 10 eşit dilimi) + log göreli fiyat + kimlik ürün kulesi, son 20 olay γ ağırlıklı kullanıcı
  kulesi; puanlanan ürün kullanıcı geçmişinden çıkarılır; Bölüm 3'ün "τ 0,1"i sıcaklıktır (`sicaklik`). GraphSAGE ve
  Two-Tower'da τ, mevsim, readout aranır, baz zamansız.
  K25 softmax modellerinde: sampled softmax + logQ'nun sıfır skordaki değeri ölçüldü (smoke ≈ 9,0, hm-v1 ≈ 9,4; ne
  ln(4096 + B) ne ln(havuz) ±%10 içinde); bu yüzden `initial_loss` sıcak havuzun tamamındaki softmax'tır, beklenen
  ln(sıcak) (K25 metni). Two-Tower'da kulelerin son katmanı küçük başlatıldı (sıcaklık 0,03'te de ilk kayıp ln(sıcak)).
  Smoke'ta (yalnızca duman testi, K45): K25 her modelde ±%2 içinde, K27 hepsinde geçti, şablonla uçtan uca koşu
  dosyaları yazdı; dizi modelleri ve Two-Tower'da aynı seed CPU'da birebir aynı. Testler
  `unit_tests/test_yeni_modeller.py`. `optuna_ayar.py`'de kipli model listesi genelleşti (Two-Tower: ayar `featid`,
  `feat` onun seçimini kullanır).
- **Kural belgesi v1.5: baz zamanlı, sonuç her zaman zamanlı (K56 d-f; `DEGISIKLIKLER_v1.5.md`).** Bütün zamanlı
  modellerde (LightFM-zaman hibrit + id, MLP-zaman, LightGCN-zaman, GraphSAGE, Two-Tower) baz = ana modelin bazı +
  τ 14 + mevsim ay (özellikli modellerde) + readout havuz (`zaman.BAZ_ZAMAN`); ayarda yalnızca τ {7, 14, 28, 56}
  aranır, mevsim ve readout hep açık. τ 14'ün kaynağı ALS'nin val ayarı (eşiği aşan denemelerin hepsi τ 14). Ayrı
  zamansız koşu yok; zamansız ana modellerin mevcut sonuçları karşılaştırma tabanı, GraphSAGE ve Two-Tower'da zamanın
  katkısı raporlanmaz. Two-Tower'da readout hep açık olduğu için γ kullanılmıyor: γ ve iki γ varyantı alandan çıktı.
  Kapalı seçenekler yalnızca birim testinde (kapalıyken ana modelle birebir aynılık). Dizi modelleri ve ALS değişmedi.
  Hiçbir zaman sürümü ya da yeni model daha önce ayar koşmadığı için madde 10 açısından sorun yok.
- **Madde 12 onaylandı:** yeni modellerin K25 softmax referansı, belgede olmayan lr/batch/L2/wd ve arama aralıkları
  kesin; alan ilk denemeden sonra değişmez.
- **Kural belgesi v1.6: dizi modellerine pooled readout (K56 f-g; `DEGISIKLIKLER_v1.6.md`).** SASRec, BERT4Rec ve
  SR-GNN'de temsil = kodlayıcı çıktısı + son 50 tekil ürünün exp(−yaş/τ) ağırlıklı gömme ortalaması; baz τ 14,
  ayarda yalnızca τ, mevsim yok. Eğitimde havuz tahmin edilen sepetten önceki olaylardan (sorgu anı o sepetin günü;
  kesime göre kurulsaydı hedef sepet havuza sızardı), tahminde kesim (`zaman.gecmis_havuzu` ile bütün smoke
  müşterilerinde birebir aynı). Puanlanan her aday sütunu kendisi çıkarılmış havuzla puanlanır (log ölçeğinde
  yeniden normalize; çıkarıp bölme float32'de taşar). Readout kapalıyken üç model önceki kodla bit bit aynı.
  ALS'ye eklenmedi (kapalı formül havuzu öğrenemez; yakın alımlar zaten güvende ağırlıklı; testi görüldü).
- **Pooled readout ağırlıkları artık öğreniliyor, bütün modellerde (madde 14; `DEGISIKLIKLER_v1.7.md`, onaylandı).**
  - **Neden:** danışmanın geri bildirimi: ağırlıklar `exp(−yaş/τ)` formülünden geliyordu, öğrenilen parametre sayısı 0'dı.
  - **Ne:** `readout.py`: softmax(qᵀ tanh(W v) + b[yaş kovası]); d 64'te 4168, d 128'de 16520 ağırlık. ALS dışındaki sekiz
    model aynı kodu kullanır. LightGCN'de katman ağırlıkları da öğrenilir.
  - **Sızıntı önlemi:** eğitim havuzu yalnızca tahmin edilen alışverişten önceki günlerden. Eski tanımda havuza aynı sepet ve
    sonraki alımlar giriyordu; öğrenilen ağırlık bunu ezberlerdi. Two-Tower'ın geçmiş uzunluğu da aynı nedenle düzeltildi.
  - **Yapı:** readout -> dizi -> zaman -> model. τ yalnızca çift örneklemesinde; dizi modellerinde τ yok.
- **Dosya temizliği.** `lightfm_zaman.py`, `mlp_zaman.py`, `lightgcn_zaman.py`, `graphsage.py` ve formüllü not defterleri silindi
  (git: `c182a75`); eski tarama not defterleri, `ayar_tablosu.py`, `calistir.py` de (git: `cbcf12c`). Yukarıdaki maddelerde
  adları geçen bu dosyalar artık yalnızca git'tedir. Ana modeller (`lightfm.py`, `mlp.py`, `lightgcn.py`) kaldı: biten
  sonuçlar onlara ait ve `*_dikkat.py` onların üstüne kurulu.
- **v1.7 onaylandı (17 Aralık 2026):** kural belgesine işlendi (K56 c, d, f, g).
- Sırada: her model için `ayar` -> `dogrula` -> `ana` -> sabit epoch commit -> `test` (önce GPU'da
  Hücre 2b); sonra bootstrap (K37).

- **v1.8 (17 Aralık 2026; `DEGISIKLIKLER_v1.8.md`, danışmana tarihli ön kayıt).** Kod taraması üç sorun buldu.
  - (1) BPR negatifi (Two-Tower'da softmax adayı) müşterinin havuzundaysa havuzdan çıkarılmadan puanlanıyordu (4 yer).
  - (2) LightGCN ve GraphSAGE eğitimde tahmin edilen alışverişten sonraki kenarları da içeren grafla yayılıyordu.
  - (3) Optuna'da hata veren deneme tekrarlanıyordu, oturum sınırı yarım deneme bırakabiliyordu, test koruması devam
    eden testi engelliyordu.

  Düzeltmeler:
  - Negatif LOO (`zaman.satir_adaylari`, `ortak_adaylar`).
  - Zamansal graf (`zaman.HaftalikGraf`): birim (müşteri, ürün, hafta); kenar tarihi = çiftin ilk alımı; haftanın
    grafı, havuzu ve negatifleri H_k'den önce; k = 0 grafı = tahmin grafı.
  - Optuna:
    - `TPESampler(seed = 42 + deneme)`;
    - FAIL kaydı, 3 ardışık hatada DUR;
    - oturum süresi her koşudan önce denetlenir;
    - atlanan koşunun config/şablon/model sha256'sı denetlenir;
    - girdiler çelişki denetimiyle birleştirilir;
    - test öncesi `ana` tamamlığı, sabit epoch eşitliği ve "başka ayarın testi" denetimi;
    - `params`'a GPU adı ve epoch süresi.

  **Bütün eski koşular geçersiz;** ALS dahil hepsi baştan. v1.7 Optuna belgeleri `eski_dosyalar/sonuclar/optuna_v1.7/`.
- **2019 birincil test paketi.**
  - Pencereler 364 gün geri (`config.WINDOWS_2019`); denetim bağımsız tarihlerle (`sizinti_denetimi --donem 2019`).
  - Paketin puanlayıcısı kendi kopyası (AST ile yalnızca `WINDOWS` farklı); R1-R4 üretimde yok, W = 14.
  - `hm-v1-smoke-2019` ve `hm-v1-2019` üretildi, ikisi de denetim 30/30.
  - hm-v1-2019: test haftasında 11.698 hedefli müşteri, sıcak havuz 61.866 (2020: 12.575 ve 92.769; 2019'un eğitim
    geçmişi bir yıl kısa).
  - Örneklem hash tabanlı olduğu için 2019'da hayatta kalma yanlılığı yok.
  - Kaggle kopyaları (Aşama 2/4/5) güncellendi; Aşama 5'in gömülü kaynakları test ediliyor.
  - Paket üretiminde bir hata yakalandı: `customer_index.parquet` yalnızca refs adımında yazılıyordu; 2019'da paket
    üretimi yazıyor.
- **Yeni modeller FunkSVD ve ItemKNN** (proposal'ın klasik bazları; CPU).
  - FunkSVD: sapmalı MF, karesel hata, negatif etiket 0, τ örneklemesi.
  - ItemKNN: büzmeli kosinüs, en yakın k, öz-benzerlik atılır.
  - hm-v1-tune val, seed 42, baz: ItemKNN NDCG@10 0,0111 (koşu 40 sn); FunkSVD 39. epoch'ta 0,0109 (CPU'da epoch
    başına ≈ 1,8 dk, ölçüm başka işlerle paylaşılan CPU'da).
- **Açıklama modülü** (`hm_model/aciklama.py`):
  - c_j = a_j·⟨v_j, v_i⟩ (toplamı readout katkısı, test edildi); MLP'de gradyan × girdi (sonlu farkla test edildi);
  - graf silmesi kaba kuvvetle doğrulandı: olaylar eğitimden çıkarılıp model aynı ağırlıklarla kuruldu, fark 1e-4
    içinde;
  - havuz silmesinin cebirsel özdeşliği (LightFM) doğrulandı;
  - sıra, sadakat tablosu ve Wilcoxon, metin kartları, yol cümlesi, anket malzemesi (Latin kare, seed'li seçim),
    demo verisi.
- **Diğer eklemeler:**
  - not defterleri `HM_Aciklama` ve `HM_Tablolar`;
  - `hm_model/tablolar.py` (seed ortalaması, K37 eşlenik bootstrap, Holm). Referansların kullanıcı başı ortalaması
    paketteki `refs_val.csv` ile birebir aynı.
  - `kullanici_calismasi/` (protokol, onam, analiz), `demo/index.html`, `kaggle_notebooklari/KILAVUZ.md`;
  - optuna `graf` adımı.
- **Faz 1 son düzeltmeler ve smoke doğrulama turu (17 Aralık).**
  - Smoke turu repoda: `araclar/dogrula_tur.py` (her adım ayrı "oturum", önceki çıktı Input; oturum sınırı, K33 dalı,
    graf, 2019 ve 2020 testi, ikinci kip, disk koruması).
  - Turda bulunan gerçek hatalar:
    - LightGCN-dikkat ve LightFM-dikkat aynı seed'de birebir aynı değildi (4,5e-8 ve 3,6e-7): simetrik komşuluk
      için özel geri yayılım ve deterministik algoritmalarla düzeldi; CPU'da bütün modellerde iki koşu birebir aynı.
    - `dizi._havuz_pencere`, batch'teki bütün sorguların öneki boşken çöküyordu (BERT4Rec test adımında görüldü):
      düzeldi, test eklendi. Bütün modeller `dizi.py`'ye bağlı olduğu için hepsinin sha256'sı değişti.
    - 2019 paketinin `SHA256SUMS`'u puanlayıcı içe aktarılırken oluşan `__pycache__` dosyasını listeliyordu:
      `package.py` bayt kodunu siler, her paketin `SHA256SUMS`'unu doğrulayan test eklendi; iki 2019 paketi
      yeniden üretildi (veri dosyaları aynı).
  - Faz 2 için `OPTUNA_ADIM = "olcum"` (baz ×2 ve bütçe raporu `tuning/olcum_{model}.json`) ve `BUTCE_KARARI`
    koruması (karar commit edilmeden `ayar` tune'da DUR).
  - Kaggle paketleri (Public): `zhrenurydoan/hm-v1-smoke`, `hm-v1-tune`, `hm-v1-ana`, `hm-v1-2019-paket` (içindeki
    klasör ve sample_id `hm-v1-2019`). Dördünün bütün dosyaları Kaggle'dan indirilip `SHA256SUMS` ile doğrulandı;
    parquet içerikleri yereldeki paketlerle aynı; şablon dördünü de Kaggle düzeninde açtı (K18, K26).
  - Kullanılmayan Kaggle kopyaları kaldırıldı (`HM_Model_Sablonu_kaggle.py`, `HM_ALS_kaggle.py`,
    `HM_MLP_kaggle.py`); `kaggle_pasteable/`'daki dosya kümesi test ediliyor. `KILAVUZ.md` hesap, paket, adım ve CPU
    komutlarıyla yeniden yazıldı; `YOL_HARITASI.md` model tablosuna koşan hesap eklendi.

- **Ölçüm ve GPU düzeltmeleri (18 Aralık; ayar ve test sonucu görülmeden).** Ayrıntı `DEGISIKLIKLER_v1.8.md` madde 12–13.
  - Şablon `fit_seconds`'ı (yalnızca `fit_epoch`, GPU senkronlu) ve `fit_epoch_seconds`'ı `params`'a yazar; K33 "en
    ucuz" bununla seçer, `fit_seconds` yoksa DUR. `train_seconds` (duvar saati) oturum bütçesi için kalır.
  - Yedi model deterministik algoritmaları `warn_only=True` ile açar; şablon cuBLAS ayarını CUDA başlamadan yapar.
    Hücre 2b'nin şart koşan eşitlik kontrolleri aynı kaldı.
  - Sadakat çıktısına betimsel `skor`, `taban`, `atif_toplam`, `atif_payi` sütunları; `HM_Aciklama` medyan payı basar.
  - `tablolar.kod_tutarliligi`: HM_Tablolar bütün koşuların şablon ve model sha256'sının tek olduğunu denetler (eski
    sürümle sıfırdan başlayan hesap devam korumasında yakalanmıyordu); kılavuz notebook'ların aynı commit'ten
    alınmasını ve `GPU_AYNI_SEED_KONTROLU`'nun ilk oturumda açılmasını yazar.
  - Sınırlamalar ve Faz 5 tanıları sonuç görülmeden yazıldı; graf ile LightFM'nin kontrollü karşılaştırmaları keşif
    olarak verilir, onaylayıcı aile değişmedi.
- **Duman turu (18 Aralık).** Ayrıntı `sonuclar/DUMAN_TURU_v1.8.md`.
  - Bütün adımlarıyla geçenler: LightGCN-dikkat (graf ve K33 dalı dahil), GraphSAGE-dikkat, MLP-dikkat, LightFM-dikkat
    (iki kip), SASRec, BERT4Rec, ALS. Hepsinde K27 geçti; CPU'da aynı seed kayıp ve skorları birebir aynı.
  - `fit_seconds` 287 koşunun hepsinde yazıldı; testte duvar saatinden en fazla 0,05 sn büyük (yuvarlama).
  - Disk doldu ve iCloud masaüstündeki repo dosyalarını boşalttı: SR-GNN (`dogrula`'ya kadar geçti), Two-Tower (ayar
    devamına kadar geçti), FunkSVD, ItemKNN, olcum, açıklama (anket geçti) ve tablolar başka bilgisayarda sürdürülür.
  - Hücre 2b'ye `AYNI_SEED_SARTI` bayrağı: GPU'da fark çıkarsa v1.8 madde 12'nin devam kuralı not defteri yeniden
    üretilmeden uygulanır.
  - 2019 test haftasının görülmemesi: smoke müşterileri hm-v1'in alt kümesi, smoke-2019 da gerçek 2019 test haftası.
    Smoke turu kod doğrulaması için smoke-2019 test penceresinde 2 epoch'luk koşular yaptı; sayılar okunmadı ve silindi. Tur betiği artık 2019 test
    oturumlarının (CPU dahil) ve `tablolar_2019`'un stdout'unu ne loga ne ekrana yazar; `tablolar_2019`'da yalnızca
    hatasız koştuğu ve üç çıktı dosyasını yazdığı denetlenir, dosyalar açılmadan silinir.
- **Duman turu, Windows (18 Aralık): bütün gruplar geçti.** Ayrıntı ve süreler `sonuclar/DUMAN_TURU_v1.8.md`.
  - Mac'te kalanlar dahil hepsi: SR-GNN, Two-Tower (featid + feat), FunkSVD, ItemKNN, olcum, HM_Aciklama, HM_Tablolar
    (2019 ve 2020). Hepsinde K27 geçti; CPU'da aynı seed kayıp ve skorları birebir aynı. İlk test turunda 259 birim
    testi geçti (son test sayısı aşağıda).
  - Two-Tower CPU'da epoch başına ~646 sn (LightGCN ~24 sn); GPU bütçesini en çok o kullanır.
  - Bulunan hatalar (hiçbiri model kodunda değil; `hm_model` sha256'ları değişmedi):
    - HM_Tablolar: `kosular_*.csv` yazılırken liste sütunları (`seedler`, `epoch`, `gpu`) `pl.Utf8`'e çevrilemiyordu;
      Faz 5'te de çökerdi. Listeler `"42,43,44"` metnine çevrilir (`uret_model_defterleri.py`, defterler yeniden üretildi).
    - Tur betiği: Windows uyumu (düz eğik çizgili yol, junction, UTF-8, LF; sha256'lar Mac/Kaggle'dakiyle aynı); iki
      satırlık `MODELLER` listesi (artık defter koşmadan `ast.parse` ile ayrıştırılır, her ayar tam bir kez
      değişmeli); tablolar kod denetimi turda grup başına değişen şablon yüzünden DUR veriyordu (artık her koşu kendi
      grubunun izinli sha'sıyla eşleşmeli, yalnız turun çalışma kopyasında atlanır); ikinci kipin 2020 testi eksikti;
      gizli oturum hata verirse 2019 çıktısı diskte kalıyordu (artık açılmadan silinir, yarıda kalanlar tur başında
      temizlenir; gizli oturumun stderr'i ham yazılmaz, beyaz liste dışındaki her satır DUR). Önceki bir hatada kalan iki 2019 CSV'si açılmadan silindi.
  - Kaggle'da gizleme yoktur: GPU smoke'ta `test_2019` ve HM_Tablolar smoke-2019 paketinde koşturulmaz (KILAVUZ).
- **İnceleme düzeltmeleri ve son testler (18 Aralık).**
  - K54'ün kapsam dışı ekseni "maliyet" değil "cold-start" olarak düzeltildi (kural belgesinde K54: doğruluk,
    cold-start, açıklanabilirlik); duman turu belgesinde metrik sayımı 0 olanın yalnızca 2019 test logları olduğu
    düzeltildi.
  - `.gitattributes`: `*.py`, `*.ipynb`, `*.md`, `*.json` LF (Windows'ta CRLF yazılan 45 params JSON'u düzeldi).
  - `tablolar.kod_tutarliligi`: hiç koşu yoksa, koşusu olmayan model varsa ya da sha alanı eksikse DUR (testleri
    eklendi). HM_Tablolar turda yeniden koşuldu: 150 koşuda kod denetimi geçti; 2019 çıktısı açılmadan silindi.
  - Tam test turu `a7949d4` üzerinde: 265 testten 264'ü geçti. Kalan `test_itemknn_skor_gecmis_agirlikli_toplam`
    testin kendi hatasıydı (benzerlik matrisini bütünüyle yoğunlaştırıp 41,5 GiB istiyordu); yalnızca seçilen
    sütunlar yoğunlaştırılacak şekilde düzeltildi (`3e24c20`), dosyası 15/15 geçti. Model kodu değişmedi.
  - `faz2-baslangic` etiketi `3e24c20`'ye kondu ve dal GitHub'a gönderildi.
- **v1.8 onaylandı ve dal birleştirildi (19 Aralık).** Ön kayıt (`DEGISIKLIKLER_v1.8.md`) danışmana gönderildi ve
  onaylandı; hiçbir ayar ya da test sonucu görülmemişti. Kurallar dondu; bundan sonraki her değişiklik yeni sürümdür.
  `v1.8-oyku-gelistirme` `main`'e birleştirildi (PR #11). Sırada Faz 2 (Kaggle GPU duman testi, `olcum`, bütçe kararı).
- **Bağımsız kod denetimi (20 Aralık; hiçbir ayar ya da test sonucu görülmeden).** Kritik bulgu yok. Bulgular:
  - smoke-2019 koruması yalnızca belgedeydi: `optuna_ayar.smoke_2019_koruma` (test adımı) ve `tablolar`
    (`model_kullanici`, `referans_kullanici`) smoke-2019'un test penceresinde DUR verir; tur betiği gizli oturumlarda
    `HM_GIZLI_2019=1` koyar. Testleri eklendi. Model ve şablon dosyaları değişmedi (`faz2-baslangic` geçerli).
  - K27 graf modellerinde yalnızca zamansal kipte sınanıyordu; test standart kipi de kapsar. Smoke'ta iki model ×
    iki kip 4/4 geçti.
  - "Renormalizasyon/derece kayması logu" v1.8'de istenmiyor; kod değişmedi (istenirse Faz 5'te veriden betimsel).
  - Latin kare 13–14 maddede dengesiz olurdu, ama madde sayısı sabit 15 (5-5-5). Süre sınırı kesilmesi zaten
    `stopped_by="time_budget"` ile kayıtlı.
  - TPE seed'i: kod `42 + bütün denemeler (FAIL dahil)` kullanır (docstring'de yazılı); v1.8 §3 "tamamlanan deneme"
    der. Kod değişmedi; ifade farkı danışmana bildirilir.
  - Açık (danışmana): anket maddesinde önerilen ürün müşterinin gösterilen geçmişinde olabilir (`next_distinct`
    yalnızca son sepeti maskeler); "nesnel kavrama" sorusu modelin atfını anlamayı ölçer. Uygunluk ölçütüne
    "öneri geçmişte yok" eklemek ön kayıtlı ölçütü değiştirir: anket malzemesi üretilmeden (en geç 23 Aralık) tarihli
    ekle ve danışman onayıyla.
  - Açık (Faz 5): HM_Tablolar `graf_karsilastirmasi` bulunamazsa uyarıp `graf=None` ile sürer; onaylayıcı aile
    sessizce küçülmesin diye Faz 5'ten önce DUR'a çevrilecek.
- **Teslim tarihi (21 Aralık).** Sunum 28 Aralık 2026 (Pazartesi), en geç yükleme 29 Aralık 2026 (Salı); ekip içi
  hedef 27 Aralık. `YOL_HARITASI.md` takvimi buna göre sıkıştırıldı (`ayar` 22-24, `ana` 24-25, sabit epoch 25,
  2019 testi 26, tablolar ve rapor 27 Aralık). Kurallar değişmedi.
- **21 Aralık 2026, S2 cold desteği + T2 ek analizi (dal `cold-s2-t2`; `DEGISIKLIKLER_v1.8.md` madde 14, danışman
  onayı bekliyor; hiçbir ayar ya da test sonucu görülmeden):**
  - **Birleştirme (21 Aralık):** ekip kararıyla 21 Aralık'ta `main`'e birleştirildi, danışmana bildirildi. Windows'ta smoke paketiyle tam test takımı 292/292 geçti (1 sa 50 dk);
    smoke val'de ALS ve FunkSVD'nin T1 önerileri main ile birebir aynı. Not defterleri yeniden içe aktarılır, duman
    testi yeniden koşulur; `ayar` bu kodla başlar.
- **Bütçe kararı (22 Aralık 2026, v1.8 madde 6): N = 8**, `ana`'da cv1/cv2 yalnızca seed 42 (val 3 seed),
  `optuna_ayar.N_DENEME = 8`, `CV_SEEDLER = (42,)`, `BUTCE_KARARI = "2026-12-22"`. Yalnızca baz `olcum` val sonuçları
  görülmüşken, hiçbir ayar ya da test sonucu görülmeden verildi.
  - **Kota okuması:** madde 6'daki "27 Aralık'a kadar kalan Kaggle GPU saati", 26 Aralık'taki haftalık kota
    yenilemesi sayılmadan okundu (`ana` ve testler 26-27 Aralık'a yığılmasın diye). Kural değişikliği değil, belirsiz
    ifadenin okunuşu.
  - **Gerekçe (düzeltildi):** Colab Pro kullanılmaz (K47). A'da LightGCN-dikkat N = 12'de ücretsiz sınırı tek başına
    aşar (24,9 > 30 × 0,8 = 24), kural 8 verir. B'nin kalan ücretsiz kotası ≈ 27 saat (sınır ≈ 21,6):
    GraphSAGE-dikkat N = 8'de bile (31,7) sığmaz; sunucuda koşar (§20; koşu 24,8 dk, N = 8'de 16,2 saat).
  - **Öbür hesapların bildirdiği ihtiyaçlar (bilgi):** A LightGCN-dikkat N 20/12/8 için 28,3 / 24,9 / 19,6 saat
    (`graf` dahil; Two-Tower ölçülmedi); D MLP-dikkat 12,1 / 10,5 / 8,0, SASRec ile N = 8'de 24,1. N = 8'de B'nin
    toplamı 31,7 + 16,8 = 48,5 saat; ekler bu yüzden çekirdeklerden sonra.
  - **Ek modeller (ekip kararı):** SR-GNN, BERT4Rec, SASRec, Two-Tower kendi hesabının çekirdek `ana`'sından sonra,
    26 Aralık'ta yenilenen kotayla koşulabilir ("yenileme sayılmadan" okuma yalnızca çekirdekler için); yetmezse
    `DEGISIKLIKLER_v1.8.md` §10 sırasıyla bırakılır (SR-GNN, BERT4Rec, SASRec, Two-Tower, 2020 testleri). Karar §17'de.
  - **Kod:** yalnızca `optuna_ayar.py` (adım yönetimi). Şablon ve model sha256'ları değişmedi: duman ve `olcum`
    koşuları geçerli. Not defterleri yeniden üretildi; her hesap not defterini yeni `main`'den yeniden içe aktarır,
    `ayar`'da kendi `olcum` çıktısını Input olarak ekler ve Optuna deneme 2'den sürer.
  - **Doğrulama:** `test_kod_kopyalari` + `test_optuna_korumalar` 33/33 (bir test cv2 seed 44 dosyasını varsayıyordu,
    `CV_SEEDLER`'e bağlandı); `test_model_sablonu`'nun Optuna/tablo testleri + `test_tablolar` 18/18; smoke'ta ALS
    `ayar` (8 deneme) → `dogrula` → `ana` (5 koşu: val × 3, cv1/cv2 × seed 42) uçtan uca koştu.
- **Hesap dağılımı ve etiket (21 Aralık).** A Öykü (LightGCN-dikkat + `graf`, Two-Tower; ALS, FunkSVD, ItemKNN yerel
  CPU'da), B Zührenur (GraphSAGE-dikkat, SR-GNN), C Tunay (LightFM-dikkat, BERT4Rec), D Aysu (MLP-dikkat, SASRec).
  SASRec ile SR-GNN'in hesapları yükü dengelemek için yer değiştirdi. Faz 2 kodu `faz2-s2` (`8407eae`) etiketinde.
  - **Neden:** ID'ye bağlı 8 model yeni (eğitimde hiç satılmamış) ürünü hiç öneremiyordu (−1e9). T3'te cold
    hedeflerden yapısal olarak 0 alıyorlardı.
  - **S2** (`hm_model/cold_s2.py`, K40): en yakın 20 sıcak ürün (11 kategorik `item_static` sütunu, kosinüs; 0 eşleşmez;
    eşitlikte K17 tie_key), softmax(sim/0,1), norm komşu ortalamasına. Bağlanan modeller: ALS, FunkSVD, ItemKNN
    (benzerlik sütunu), LightFM-dikkat id ([v;b]), LightGCN-dikkat (yayılım vektörü), SASRec, BERT4Rec, SR-GNN (gömme).
    Yalnızca puanlanan ürünlerde cold varken kurulur: eğitim, erken durdurma ve T1 birebir aynı. Taban
    `lightfm.py`/`lightgcn.py` değişmedi.
  - **T2** (`hm_model/cold_t2.py`): puanlayıcı değişmez; `predictions_top20_full` dosyalarını paketin kendi puanlayıcı
    dosyalarıyla, ilgili küme yalnızca cold hedeflerle sınırlanarak ölçer (K10 alt sınır, K42 üçlüsü, cold payı, seed
    ortalaması). Üst sınır hesaplanmaz (hedef penceresi bilgisi ister). 2019'da DUR. `n_cold_targets` < 300 için R5
    havuzu.
  - **Süre** (Mac CPU, gerçek boyutlu sentetik): komşu araması hm-v1'de ≈ 23 sn, smoke'ta ≈ 57 sn (önce 42 / 95 sn;
    özellik başına one-hot tablosuyla hızlandı), pencere başına bir kez, oturum içinde önbellekte. `fit_seconds`'a
    girmez.
  - **Testler:** yeni `unit_tests/test_cold.py` 23 test. Bütün test takımı: 200 geçti, 92 atlandı (bu makinede smoke
    paketi yok: K27 dahil paketli testler koşulmadı; smoke'lu makinede koşulmalı). `test_dikkat.py`'nin sentetik
    `item_static`'ine K12'nin öbür 5 sütunu eklendi; beklentisi −1e9 olan iki test S2'ye göre güncellendi.
  - Bütün not defterleri yeniden üretildi (`COLD_SUPPORT = "S2"`, `cold_s2.py` gömülü).
  - **Ders:** temiz çalışma ağacında `git stash` bir şey kaydetmez. Ardından gelen `stash pop` depodaki eski bir stash'i
    uygular. Bu yüzden temel çizgi testi için stash kullanılmaz, `git worktree` kullanılır.

## 2. Son kararlar

### Veri ve ortam
- Ham veri HF `einrafh/hnm-fashion-recommendations-data`, sabit revision
  `acde210b0090be673abdba5f989c48925c856f78` (K1). Kaggle dosyasında da bu değer sabit.
- Veri repo dışında: `~/hm_data/raw`, `~/hm_data/stage1`, `~/hm_data/stage2/{tier}`.
  Sebep: `~/Desktop` iCloud ile senkronize, 3,5 GB'lık dosya sürekli evict ediliyordu.
- Pencereler 7 gün kalır (Bölüm 2.2). Eğitim verisi kesimden önceki 2 yılın tamamıdır;
  7 gün yalnızca tahmin edilen haftadır. 7/14/28 günlük `item_dyn` sütunları da belgedeki
  gibi kalır (K13, K38).

### Aşama 1
- `item_idx`: `article_id` artan sırayla 0..105.541 (K5).
- `item_static` yalnızca `articles.csv`'den; işlemden türeyen sütun yok (K12/K14).
- **K12 `*_idx = 0` (bilinmiyor):** null, kod -1 ya da etiketi "Unknown"/"Undefined"
  (küçük harfle karşılaştırılır) olan satırlar 0; kalan KODLAR artan sırayla 1..
  `articles.csv`'de kategorik sütunlarda null yoktur, bilinmeyenler kodla yazılmıştır
  (-1/Unknown, garment_group 1001/Unknown, algılanan renk 6/Undefined ve 14/undefined).
  0 alan satırlar: product_type 121, product_group 121, graphical_appearance 52,
  colour_group 28, perceived_colour_value 133, perceived_colour_master 790,
  garment_group 3.873.
- `cust_static`: `customer_id, age, age_missing, club_member_status, fashion_news_frequency`;
  null'lar doldurulmaz; `postal_code`, `FN`, `Active` kullanılmaz.
- Örneklem (K2): smoke 13.624, tune 136.872, v1 274.008, full 1.371.980; `cust_idx`
  örneklem içinde `customer_id` artan sırayla.

### Aşama 2
- Olay (K3): aynı (müşteri, ürün, gün) tek olay; `price` ortalama, `channel` en küçük
  `sales_channel_id`, `n_rows` birleşen satır sayısı. Yalnızca paketin örneklem müşterileri.
- `ord_key` (K4): `((article_id * 2654435761) + int(customer_id[:8], 16)) mod 2^32`.
- `blocks_train`: `date < cut`; `day_idx = cut - date` (>= 1).
- **`item_dyn` ve sıcak havuz paketin örnekleminden** hesaplanır (Bölüm 9 sınırlamalar:
  "havuz ve popülerlik tam veriye göre farklı"; K48; K53).
- **K13 ayrıntıları:**
  - `n_train` = eğitimdeki olay sayısı.
  - Son N gün = `day_idx <= N` (son 7 gün = cut-7 .. cut-1).
  - Ürün tipi = `product_type_no` (132 kod; `product_type_name` 131 değer, bir isim iki koda karşılık geliyor).
  - Tip ortalaması = tipin eğitim olay fiyatlarının ortalaması (satış ağırlıklı); tipte hiç
    satış yoksa tüm eğitim olaylarının ortalaması.
  - Hiç satılmamış ürünün `price_mean`'i = tip ortalaması; `rel_price = price_mean / tip ortalaması`.
  - `price_last28`: son 28 günde satış yoksa `price_mean`.
  - `first_seen` / `age_days`: hiç satılmamış üründe boş kalır.
- Hedef (Bölüm 2.3): pencere içindeki ilk alışveriş günündeki farklı ürünler; geçmişi
  olmayan müşteri hedefe girmez, `new_customer` olarak sayılır. Bayraklar `is_repeat`,
  `in_last_basket` (son geçmiş günün ürünleri), `is_cold` (`n_train == 0`).

### İçerik hash'leri
- Parquet byte'ları değil, `fingerprint.py::content_hash` ile: sabit anahtara göre sort,
  sabit sütun sırası, `polars.write_csv()` varsayılanları (başlık var, `,`, `\n`, null boş
  hücre), UTF-8 sha256.
- `cust_idx` hash'e girmez, yerine `customer_id` kullanılır. Aşama 2'de float sütunlar 4
  ondalığa yuvarlanıp Float64 yazılır.
- Aşama 1 değerleri:
  - `item_index_hash` = `8d14707e7767f51ee82fd3b3cfd21ef2f0ce5267784457045b274a6c11a9a87e`
  - `sample_v1_members_hash` = `e05fa1d1077722748188e05d0d0c2454eb768f9446f1fd30afed473a0bde9ec5`
  - `item_static_hash` (25 sütun, `*_idx` dahil, sort `item_idx`) = `fa340c025785f3d428d47583fd9e5e042bff1f7c6aa6c102e6d85dcd6f2c9d58`
  - `item_static_decoded_hash` (14 sütun, `*_name` etiketleri) = `a2af5de30396a4fdebf8b5d60ee15ab49bd0ca18b4a08ba9ad14a8743a40b950`
  - `cust_static_hash` = `69917104018711304aaf8db27b8f18c29befed2446b5104b8e81dae0620e0138`
  - `sample_v1_hash` (`customer_id, bucket`) = `e805dfe3ffce17f732b40b80a72419e942b5a2bb9e9f470acb14d240d63c9a94`
- Aşama 2 değerleri: `~/hm_data/stage2/{tier}/config_hm_v1.json` → `stage2.content_hashes`
  (17 hash). v1 `item_dyn_hash`: cv1 `709f44bbe5ad`, cv2 `26d304af65fe`, val `25d7dc1ed5a4`,
  test `1ff512325eed`.

### Aşama 4 (sızıntı denetimi)
- `hm_pipeline/sizinti_denetimi.py` (Kaggle: `HM_Asama4_kaggle.py`), yayınlanan parquet
  dosyaları üzerinden, tüm müşteriler için 30 kontrol. Çıktı: `{tier}/sizinti_denetimi_cikti.txt`.
- Yeniden hesaplamalar üretici koddan bağımsız; kontrol 21 ham işlemlerden, kontrol 9
  `customers.csv`'den. Kontrol 23 (pertürbasyon) üreticinin kendisini çağırır.
- Kontrol 7 olayları ham işlemlerle, kontrol 21 `item_dyn`'in tüm sütunlarını bağımsız hesapla karşılaştırır.
- Enjeksiyon testi: 21 hata türü (aralarında `day_idx < 7` hatası, test haftasından düşen olay ve
  hata vermeyen sızıntılı üretici), her biri kendi hedef kontrolüyle eşlenmiş; config hash'leri
  bozuk dosyaya göre yeniden yazılır ki kontrol 18 her şeyi bedavaya yakalamasın.
- 26-29: test mantığı denetimde; Aşama 3'ten yalnızca `top_k` ve `score_frame` beklenir
  (önerilen sözleşme `AGENTS.md`'de). Yoksa BEKLEMEDE (K46).

- **Bağımsız doğrulama ve K33 düzeltmesi (10 Aralık 2026):** ALS ve MLP'nin müşteri bazındaki test metrikleri ve
  R1-R4 (paketin puanlayıcısıyla yeniden hesaplandı) üzerinde K37 eşlenik bootstrap (2000 tekrar, %95, seed 0):
  ALS − R4 +0,00227 [+0,00013, +0,00443], ALS − R2 +0,00641 [+0,00427, +0,00867], MLP − R1 +0,00031
  [−0,00041, +0,00105] (anlamlı değil). Holm düzeltmesiyle ALS − R4 anlamlı değil (p 0,11). Belgelerdeki 80
  ortalama dosyalarla birebir tuttu. Aynı denetim K33'ün "en ucuz" maddesinin kodda olmadığını gösterdi;
  düzeltme AGENTS.md "Ekip kararları" madde 13.

## 3. Gerçek veri sonuçları

- Ham dosyalar: 105.542 ürün, 1.371.980 müşteri, 31.788.324 işlem, 2018-09-20 → 2020-09-22;
  3 dosyanın sha256'sı HF özetleriyle aynı.
- v1 (%20): ham satır 6.344.658 (≈6,4 M, -%0,9), olay 5.699.733 (≈5,8 M, -%1,7),
  birleştirme kaybı %10,2, tekrar çifti oranı %4,2, müşteri başına olay medyanı 9.

| Pencere | Hedef müşteri | Yeni müşteri | Soğuk hedef | Sıcak havuz |
|---|---|---|---|---|
| cv1 | 14.850 | 1.206 | 1.937 | 90.346 |
| cv2 | 13.930 | 1.162 | 2.680 | 91.126 |
| val | 13.129 | 1.102 | 2.671 | 91.999 |
| test | 12.575 | 1.079 | 2.025 | 92.769 |

- Test: 12.575 + 1.079 yeni = 13.654 (Bölüm 7.2 ≈13.800, -%1,1).
- Soğuk hedef her pencerede 300'ün üstünde; R5 havuzlaması gerekmiyor.
- tune (%10): 2.842.634 olay (≈2,9 M), val hedef 6.553 (belge ≈6.000-6.900).
- **Sıcak havuz sapması (-%7,2):** belge ≈100 bin diyor, v1'de 92.769. %20 örneklemde tüm
  zamanda satılmış ürün sayısı zaten 93.384; sıcak havuz bundan büyük olamaz. ≈100 bin tahmini
  tam veriye (104.547 satın alınan ürün) göre yazılmış görünüyor. Bu yüzden v1
  `--accept-deviation` ile çalıştırılır; sapma config'teki `expected_check`'te kayıtlı.

- Sızıntı denetimi: smoke ve v1'de 25 kontrol (1-25) geçti, 21 enjeksiyonun 21'i kendi hedef
  kontrolünce yakalandı (kontrol 30 geçti), Aşama 3 dosyalarıyla 26-29 da geçti (v1: kaba kuvvet
  5.000 müşteride en büyük fark 2,2e-16; rastgele recall@20 0,00027 ≈ rastgele düzey 0,00022;
  kâhin ndcg@10 = 1,0 -> alarm). Sonuç: 30/30.
- Kaggle'da Aşama 1 -> 2 -> 3 -> 4 zinciri çalıştırıldı: smoke ve v1 denetim raporları yereldekilerle
  aynı sonucu verdi, ikisi de 30/30 ("paket yayınlanabilir"); scorer_sha256 `09fc22f7dcd7…`.
- tune denetimi de 30/30.
- **R1-R4 (K38):** R2'nin W'si val'de (next_distinct, T1, NDCG@10) üç kademede de **14** seçildi
  (v1: W=7 0,01124; W=14 0,01205; W=28 0,00955). v1 next_distinct/T1 NDCG@10:

| Pencere | R1 | R2 (W=14) | R3 | R4 |
|---|---|---|---|---|
| cv1 | 0,00652 | 0,01153 | 0,01467 | 0,01549 |
| cv2 | 0,00590 | 0,01218 | 0,01563 | 0,01729 |
| val | 0,00533 | 0,01205 | 0,01467 | 0,01611 |
| test | 0,00528 | 0,01488 | 0,01593 | 0,01901 |

  Her pencerede R4 ≥ R3 > R2 > R1: müşterinin kendi geçmişi ve yakın dönem popülerliği en güçlü
  eğitimsiz sinyaller. Tüm görev × kapsam satırları `refs/refs_{pencere}.csv`'de.

### 21 Aralık: Faz 2 ölçümleri ve zamansal graf düzeltmesi (madde 15)

- B hesabı (GraphSAGE-dikkat + SR-GNN) duman testi ve `olcum`'u koştu. Kod kopyaları `main` ile aynı, cihaz cuda (T4),
  K25/K26/K27 geçti. SR-GNN: hm-v1-tune val NDCG@10 0,01075 (iki deneme birebir aynı), top-10'da 1.711 farklı ürün;
  ihtiyaç N 20/12/8 için 25,4 / 21,9 / 16,8 GPU saati. GraphSAGE-dikkat: 0,00116 (R1 0,0049), top-10'da 29 farklı ürün;
  ihtiyaç 29,0 / 25,1 / 19,2.
- Tanı (yerelde, Kaggle ağırlıklarıyla, dosya değiştirmeden):
  - smoke'ta standart graf öneriyi çeşitlendiriyor (424 ürün, zamansal 27), ama öneriler yine son haftaların en çok
    satanları (τ = 14 ağırlığının tasarım sonucu);
  - tahmin grafı hafta-0 eğitim grafıyla aynı (264.256 kenar);
  - tune'da top-10'un %90'ı ilk satışı son 7 günde olan, eğitimin hiç görmediği ürünler. Bunlar cold gibi puanlanınca
    NDCG 0,0012 → 0,0045.
- Düzeltme yalnızca `graphsage_dikkat.py` ve `lightgcn_dikkat.py`'de (`zaman.py`'ye yazılsaydı `BAGIMLI` yüzünden
  LightFM, MLP ve Two-Tower'ın sha'sı da değişir, onlar da yeniden koşardı). `aciklama.py` aynı tabloyu kullanır.
  Standart grafta kayıplar ve skorlar birebir aynı; LightGCN zamansal eğitimi birebir aynı. Yeni testler
  `unit_tests/test_son_hafta.py`.
- Açık: düzeltmeden sonra da GraphSAGE-dikkat top-10'unda 32 farklı ürün; sınırlama olarak raporlanır.

### 22 Aralık: A hesabı ve yerel modellerin `olcum`'u (`sonuclar/OLCUM_v1.8.md`)

- **Paketler:** dört Kaggle dataset'i indirildi; yerel `hm-v1-smoke`, `hm-v1-tune`, `hm-v1` byte byte Kaggle'dakiyle
  aynı (`SHA256SUMS` aynı, zip'teki her dosya doğrulandı). `hm-v1-2019` içi açılmadan yerleştirildi (57/57 doğrulandı).
- **LightGCN-dikkat (Kaggle T4, §15'ten sonra yeni not defteri):** duman testi geçti (K25, K26, K27, Hücre 2b). Tune
  val NDCG@10 0,01091 (iki deneme; T4 farkı skor ≤ 6,7e-6), en iyi epoch 6, koşu 26,0 dk; ihtiyaç N 20/12/8 için
  28,3 / 24,9 / 19,6 saat (graf dahil). Son 7 günün ürünleri top-10'un %0,02'si.
- **ALS (yerel CPU):** 0,01626 (birebir aynı), 1,1 dk; ihtiyaç 1,1 / 1,0 / 0,75 saat.
- **FunkSVD:** ilk ölçüm CPU'da (49,3 dk/koşu, 2019 paketi yokken). Sonra yerel GPU'ya geçildi (`venv_gpu`, §16):
  aynı seed birebir aynı, K27 geçti; 0,01139, en iyi epoch 84, 25,0 dk; ihtiyaç 24,7 / 21,4 / 16,4 saat. Bütçede
  yalnızca GPU ölçümü kullanılır.
- **ItemKNN koşulmaz** (§16; proposal dışı, zaman). Yarım kalan ölçüm sonuç üretmedi.
- **Gözlem:** LightGCN-dikkat'in baz ayarında en sık ürün müşterilerin %95'inin top-10'unda, 1. sıradaki ürün %81'inde
  aynı (ALS'de %9 ve %2); kayıp hızla düşüyor, NDCG 6. epoch'ta tepe, katman ağırlıkları 0. katmana kayıyor (0,89).
  `ayar`'dan sonra aynı sütunlarla yeniden bakılır.
- **Bütçe:** A'da LightGCN N = 12'de 24 saati (30 saatin %80'i) az farkla aşıyor; B'de GraphSAGE de öyle (eski ölçüm).
  Karar 22 Aralık'ta verildi: N = 8 (gerekçe ve hesaplar yukarıda, 1. Durum).

### 22 Aralık: B ve D hesaplarının `olcum`'u (`sonuclar/OLCUM_v1.8.md`)

- **GraphSAGE-dikkat (B, §15'ten sonra):** duman geçti (K26, K27; Hücre 2b kayıplar aynı değil, skor farkı 0,0037).
  Tune: aynı seed'le iki deneme farklı, 0,00709 / 0,00560, en iyi epoch 13 / 8, top-10 örtüşmesi %37; K32 eşiği
  ≈ 0,0015. Son 7 günün ürünleri top-10'da %0 (§15'ten önce %90, NDCG 0,00116). Top-10'da 109 / 75 farklı ürün: sorun hafifledi, çözülmedi. Koşu
  48,5 dk; ihtiyaç 47,9 / 41,4 / 31,7 saat.
- **SR-GNN (B, ek):** duman geçti (K27, Hücre 2b birebir). 0,01075, birebir aynı, en iyi epoch 3; 25,4 / 21,9 / 16,8.
- **MLP-dikkat (D):** 0,01086, birebir aynı, en iyi epoch 1, 12,2 dk; 12,1 / 10,5 / 8,0 saat.
- **SASRec (D, ek):** 0,01086, birebir aynı (torch'un deterministik olmayan attention uyarısına rağmen), en iyi epoch
  10; 24,2 / 21,0 / 16,1 saat. MLP ve SASRec'in duman testi geçti (K26, K25, K27; Hücre 2b birebir aynı).
- **Bütçe:** LightGCN N = 12'de A'nın ücretsiz sınırını aşıyor (24,9 > 24); GraphSAGE sunucuda (§20). D'de MLP + SASRec
  N = 8'de 24,1. Karar 22 Aralık'ta verildi: N = 8 (`DEGISIKLIKLER_v1.8.md` §17).
- **Gözlem:** MLP-dikkat ve GraphSAGE-dikkat da LightGCN gibi ortak liste öneriyor; SASRec ve SR-GNN çeşitli. Dizi
  modellerinin readout ağırlıkları 57–112 gün kovasında toplanıyor.
- **Kaggle oturumları** (bazıları gizli; gizli olanı yalnız sahibi ve ortak ettikleri açar):
  - B GraphSAGE-dikkat `olcum`: https://www.kaggle.com/code/zhrenurydoan/graph/notebook?scriptVersionId=386132636
  - B SR-GNN: https://www.kaggle.com/code/zhrenurydoan/hm-srgnn/log
  - D MLP-dikkat: https://www.kaggle.com/code/aysuulusoy/hm-mlp-dikkat
  - D SASRec: https://www.kaggle.com/code/aysuulusoy/hm-sasrec
  - B SR-GNN `ayar`: https://www.kaggle.com/code/zhrenurydoan/srgnn-ayar
  - B SR-GNN `dogrula`: https://www.kaggle.com/code/zhrenurydoan/srgnn-dogrula
  - B SR-GNN `ana` (ağırlıklar, `sabit_epoch = 8`): https://www.kaggle.com/code/zhrenurydoan/sr-gnn-ana
  - B SR-GNN karışım: https://www.kaggle.com/code/zhrenurydoan/hm-kar-m-srgnn
  - D MLP-dikkat `ayar` / `ana` / `dogrula` (aynı notebook'un sürümleri): https://www.kaggle.com/code/aysuulusoy/hm-mlp-dikkat-ayar
  - C LightFM-dikkat (loglardaki girdi adı): https://www.kaggle.com/code/tunayakc/hm-lightfm-dikkat

## 4. Öğrenilen dersler

- polars join'de `null == null` eşleşmez; nullable sütunda önce sentinel ile doldurulur
  (`sampling.py`).
- HF'de ~105 bin dosyalı depoda tam liste sorguları sessizce kırpılır; dosyalar
  `get_paths_info` ile tek tek sorgulanır.
- `articles.csv`'de bilinmeyen değerler null değil, kodla yazılmış; yalnızca null'a bakmak
  K12'deki 0'ı hiç kullanmaz.
- Sentetik test yetmez; her aşama gerçek veriyle Bölüm 7.2 büyüklüklerine karşı denenir.

## 5. Açık işler

- Dataset'lerin ekiple paylaşılması (Settings -> Sharing, Can edit) ve duyurusu (Aşama 5 madde 4).
- Puanlayıcı sert kuralları için birim testleri (Aşama 7+ ile birlikte). S2 komşu havuzu testleri yazıldı
  (`unit_tests/test_cold.py`, dal `cold-s2-t2`).
- Paket kararları: paket başına `cust_static` örnekleme süzülmüş ve `cust_idx`'li; birim testleri
  repoda ve pakette `unit_tests/` (testler `hm_pipeline/` ve kökteki Aşama 3 dosyalarına bağlı); denetim kodu `sizinti_denetimi_hm.py` + `hm_pipeline/`.

## 23 Aralık: karışım katmanı

**Karışım katmanı (§21, 23 Aralık; ekip ve danışman onayladı):** eğitimden sonra skor/σ + β·pop + γ·geçmiş (hm_model/gecmis_karisim.py, karisim_kos.py; yeniden eğitim yok, mevcut dosyalar değişmedi). β, γ hm-v1 val'de seçilir ve testlerden ÖNCE config/karisim_secim_{model}.json olarak commit edilir. Tune val, tek seed: LightFM 0,01397 → 0,02450, modelsiz kontrol 0,01881 (gerçek pakette doğrulandı; 6 test ve K27 geçti). Orijinal sonuçlar aynen raporlanır. Kaggle not defteri HM_Karisim (kaggle_pasteable/uret_karisim_defteri.py ile üretilir) ve test kilidi eklendi; gerçek Kaggle ortamında henüz koşulmadı.

**LightGCN-dikkat'in yeri (23 Aralık, ekip kararı):** A'nın Kaggle'ında koşar (§20 eki); `olcum`, `ayar`, `graf` orada başlatıldı. Sunucuya geçiş iptal; GraphSAGE-dikkat sunucuda kalır. Hiçbir test sonucu görülmedi.

## 23 Aralık 2026: SR-GNN `ayar` (B hesabı)

- 8 deneme tamam (tune val, seed 42). Deneme 4 (adim 1, d 64, lr 0,0043, S 50) 0,013386; baz 0,010746; tek K33 adayı. `dogrula` bekliyor.
- Kayıt: `sonuclar/srgnn_v1.8/` (`srgnn` dalı).

## 23 Aralık 2026: LightFM-dikkat hibrit `ayar`, `dogrula`, `ana` (C hesabı)

- `ayar`: 8 deneme (tune val, seed 42). Deneme 6 (d 64, lr 0,00122, l2 2,38e-4, id_drop 0,195, tau 7) 0,015635; baz 0,013966; tek K33 adayı.
- `dogrula` (hm-v1 val, 3 seed): deneme 6 ortalama 0,017316, baz 0,016056; fark +0,00126 > 0,001, deneme 6 seçildi.
- `ana`: cv1 0,015294 (en iyi epoch 1), cv2 0,017620 (4); K35 e = [1, 4, 15, 16, 17] → hibrit `sabit_epoch = 15`. `id` kipinin `ana` koşusu sürüyor.
- Duman özetleri: LightFM-dikkat hibrit ve BERT4Rec `sonuclar/olcum_v1.8/kosu_ozetleri/hm-v1-smoke/` altına eklendi.
- Kayıt: `sonuclar/lightfm_dikkat_v1.8/` (`lightfm-dikkat-sonuclari` dalı).

## 23 Aralık 2026: sonuç dalları `main`'de

- Birleştirilen dallar: `srgnn`, `mlp-dikkat-ayar-sonucu`, `lightfm-dikkat-sonuclari`, `als-v1.8`, `funksvd-v1.8`, `graphsage-v1.8`. Dallar silinmedi. Kod değişmedi.
- SR-GNN `dogrula`: deneme 4 ortalama 0,013686, baz 0,012729; fark 0,000956 < 0,001, baz seçildi. `ana`: cv1 0,012446, cv2 0,012640; `sabit_epoch = 8`.
- MLP-dikkat: baz seçildi; val ortalaması 0,010952; `sabit_epoch = 2`.
- Kalan: SR-GNN, MLP, LightFM karışımı; LightFM `id` `ana`; karışım seçim dosyalarının `config/`'e, sabit epoch'ların commit edilmesi (testten önce). Ağırlık Release'leri yalnız SR-GNN ve MLP için yüklü.

## 23 Aralık 2026: karışım seçim dosyaları `config/`'te (testten önce, test açılmadı)

| Dosya | sha256 |
|---|---|
| `karisim_secim_als.json` | `0c2b2fae6443b928626a5a27ceb50117bd07f2145eaec3333a119819963b0f4b` |
| `karisim_secim_funksvd.json` | `cd7455a8cdd8919948f99beed9b17cc270c9f4ad0a5f7fd9c56718fa91c0c42c` |
| `karisim_secim_graphsage_dikkat.json` | `a809c1a8638dde758deb7db909996af7174d80f9e67c311345282f4ffde0a262` |
| `karisim_secim_srgnn.json` | `3c3be1823221534b9c33b776236c93827e0618d0d85ace35ac2a96b10428143a` |
| `karisim_secim_modelsiz.json` | `f6d3af6e959787cb6506375a8f588bc27b57ed1b98e86a36c15fbe452bc3ec9d` |

- SR-GNN karışım (NDCG@10, ham → karışım; modelsiz): val 0,01273 → 0,02143 (0,01815); cv1 0,01245 → 0,02053 (0,01729); cv2 0,01264 → 0,02207 (0,01856). R4 ve modelsiz ölçütü üç pencerede geçti.
- MLP-dikkat ve LightFM-dikkat seçim dosyaları bekleniyor.

## 23 Aralık 2026: LightFM-dikkat id `ana` ve iki kipin karışımı (C hesabı)

- `ana` id (hibritin `optuna_006` ayarıyla): val ortalama 0,013836, cv1 0,013795, cv2 0,015384; K35 e = [11, 13, 19, 25, 54] → id `sabit_epoch = 19`.
- Karışım (hm-v1 val 3 seed): hibrit β 4, γ 2, `sayi`, 0,017316 → 0,025097; id β 8, γ 4, `sayi`, 0,013836 → 0,021079; modelsiz 0,018146. Kabul (ii), R4 ve modelsiz ölçütleri iki kipte de geçti.
- Seçim dosyaları `config/karisim_secim_lightfm_dikkat_hibrit.json` (`ccaa4229…`) ve `_id.json` (`66f7676b…`); modelsiz dosya aynı çıktı. Test açılmadı.
- BERT4Rec bırakıldı (§17 eki, 23 Aralık; §10 sırası, `ayar` başlamadan).
- Kayıt: `sonuclar/lightfm_dikkat_v1.8/` (`lightfm-dikkat-id-karisim` dalı).

## 24 Aralık 2026: test tarihi şartı kaldırıldı (C hesabının kararı)

- "26 Aralık'tan erken test yalnız bütün modellerin `ana`'sı ve seçimleri commit edildiyse" şartı kaldırıldı: `sabit_epoch`'u ve
  karışım seçim dosyaları git'e girmiş model 24 Aralık'tan itibaren test edilebilir. Planlanan tarih 26 Aralık.
- LightFM-dikkat `test_2019` hibrit 24 Aralık'ta başlatıldı (`sabit_epoch` 15/19 ve seçim dosyaları 23 Aralık'ta commit edildi).
  Bu değişiklik yazılırken hiçbir test sonucu görülmemişti. O sırada LightGCN-dikkat, Two-Tower ve SASRec'in `ana`'sı bitmemişti.

## 25 Aralık 2026: LightFM-dikkat birincil testi (`hm-v1-2019`, C hesabı)

- `test_2019` hibrit (24 Aralık, `sabit_epoch` 15) ve id (25 Aralık, 19): `optuna_006`, seed 42/43/44, hepsi `fixed_epochs`;
  kod sha256 `e0348c38…` / `d951d4c5…`, Tesla T4, `alarm` yok.
- Karışım testi (`HM_Karisim`, `TEST_PAKET = "hm-v1-2019"`): `config/`'teki seçimler uygulandı (hibrit `ccaa4229…`, id
  `66f7676b…`, modelsiz `f6d3af6e…`); yeni seçim yapılmadı. id karışım testinin ilk denemesi 29. saniyede DUR (K6) ile durdu:
  val çıktısı (seçim dosyası) Input olarak eklenmemişti; model yüklenmeden durduğu için test sonucu üretilmedi. Input
  eklenip yeniden koşuldu.
- T1 next_distinct NDCG@10 (3 seed ortalaması): hibrit 0,01671 → karışımlı 0,02265; id 0,01415 → karışımlı 0,01931;
  modelsiz 0,01617. Val'deki sıra testte de aynı. Ham id modelsizin altında. Karışım sonuçları keşiftir.
- Kayıt: `sonuclar/lightfm_dikkat_v1.8/` (`lightfm-dikkat-test-2019` dalı).

## 25 Aralık 2026: LightFM-dikkat ikincil 2020 testi (`hm-v1-ana`, C hesabı)

- `test` hibrit (`sabit_epoch` 15) ve id (19): `optuna_006`, seed 42/43/44, hepsi `fixed_epochs`; kod sha256 aynı, Tesla T4, `alarm` yok.
- Karışım testi `TEST_PAKET = "hm-v1-ana"` ile, aynı seçim dosyalarıyla (yeni seçim yok).
- T1 next_distinct NDCG@10 (3 seed ortalaması): hibrit 0,01797 → karışımlı 0,02800; id 0,01464 → karışımlı 0,02344;
  modelsiz 0,02058. Sıra 2019 ile aynı; 2020'de ham iki kip de modelsizin altında.
- LightFM-dikkat'in bütün adımları bitti. Kayıt: `sonuclar/lightfm_dikkat_v1.8/` (`lightfm-dikkat-test-2020` dalı).

## 26 Aralık 2026: testler ve tablolar tamam, sunum kapsamı

- ItemKNN koşuldu (§22); ALS, FunkSVD, ItemKNN, GraphSAGE-dikkat, LightGCN-dikkat, LightFM-dikkat, MLP-dikkat testleri
  ve karışım testleri `main`'de (MLP-dikkat 2020 karışımı: 13,90 → 21,54, ×1000; modelsiz 20,58).
- `HM_Tablolar` Hücre 2 kodu yerelde koşuldu (7 sonuç klasörü, `hm-v1-2019` ve `hm-v1`): `sonuclar/tablolar_v1.8/`.
- R4'ü iki test yılında anlamlı geçen tek model ALS (2019 +7,38 [+5,69, +9,01]; 2020 +3,21 [+1,61, +4,90]; ×1000,
  Holm p 0,011). Tam tablolar `sonuclar/README.md`.
- Sunum ve rapor: graf modelleri, açıklanabilirlik ve kullanıcı çalışması gelecek dönemin konusu olarak yazılır.
- Demo: `demo/model_hareket.html`; kayıtlı 2019 test tahminlerini (seed 42) gösterir, model çalıştırmaz.
- Karışımlı sonuçların güven aralıkları (keşif, yeni test yok): ItemKNN, ALS, LightFM (hibrit, id), FunkSVD ve MLP iki yılda
  da R4'ün üstünde. Modelsiz kontrolün de üstündeler; tek istisna MLP 2019 (+0,59 [-0,20; +1,33]). `araclar/karisim_ga.py`.

## 26 Aralık: dönem raporu (İngilizce) ve demo
- `reports/COMP491_Final_Report_GraphRec.docx` / `.pdf` eklendi: veri seti seçimi (REES46, MerRec → H&M), kapsama@10 / ilk-100 payı tablosu (tanı amaçlı), UML sınıf diyagramı, karışım güven aralıkları. Graf modelleri ikinci döneme.
- Karışım güven aralıkları bağımsız bir hesapla (müşteri kimliğine göre eşleme, farklı tohum, 10.000 örnek) doğrulandı: ortalamalar aynı, anlamlılık sonuçları aynı.
- `demo/model_hareket.html`: sonuç ekranındaki güven aralığı notu güncellendi.
