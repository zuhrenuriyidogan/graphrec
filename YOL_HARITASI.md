# Yol haritası: Aşama 6-12 (kalan işler)

Kaynak: donmuş belge v1.6 (Bölüm 4 aşamaları, Bölüm 5 iş bölümü, Bölüm 6 takvim). Bu dosya belgeyi
değiştirmez; her aşamada **ne yapılır, hangi kodla, ne zaman bitti sayılır** ve **ortak aracın durumu** yazar.
Kural çelişirse belge geçerlidir.

**Değişmeyen ilke:** herkes aynı şablonla eğitir (`hm_model/sablon.py`, Kaggle'da `HM_*_kaggle.py`). Şablon
veriyi yükler, kesimi kontrol eder (K26), epoch 0 kontrolünü yapar (K25), erken durdurur (K21, K22), top-20
dosyalarını yazar (K16), tek puanlayıcıdan geçirir (K18), kayıtları tutar (K28), K27 testini çalıştırır. Model
sahibi yalnızca `ModelArayuzu`'nu yazar (`epoch_based`, `loss_type`, `initial_loss`, `n_softmax_classes`,
`fit_epoch`, `score_batch`, `get_state`, `set_state`) ve `VARYANTLAR`'ı Bölüm 3'ten alır.


## Optuna ile baştan (danışmanın isteği, AGENTS.md "Ekip kararları" madde 10)

Aşama 7'nin sabit taraması (baz + 4 varyant) yerine Optuna; Aşama 8-12 aynen. Her model için sırayla:

| Adım | Komut (`python -m hm_model.optuna_ayar ... --model <m>`; Kaggle'da Hücre 3 `OPTUNA_ADIM`) | Çıktı |
|:---|:---|:---|
| 1. Ayar | `ayar` (20 deneme, `hm-v1-tune`, val, seed 42; yarıda kalırsa aynı komut kaldığı yerden sürer) | `tuning/{model}_optuna.csv` |
| 2. K33 | `dogrula` (en iyi deneme eşiği aşarsa onu ve bazı `hm-v1` val'de 3 seed) | `selected` sütunu |
| 3. Aşama 8 | `ana` (seçilen ayar, val/cv1/cv2 × 42/43/44; 9 en iyi epoch ve alt medyan yazdırılır) | sabit epoch |
| 4. Kayıt | sabit epoch ve 9 değer test öncesi commit edilir (madde 8) | commit |
| 5. Aşama 9 | `test --test-onay --sabit-epoch N` (her seed bir kez) | test sonuçları |

Bitenler: ALS ve MLP (zamansız; `sonuclar/`). **Öncelik (10 Aralık 2026):** LightGCN-zaman -> GraphSAGE -> LightFM-zaman; SASRec, BERT4Rec, SR-GNN ve Two-Tower bekliyor. Kaggle'da her commit `OPTUNA_KOSU_SINIRI` kadar koşu yapıp biter (AGENTS madde 13). Bağımsız doğrulama: `sonuclar/dogrulama/`. Sıradakiler, hepsi zaman sürümüyle: LightFM-zaman hibrit (T4) -> id -> MLP-zaman (RTX 4060) -> LightGCN-zaman.
**Bundan sonraki her eğitim zamanlı (madde 11, K55-K56):** LightFM, MLP ve LightGCN yalnızca `--model lightfm_zaman | mlp_zaman | lightgcn_zaman` ile koşulur (not defterleri `HM_*_zaman_kaggle.py`). Baz zamanlıdır ve sonuç her zaman zamanlıdır (K56 d, v1.5): baz τ 14 + mevsim ay (LightFM hibrit, MLP) + pooled readout havuz (hepsi; müşteri = kimlik + son 50 tekil ürünün exp(-yaş/τ) ağırlıklı ortalaması, puanlanan ürün havuzdan çıkarılır, eğitimde ve tahminde; LightGCN'de ağırlıklı komşuluk); ayarda yalnızca τ {7, 14, 28, 56} aranır, mevsim ve readout hep açık. Zamansız koşu yapılmaz; zamansız ana modellerin mevcut sonuçları karşılaştırma tabanıdır. Yeni modeller zaman bilgisini kullanır (τ ağırlığı ya da alışveriş sırası). Sıra: LightFM-zaman hibrit -> LightFM-zaman id -> MLP-zaman -> LightGCN-zaman; paralel olarak sahipleri SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower'ın ayarına başlar (kod hazır, madde 12).
Yeni sonuç belgeleri `sonuclar/` altına yazılır. Eski sabit taramanın sonuçları (1. bulgu) `eski_dosyalar/` altında arşivlidir, kullanılmaz ve yeni sonuçlarla aynı tabloya konmaz. Kaggle'da not defterleri main'den baştan yapıştırılır.

## Model durumu

| # | Model | Sahip | Kod | Kaggle not defteri | Cold desteği | Durum |
|:---|:---|:---|:---|:---|:---|:---|
| 1 | ALS | Kişi 4 | `hm_model/als.py` | `HM_ALS_kaggle.py` | none → S2 (Aşama 10) | **Optuna bitti** (deneme 10, test NDCG@10 0,02129 > R4; `sonuclar/ALS.md`) |
| 2a | LightFM hibrit | Kişi 4 | `hm_model/lightfm.py` (`kip="hibrit"`) | `HM_LightFM_kaggle.py` | S1 | zaman sürümüyle koşulur (2a-z); 1. bulgu `eski_dosyalar/sonuclar/LIGHTFM_HIBRIT.md` |
| 2b | LightFM id | Kişi 4 | `hm_model/lightfm.py` (`kip="id"`) | `HM_LightFM_kaggle.py` | none → S2 | zaman sürümüyle koşulur (2a-z, `--kip id`; ayar hibritten) |
| 3 | SASRec | Kişi 3 | `hm_model/sasrec.py` (+ `dizi.py`) | `HM_SASRec_kaggle.py` | none → S2 | yazıldı (sıra + readout), smoke geçti (K25, K27); ayar sırada (madde 12) |
| 4 | BERT4Rec | Kişi 3 | `hm_model/bert4rec.py` (+ `dizi.py`) | `HM_BERT4Rec_kaggle.py` | none → S2 | yazıldı (sepet maskesi, sıra + readout), smoke geçti; ayar sırada (madde 12) |
| 5 | SR-GNN | Kişi 4 | `hm_model/srgnn.py` (+ `dizi.py`) | `HM_SRGNN_kaggle.py` | none → S2 | yazıldı (sıra + readout), smoke geçti; ayar sırada (madde 12) |
| 6 | LightGCN | Kişi 1 | `hm_model/lightgcn.py` | `HM_LightGCN_kaggle.py` | none → S2 | zaman sürümüyle koşulur (6-z) |
| 7 | GraphSAGE | Kişi 2 | `hm_model/graphsage.py` (+ `zaman.py`) | `HM_GraphSAGE_kaggle.py` | S1 | yazıldı (τ + mevsim + readout), smoke geçti; ayar sırada (madde 12) |
| 8 | Two-Tower | Kişi 2 | `hm_model/two_tower.py` (+ `dizi.py`, `zaman.py`) | `HM_TwoTower_kaggle.py` (`KIP` featid / feat) | S1 | yazıldı (τ + mevsim + readout), smoke geçti; ayar sırada (madde 12) |
| 2a-z | LightFM-zaman hibrit (+ id) | Kişi 4 | `hm_model/lightfm_zaman.py` | `HM_LightFM_zaman_kaggle.py` | S1 / none | hazır (τ + mevsim + readout; madde 11, K56); Optuna sırada |
| 6-z | LightGCN-zaman | Kişi 1 | `hm_model/lightgcn_zaman.py` | `HM_LightGCN_zaman_kaggle.py` | none → S2 | hazır, smoke geçti (τ + readout; madde 11, K56) |
| ek-z | MLP-zaman | ek görev | `hm_model/mlp_zaman.py` | `HM_MLP_zaman_kaggle.py` | S1 | hazır (τ + mevsim + readout; madde 11, K56); ilk denemeden önce GPU'da aynı seed kontrolü (Hücre 2b, `GPU_AYNI_SEED_KONTROLU = True`) |
| ek | MLP (NCF-tarzı; danışman isteği, Bölüm 3 dışı) | ek görev | `hm_model/mlp.py` | `HM_MLP_kaggle.py` (yerelde `optuna_ayar`) | S1 | **Optuna bitti** (baz, sabit epoch 20, test NDCG@10 0,00559; `sonuclar/MLP.md`) |

Beş yeni model (SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower) yazıldı (madde 12); sahipleri kodu ortak başlangıç
olarak alır; madde 12'deki seçimler (K25 softmax referansı, lr/batch/L2, arama aralıkları) onaylandı, ilk Optuna
denemesinden önce GPU'da Hücre 2b çalıştırılır. Bundan sonra yeni model yazan herkes zamanı baştan kullanır: ortak kod `hm_model/zaman.py` (τ ağırlığı `zaman_agirligi` +
`AgirlikliSira`, mevsim `ay_birimleri` + `hedef_ayi`, pooled readout `gecmis_havuzu` + `havuz_agirligi`; BPR'lı ve ürün
özellikli modeller için hazır `ZamanKarisimi`), ayrı `*_zaman.py` dosyası gerekmez. Herkes `HM_Model_Sablonu_kaggle.py`'deki "SİZİN MODELİNİZ" bölümünü değiştirir; örnek olarak
`lightgcn.py` (BPR, epoch'lu), `als.py` (epoch'suz) ve `lightfm.py` (özellikli, S1) kullanılabilir. Dizi
modelleri kaybı K29'a göre kurar (4096 negatif, popülerlik^0,75, logQ, yalnızca gün sonu pozisyonları; K30).

**Çıktı düzeni (şablon):** `results/{paket}/{model}/{pencere}/{varyant}/` (`paket` = hm-v1-smoke | hm-v1-tune |
hm-v1). Ayar koşuları, K33 doğrulaması ve asıl koşular birbirinin üstüne yazılmaz. Her modelin `VARYANTLAR`'ında
`baz_tekrar` vardır (K32 çifti).

---

## Danışmanın istekleri ve durumu

| İstek | Karşılığı | Durum |
|:---|:---|:---|
| Ön işleme: verinin öncesi ve sonrası | `ONISLEME_RAPORU.md` (ham → örneklem → olaylar → pencereler) | hazır |
| Dengeli, daha küçük alt küme | %20 paketi; rapor §4: müşteri başına işlem, ürün grubu, kanal ve ay payları tam veriyle aynı (fark ≤ 0,002) | hazır |
| Sızıntı yok mu? | 30/30 kontrol, 21/21 enjeksiyon; modellerde K26 ve K27 | hazır |
| Optuna ile ayar | madde 10, `hm_model/optuna_ayar.py` | ALS ve MLP bitti (`sonuclar/`); diğerleri zaman sürümüyle sırada |
| En az iki basit model (ALS, LightFM) | ALS Optuna: test 0,02129 (> R4); LightFM, LightFM-zaman olarak koşulacak | ALS bitti, LightFM sırada |
| İsteğe bağlı MLP | Bölüm 3 dışı ek model; LightFM hibritle aynı girdi, skor MLP'den | zamansız Optuna bitti (test 0,00559); MLP-zaman sırada |
| Zaman bilgisi, mevsim, pooled readout | K55-K56: τ yakın dönem ağırlığı, ay × ürün özelliği mevsim terimi, son satın alımların τ ağırlıklı havuzu | kod hazır, testli; Optuna koşuları sırada |
| Veri artırma | - | ertelendi |

Sonuçlar sunulurken: val iyimserdir (nihai sonuç yalnızca test), tek seed kanıt değildir (Bölüm 10 madde 12).

## Aşama 6: duman testi, %1 (22-24 Kasım; geride kalanlar hemen)

- **Girdi:** `hm-v1-smoke`, `PENCERE = "val"`, seed 42.
- **Yapılır:** not defteri çalışır; Hücre 2 sonunda `SORGU_ANI_TESTI = True` ile K27 bir kez koşulur.
- **Kontrol listesi** (Bölüm 4, Aşama 6): K26 assert'i ve 3.000 örnek; K25 (BPR ilk kayıp ≈ 0,693, softmax ≈
  ln(havuz)); kayıp düşüyor; erken durdurma ve `stopped_by`; tahmin dosyaları puanlayıcıdan hatasız;
  `per_user_metrics.parquet`; `groups_*.csv`, `popbias.csv`; `params.json`'da `cold_support`; K27; manifest.
- **Bitti sayılır:** kontrol listesi tamam. Sayılar yorumlanmaz (K45).
- **Açık işler:** LightGCN için Kaggle'da K27 hücresi ve `.pt` kaydının görülmesi; ALS ve LightFM'in Kaggle'da bir
  kez çalıştırılması; diğer 5 modelin kodu.

## Aşama 7: ayar (Optuna), %10 ← şu an buradayız

**Aşama 7 Optuna ile yapılır** (yukarıdaki "Optuna ile baştan" tablosu, AGENTS.md madde 10): 20 deneme,
deneme 0-1 baz, K32 eşiği ve K33 doğrulaması aynı mantıkla; araç `hm_model/optuna_ayar.py`, tablo
`tuning/{model}_optuna.csv`. **Aşağıdaki adımlar 1. bulgunun (eski K31 sabit tarama) kaydıdır; araçları `eski_dosyalar/` altındadır, kullanılmaz.**

- **Girdi:** `PAKET = "hm-v1-tune"`, `PENCERE = "val"`, `SEED = 42`, `SURE_BUTCESI_DK = 90` (K24).
- **Adımlar (her model için):**
  1. 6 koşu: `VARYANT = "baz"`, 4 varyant, `"baz_tekrar"` (K31). Aynı Kaggle oturumunda `VARYANT` değiştirilip
     Hücre 1-2 yeniden çalıştırılır; her koşu kendi `{varyant}/` klasörüne yazar.
  2. Eşik (K32): `|NDCG@10(baz₁) − NDCG@10(baz₂)|`, en az 0,001. CPU'da deterministik koşan modellerde iki baz
     aynı çıkar; eşik o zaman 0,001'dir.
  3. `delta_vs_base = NDCG@10(varyant) − NDCG@10(baz₁)`; `exceeded = delta > eşik`.
  4. Eşiği aşan varyant varsa: **`hm-v1-ana` (%20), `val`, seed 42/43/44** ile varyant ve baz koşulur (K33);
     3 seed ortalamasında kazanç eşiği aşmıyorsa **baz seçilir**. Birden çok varyant birbirine eşik içinde
     yakınsa en ucuzu seçilir ve gerekçe yazılır.
  5. `tuning/{model}_tuning.csv` (Bölüm 11 sütunları: `variant, seed, best_epoch, ndcg10_val, recall10_val,
     delta_vs_base, threshold, exceeded, validated_3seed, selected`): eski `ayar_tablosu.py`
     (`eski_dosyalar/hm_model/`).
- **Ortak araç durumu (eski):** `eski_dosyalar/hm_model/ayar_tablosu.py`. 6 koşu bitmeden, eşiği aşan varyantın 3 seed
  doğrulaması gelmeden ya da birden çok varyant doğrulanıp `SECIM` verilmeden seçim yapmaz; doğrulanmamış varyant
  seçilemez. ALS ile `hm-v1-tune`'da denendi: baz ve baz_tekrar birebir aynı (CPU, deterministik), eşik 0,001.
- **Kesinleşen kararlar** (AGENTS.md "Ekip kararları"): LightGCN ve LightFM batch 8192 (LightFM Adam); ALS
  `yaş_gün` tanımı; `groups`/`popbias` kova tanımları; LightFM tek ayar bütçesi (hibritte 6 koşu, seçilen ayar id
  kipinde aynen); K33 doğrulama ölçütü `ort3(varyant) − ort3(baz) > eşik`. Değişirse tune tekrar koşulur.
- **Bitti sayılır:** her modelin 20 denemesi, eşik, K33 kararı ve seçilen deneme
  `tuning/{model}_optuna.csv`'de (`selected`).

## Aşama 8: validation 3 seed + çapraz doğrulama + dondurma (29 Kasım - 3 Aralık)

- **Girdi:** `hm-v1-ana`, seçilen ayar (artık `VARYANT` sabit).
- **Adımlar:**
  1. `PENCERE = "val"`, seed 42, 43, 44 (3 koşu). Çıktı dosyaları `_seed{s}` ekli olduğu için aynı klasörde
     birikir.
  2. `PENCERE = "cv1"` ve `"cv2"`: aynı ayarla, baştan eğitim (K34). Seed sayısı tabloya yazılır (takvim
     gecikirse 1 seed'e inilebilir, gecikme listesinde madde 6).
  3. Her pencerenin en iyi epoch'u `results/hm-v1/{model}/{pencere}/{seçilen}/params_seed{s}.json` içinde
     (`best_epoch`).
  4. **3 Aralık dondurma (Kişi 1):** her model için `e = [cv1, cv2, val en iyi epoch'ları]`,
     `sabit_epoch = sorted(e)[(len(e)-1)//2]` (alt medyan, K35) ve `config_hm_v1.json`'a yazılır. Birden çok
     seed varsa **bütün seed'lerin değerleri** `e`'ye girer (3 pencere × 3 seed = 9 değer; LightFM hibritte
     böyle uygulandı, sonuç 5) ve bu dosyaya yazılır. **Bundan sonra kod, ayar, epoch değişmez.**
  5. Sabit epoch dosyası **cv1, cv2 ve val koşuları bittikten sonra** açılır (önce değil).
  6. Test not defteri hazırlanır (`PENCERE = "test"`, `TEST_ONAY = True`, `SABIT_EPOCH = <değer>`), çalıştırılmaz.
- **Ortak araç durumu:** şablon cv1/cv2/val koşularını yapar. **Sabit epoch'u sonuç klasörlerinden okuyup
  dosyaya yazan betik yazılacak.** ALS epoch'suzdur: sabit epoch yok, `SABIT_EPOCH` gerekmez.
- **Bitti sayılır:** 8 modelin 3 pencerede sonucu var, sabit epoch dosyada, test hücreleri hazır.

## Aşama 9: nihai test ve bootstrap (4-7 Aralık)

- **Girdi:** `hm-v1-ana`, `test` penceresi (eğitim = 16 Eylül öncesi, yani train + validation).
- **Adımlar:**
  1. `PENCERE = "test"`, `TEST_ONAY = True`, `SABIT_EPOCH = <dondurulan>`; seed 42, 43, 44. Şablon test kipinde
     epoch arası değerlendirme yapmaz, son epoch'u puanlar (K36). Her seed **bir kez** koşulur.
  2. Referanslar R1-R4 test penceresi için paketin `refs/` klasöründe hazır.
  3. **Bootstrap (K37, Kişi 1):** kullanıcı-küme, eşlenik (aynı yeniden örneklenmiş müşteriler tüm modellere),
     2000 tekrar, %95 yüzdelik, seed 0; model çiftleri ve referanslara karşı fark aralıkları;
     girdi `per_user_metrics_seed*.parquet`.
  4. Sonuca bakıp hiçbir şey değişmez. Veri hatası bulunursa düzeltme tüm modellere uygulanır, test yeniden
     koşulur ve rapora yazılır (K36, K49).
- **Ortak araç durumu:** test kipi şablonda hazır ve testli. **Bootstrap betiği yazılacak.**
- **Bitti sayılır:** 8 model × 3 seed test koşusu puanlandı, manifest alanları eşleşiyor.

## Aşama 10: cold-start (1-10 Aralık, 8-9 ile paralel)

- **Girdi:** kayıtlı `best_seed*.pt/.pkl` ağırlıkları, `item_static`, `item_dyn`.
- **Adımlar:**
  1. **S2 modülü (Kişi 1, K40):** cold ürün vektörü = özellik uzayında en yakın k = 20 **eğitim dönemi sıcak**
     ürününün vektörlerinin softmax ağırlıklı ortalaması (sıcaklık 0,1), normu komşuların ortalama normuna
     eşitlenir. ID'ye bağlı modellere uygulanır: ALS, LightFM id, LightGCN, SASRec, BERT4Rec, SR-GNN. Bu
     modellerdeki `COLD_SKOR = -1e9` S2 vektörüyle değişir; `cold_support = "S2"`.
  2. **Pertürbasyon testi:** hedef penceresi işlemleri değişirse cold vektörleri değişmemeli (R11).
  3. **Gerçek cold (T2, T3):** ek eğitim yok; ağırlıklarla tam havuz tahminleri; K42 üçlüsü
     (`coverage_served`, `served_only`, `all_queries`) ve T2 alt/üst sınırı. `n_cold_targets` < 300 ise
     cv1 + cv2 + val + test havuzlanır (R5).
  4. **S1 (Kişi 2):** Two-Tower, GraphSAGE, LightFM hibrit zaten özellikle puanlar (ek iş yok, yalnızca T2/T3).
  5. **Yapay cold (K43):** Two-Tower, GraphSAGE, LightFM hibrit ve SASRec için eğitim dönemindeki sıcak ürünlerin
     rastgele %3'ünün etkileşimleri silinip ayrı eğitim; `val`'de değerlendirilir.
  6. Zaman kalırsa S3 ve A5.
- **Ortak araç durumu:** **S2 modülü, T2 puanlama adımı ve yapay cold için veri maskesi yazılacak.** Modellerin
  `score_batch`'i S2 vektörlerini alabilecek şekilde küçük bir değişiklik ister (dondurmadan önce arayüz
  belirlenmeli: S2 modülü ürün vektörlerini dışarıdan verir, model kodu değişmez). **Bu arayüz 3 Aralık
  dondurmasından önce kodda olmalı**; yoksa Aşama 10 dondurmadan sonra kod değişikliği ister.
- **Bitti sayılır:** 8 modelin cold desteği tablosu ve T2/T3 sonuçları.

## Aşama 11: birleştirme ve tablolar (8-10 Aralık, Kişi 1)

- **Adımlar:**
  1. Teslim kontrolü: her `results/{model}/{pencere}/` klasöründe K28 dosyaları; tahminler puanlayıcıdan
     geçiyor; manifest alanları (sample_id, window_id, puanlayıcı sha256 …) aynı.
  2. Seed dosyalarının birleştirilmesi (ortalama ± std, K23).
  3. `tum_sonuclar_ortak.md`: Tablo 1 ana sonuçlar; 2 CV; 3 tekrar/yeni ve geçmiş uzunluğu; 4 cold; 5 popülerlik
     yanlılığı; 6 süre/epoch/durma; 7 bootstrap; 8 ayar; 9 tam veri (Aşama 12 sonrası).
  4. Grafikler; sınırlamalar listesi.
- **Ortak araç durumu:** **birleştirme betiği yazılacak.** Gereksinimler:
  - `summary_seed*.csv`'ye güvenmez: her koşunun `predictions_top20_{warm,full}_seed*.parquet` dosyalarını
    paketteki puanlayıcıyla **yeniden puanlar** (K18) ve özetle farkı sıfır değilse durur.
  - Manifest alanları (sample_id, window_id, puanlayıcı sha256 …) bütün modellerde aynı olmalı (K19).
  - **Ayar bütçesi eşitliği (K31, madde 10):** her modelin `hm-v1-tune` klasöründe tam 20 Optuna denemesi
    (`optuna_000`..) ve `tuning/{model}_optuna.csv` var; eksik ya da fazla ise tabloda işaretlenir. Her koşunun
    `config.ayar_yontemi` = `optuna-v1` olmalı; 1. bulgunun koşuları (`eski_dosyalar/`) aynı tabloya konmaz.
  - **Kod sürümü:** `template_sha256` farklı koşuların `groups`/`popbias` tabloları aynı yan tabloya konmaz
    (ana metrikler puanlayıcıdan geldiği için etkilenmez); farklı sürüm varsa yan tablo güncel şablonla yeniden
    üretilir (tahmin dosyalarından, yeniden eğitim gerekmez).
- **Bitti sayılır:** her sayının kaynağı bir sonuç dosyası.

## Aşama 12: tam veri (%100), yalnızca graf modelleri (paket 1-5 Aralık, koşular 8-15 Aralık)

- **Paket:** aynı kod, yalnızca `bucket < 1000` (K53). Aşama 1-5 tekrarlanır (Kaggle, ≈ 29 GB RAM); hash
  karşılaştırması, 30 kontrol, birim testleri `hm-full` için de geçmeli.
- **3 Aralık süre ölçümü:** LightGCN ve GraphSAGE için `hm-full`'da 1 epoch; batch ölçeklemesi gerekirse karar
  `params.json`'a ve rapora yazılır (K52). Kaggle oturumu ≈ 12 sa ile sınırlı.
- **Koşular:** `test` penceresi, dondurulmuş ayar ve sabit epoch, en az seed 42; R1-R4 yeniden hesaplanır.
  Opsiyonel: ALS (CPU), SR-GNN.
- **Çıktı:** `results/{model}/test_full/`, Tablo 9. %20 sonuçlarıyla birleştirilmez (K52, K54).

## Sonrası (belgenin konusu değil, takvim Bölüm 6)

- 10-19 Aralık: açıklama modülü (tam veride eğitilen graf modeli üstünde) ve kullanıcı çalışması.
- 19 Aralık - 1 Ocak: rapor ve sunum. "Neden graf?" üç eksende, sonuca göre yazılır (K54).

## Gecikme olursa atılacaklar (sırayla)

(0) tam veride seed 3 → 1, opsiyonel SR-GNN/ALS tam veri; (1) A5; (2) S3; (3) A6; (4) yapay cold;
(5) A1/A3; (6) CV'de 3 seed → 1 seed.
**Asla atılmaz:** sızıntı denetimi, referanslar, 3 seed'li nihai test, sabit epoch kuralı, puanlayıcı kaba
kuvvet testi.

## Ortak araçlar: özet

| Araç | Aşama | Durum |
|:---|:---|:---|
| Model şablonu (`sablon.py`, K21-K28, test kipi, kod sha256, gerçek cihaz) | 6-9 | hazır, testli |
| Not defteri üretici (`kaggle_pasteable/uret_model_defterleri.py`) | 6-9 | hazır |
| LightGCN, ALS, LightFM | 6-9 | hazır, smoke geçti |
| Optuna ayar + K33 + Aşama 8 + test (`hm_model/optuna_ayar.py`) | 7-9 | hazır, testli |
| Ön işleme raporu (`hm_pipeline/onisleme_raporu.py`) | sunum | hazır |
| Gömülü kopya / sha256 tablosu testi (`unit_tests/test_kod_kopyalari.py`) | 6-9 | hazır |
| Sabit epoch hesaplayıcı (K35) | 8 | yazılacak |
| Bootstrap (K37) | 9 | yazılacak |
| S2 modülü + pertürbasyon testi, T2 puanlama, yapay cold maskesi | 10 | yazılacak |
| Birleştirme / tablolar | 11 | yazılacak |
| `hm-full` paketi | 12 | kod hazır (yalnızca tier eşiği), çalıştırılacak |
