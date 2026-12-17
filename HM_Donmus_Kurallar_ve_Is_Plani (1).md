# H&M Projesi: Donmuş Kurallar ve İş Planı (v1.8)

**Proje:** GraphRec, COMP491 Senior Design Project I
**Veri seti:** H&M Personalized Fashion Recommendations (Hugging Face kopyası: `einrafh/hnm-fashion-recommendations-data`)
**Hazırlanma tarihi:** 18 Kasım 2026
**Değişiklik (v1.1 ve v1.2):** Ana deney %20'dir; sonda **yalnızca graf modelleri (GraphSAGE, LightGCN) tam veride (%100)** eğitilir. K50-K54, Aşama 12, Tablo 9, takvim ve risk (R13) buna göre yazıldı. Geleneksel, dizi ve hibrit modeller %20'de **karşılaştırma** içindir ve "neden graf?" sorusunun kanıtını üretir (K54).
**Değişiklik (v1.3, 26 Kasım 2026):** Kural değiştirilmedi; v1.2'nin açık bıraktığı beş nokta netleştirildi (aşağıdaki tablo; ayrıntı ve gerekçe `DEGISIKLIKLER_v1.3.md`). Yayınlanan `hm-v1-smoke`, `hm-v1-tune`, `hm-v1` paketleri bu açıklamalarla üretildi.

| # | Kural | v1.3 açıklaması |
|:---|:---|:---|
| 1 | K12 | `*_idx` **kod** sütunu üzerinden atanır. Null, kod −1 ve etiketi (büyük-küçük harf duyarsız) "Unknown" ya da "Undefined" olan değerler **0**; kalan kodlar artan sırayla 1, 2, … |
| 2 | K13 | Ürün tipi = `product_type_no`. Tip ortalaması = tipin eğitim olay fiyatlarının ortalaması (satış ağırlıklı); tipte satış yoksa tüm eğitim olaylarının ortalaması. Satılmamış ürünün `price_mean`'i = tip ortalaması; `rel_price = price_mean / tip ortalaması`; `price_last28` boşsa `price_mean`; `first_seen` ve `age_days` satılmamış üründe boş. `n_train` = eğitimdeki olay sayısı. Son N gün = `day_idx ≤ N` (`day_idx = cut − date`). |
| 3 | K13 kapsamı | `item_dyn` ve sıcak havuz paketin kendi örnekleminden hesaplanır. Bölüm 7.2'deki "sıcak havuz ≈ 100 bin" tam veri tahminidir; %20 pakette ≈ 90–93 bin. |
| 4 | K19 | İçerik hash'i: sabit anahtara göre sıralı, sabit sütun sıralı tablonun `polars.write_csv()` çıktısının sha256'sı; `cust_idx` yerine `customer_id`; float'lar 4 ondalığa yuvarlanır. `protocol_hash` ve `pool_policy_hash` `score_predictions_hm.PROTOCOL` tarifiyle; parmak izi = ilk 12 karakter. |
| 5 | K38 | R3 ve R4'te müşterinin geçmiş ürünleri R2 popülerliğine göre sıralanır (eşitlikte `tie_key`); maskeden sonra R4 ilk 2 slotu alır. R2'nin W'si `val`'de seçilir (seçilen W = 14). |

**Değişiklik (v1.8, 17 Aralık 2026; ön kayıt, hiçbir ayar ve test koşulmadan önce):** Ayrıntı ve gerekçe `DEGISIKLIKLER_v1.8.md`. Kod hataları (negatif LOO; graf modellerinde gelecek kenarlar; Optuna devam ve test korumaları) düzeltildi; eski koşuların hepsi geçersiz sayılır, bütün modeller baştan koşulur. **Birincil test haftası 2019-09-18 – 24** (`hm-v1-2019`; pencereler 364 gün geri), 2020 testi ikincil. Graf modellerinde **zamansal graf** (eğitim birimi müşteri-ürün-hafta; hafta k yalnızca H_k'den önce ilk kez kurulan kenarlarla). İstatistik: seed ortalaması esas; K37 aralıkları birincil; Holm yalnızca önceden yazılı onaylayıcı ailede. Yeni klasik modeller FunkSVD ve ItemKNN. Açıklama: atıf c_j = a_j·⟨v_j, v_i⟩, birincil sadakat ölçütü graf silmesi; kullanıcı çalışması LightGCN-dikkat ile, fotoğrafsız metin kartları. Bütçe kuralı (N 20/12/8). Veri, puanlayıcı ve 2020 paketleri aynıdır (`RULES_VERSION = "1.3"`). Kurallar danışmana sorularak değişebilir; her değişiklik tarih ve "test görülmüş müydü" bilgisiyle günlüğe yazılır.

**Değişiklik (v1.7, 17 Aralık 2026):** K56 (c), (d), (f), (g) değişti: **pooled readout'un ağırlıkları öğrenilir** (danışmanın geri bildirimi). `exp(−yaş_gün/τ)` formülü kaldırıldı; ağırlık `softmax(qᵀ tanh(W v_j) + b[yaş_kovası_j])`, W, q, b modelle birlikte öğrenilir (d = 64'te 4168, d = 128'de 16520 parametre). Bütün modellerde (ALS hariç) eğitim havuzu yalnızca tahmin edilen alışverişten önceki günlerden kurulur. τ yalnızca çift tabanlı modellerin örneklemesinde (a) kalır; dizi modellerinde τ yoktur. Veri, puanlayıcı ve paketler değişmez (`RULES_VERSION = "1.3"`). Ayrıntı `DEGISIKLIKLER_v1.7.md`.

**Değişiklik (v1.6, 8 Aralık 2026):** K56 (f) ve (g) değişti: **dizi modelleri (SASRec, BERT4Rec, SR-GNN) de pooled readout kullanır** (K56 c; baz τ 14, ayarda yalnızca τ; mevsim yok). Eğitim pozisyonlarında havuz, tahmin edilen sepetten önceki olaylardan kurulur ve yaş o sepetin gününe göre ölçülür; tahminde tanım değişmez. ALS değişmez. Ayrıntı `DEGISIKLIKLER_v1.6.md`.

**Değişiklik (v1.5, 6 Aralık 2026):** K56 (d) ve (f) değişti: **baz zamanlıdır** (τ 14, mevsim ay, readout havuz) ve **sonuç her zaman zamanlıdır**; ayar alanında yalnızca τ ∈ {7, 14, 28, 56} aranır, mevsim ve readout her zaman açıktır. Zamanın katkısı için ayrı zamansız koşu yapılmaz. Kalan kurallar, veri, puanlayıcı ve paketler değişmez (`RULES_VERSION = "1.3"` kalır). Ayrıntı ve gerekçe `DEGISIKLIKLER_v1.5.md`.

**Değişiklik (v1.4, 4 Aralık 2026):** Zaman bilgisi kuralı ve modellerin zaman sürümleri eklendi (yeni kurallar **K55, K56**; ayrıntı ve gerekçe `DEGISIKLIKLER_v1.4.md`). Mevcut kurallar değişmedi. Veri (K1-K14), puanlayıcı ve paketler değişmez; bu yüzden puanlayıcının `RULES_VERSION = "1.3"` değeri ve paketlerdeki puanlayıcı sha256'sı aynen kalır (K18), v1.3 ile alınmış sonuçlar geçerlidir.

| # | Kural / bölüm | v1.4 değişikliği |
|:---|:---|:---|
| 1 | **K55** (yeni, 2.12) | Modellerin kullanabileceği zaman bilgisi: yalnızca eğitim döneminin tarihleri (`date < cut`, `day_idx`) ve sorgu anının takvim tarihi (`cut`); hedef haftasının ve sonrasının hiçbir işlemi kullanılmaz. K26 ve K27 zaman bilgili modellerde de aynen uygulanır. |
| 2 | **K56** (yeni, 2.12) | **Zaman sürümleri** (LightFM-zaman hibrit + id, MLP-zaman, LightGCN-zaman): ana model aynen + yakın dönem ağırlıklı çift örneklemesi (τ, bütün sürümler) + mevsim terimi (ay × ürün özellikleri; yalnızca ürün özelliği kullanan modeller) + pooled readout (müşteri temsili son satın alımların τ ağırlıklı havuzu; bütün sürümler). Baz zamansızdır; zaman parametreleri ayar alanına "yok" seçeneğiyle girer, zamanın katkısını K32/K33 ölçer. Kalan modeller zamanı baştan kullanır (dizi modelleri sırayla, çift tabanlılar en az τ ile); bileşenler bütün modellerde aynı tanımla uygulanır. |
| 3 | Bölüm 3 | Model notlarına zaman sürümleri eklendi. |
| 4 | Bölüm 5, 7.1, 10 | Kişi 4'ün listesine LightFM-zaman; bitiş listesine zaman sürümleri; sık hatalara madde 13 (zaman özelliğini hedef haftasından hesaplamak). |

**Geçerlilik:** Bu belge **dondurulmuş kurallar belgesidir**. Bir kural değişecekse yeni sürüm numarası verilir ve tüm ekibe duyurulur; kimse kendi başına kuraldan sapmaz.

> Bu belge, "H&M üzerinde ne yapacağız, nasıl yapacağız, ne zaman yapacağız" sorusunun tek cevabıdır. Geçmiş çalışmaların hikâyesi yoktur; yalnızca bundan sonra yapılacaklar vardır. Gerekçeler ayrıca `HM_Egitim_Plani_v1.1.md` dosyasındadır; **iki belge çelişirse bu belge geçerlidir.**

---

## 0. Bu belge nasıl kullanılır (ekip ve AI asistanları için)

1. Herkes önce **Bölüm 1 (durum)** ve **Bölüm 2 (donmuş kurallar)** kısımlarını okur.
2. Sonra kendi **kişi numarasının** görevlerine bakar (**Bölüm 5**), ardından ilgili **aşama** bölümünü (**Bölüm 4**) izler.
3. Bir AI asistanıyla çalışırken bu dosyanın **tamamını** asistana ver ve Bölüm 8'deki talimat şablonunu kullan. Asistan kuralları değiştirmemeli, belirsizlik varsa sormalı.
4. Kurallar **K-numaralıdır** (ör. K7). Bir sorun çıkarsa "K7 ile çelişiyor" diye atıf yap.
5. Kişi numaraları 1, 2, 3, 4'tür. Hangi numaranın kim olduğu ekip içinde belirlenir; bu belge isim içermez.

**Dil ve sözlük (kısa):**

| Terim | Anlamı |
|:---|:---|
| **Olay** | Bir müşterinin bir günde bir ürünü satın alması (aynı gün aynı ürün satırları tek olaya birleştirilir) |
| **Sepet** | Aynı müşterinin aynı günde aldığı ürünler |
| **Kesim (cut)** | Pencerenin başladığı tarih. Eğitim verisi yalnızca kesimden **önceki** olaylardır |
| **Pencere** | `cv1`, `cv2`, `val`, `test`: her biri bir kesim tarihi ve sonraki 7 gün |
| **Hedef** | Müşterinin kesimden sonraki ilk alışveriş gününde aldığı ürünler |
| **Sıcak / cold ürün** | Eğitim döneminde en az bir kez / hiç satın alınmış ürün |
| **Sıcak havuz / tam havuz** | Sıcak ürünler / `articles.csv`'deki tüm 105.542 ürün |
| **Statik / dinamik ürün tablosu** | `articles.csv` kaynaklı zamandan bağımsız tablo / yalnızca eğitim dönemi işlemlerinden hesaplanan tablo |
| **Paket** | Ekibin ortak kullandığı yayınlanmış veri dosyaları (`hm-v1-smoke`, `hm-v1-tune`, `hm-v1`) |

---

## 1. Şu anki durum (18 Kasım 2026)

**Hazır olanlar:**

- Veri seti seçildi (Kaggle/Hugging Face H&M); veri istatistikleri çıkarıldı (`hm_stats.py` çalıştırıldı, çıktısı `hm_stats.txt`).
- Eğitim planı yazıldı (`HM_Egitim_Plani_v1.1.md`), bu belge onun dondurulmuş ve sadeleştirilmiş hâlidir.
- Kararlar verildi: örneklem, pencereler, hedef tanımı, metrikler, cold-start çözümü, model listesi ve ayar tabloları (Bölüm 2 ve 3).
- İş bölümü önerildi (Bölüm 5).

**Henüz yapılmamış olanlar (bu belgenin konusu):** veri hattı, paketler, sızıntı denetimi, puanlayıcı, referanslar, 8 modelin eğitimi, çapraz doğrulama, test, cold deneyleri, sonuç tabloları.

**Açık bir karar:** H&M'e geçişin danışman tarafından onaylanması bekleniyor (Bölüm 9, Risk R1). Onay gelmese de veri hattı genel yazıldığı için işimiz boşa gitmez.

**Veri seti hakkında bilinen sayılar (`hm_stats.txt`'den, doğrulama referansı):**

| Büyüklük | Değer |
|:---|:---|
| İşlem sayısı | 31.788.324 |
| Tarih aralığı | 2018-09-20 → 2020-09-22 |
| Müşteri | 1.371.980 (işlem yapan: 1.362.281) |
| Ürün | 105.542 (satın alınan: 104.547) |
| Aynı gün aynı müşteri-ürün tekrarı | 2.717.844 grup |
| Müşteri başına alım: medyan / ortalama / p99 | 9 / 23,3 / 187 |
| Son 7 gün işlem yapan müşteri | 68.984 (%8,1'i ilk kez görülen) |

---

## 2. Donmuş kurallar

### 2.1 Veri ve örneklem

| # | Kural |
|:---|:---|
| **K1** | Ham veri `einrafh/hnm-fashion-recommendations-data` deposundan, **commit özeti (revision) sabitlenerek** indirilir (`main` kullanılmaz). Dosyalar: `transactions_train.csv`, `customers.csv`, `articles.csv`. Her dosyanın sha256'sı HF'nin gösterdiği özetle karşılaştırılır; uyuşmazsa **dur**. Görseller ilk aşamada indirilmez |
| **K2** | Kullanıcılar müşteri bazında, kimliğe göre örneklenir: `bucket = int(customer_id[:8], 16) % 1000`. **%1:** `bucket < 10` (`hm-v1-smoke`), **%10:** `bucket < 100` (`hm-v1-tune`), **%20:** `bucket < 200` (`hm-v1`, ana deney), **%100:** `bucket < 1000` (`hm-full`, yalnızca Aşama 12, graf modelleri). Alt kümeler iç içedir. Etkinliğe göre seçim yapılmaz |
| **K3** | Etkileşim yalnızca **satın alma**dır. Aynı `(customer_id, article_id, date)` satırları **tek olaya** birleştirilir (adet yok sayılır). Olay tablosunda ayrıca `price` (ortalama) ve `channel` (en küçük `sales_channel_id`) saklanır |
| **K4** | Gün içi gerçek sıra yoktur. Dizi modelleri için gün içi sıra anahtarı: `ord_key = ((article_id × 2654435761) + int(customer_id[:8], 16)) mod 2³²`. `article_id` sırası **kullanılmaz** |
| **K5** | `item_idx`: `articles.csv`'deki **tüm 105.542 ürün** `article_id` artan sırasıyla 0..105.541 numaralanır (cold ürünler de indeks alır). `cust_idx`: örneklem içi sıra numarası |

### 2.2 Zaman pencereleri

Eğitim verisi, pencerenin **kesiminden önceki** tüm olaylardır (`date < cut`). Hedef penceresi `cut ≤ date ≤ end`. **Bir pencerenin dosyası başka pencerenin dosyasından türetilmez; hepsi aynı `events.parquet`'ten, kendi kesimine göre üretilir.**

| Pencere | Kesim (`cut`) | Bitiş (`end`) | Rolü |
|:---|:---|:---|:---|
| `cv1` | 2020-08-26 | 2020-09-01 | Zamansal çapraz doğrulama 1 |
| `cv2` | 2020-09-02 | 2020-09-08 | Zamansal çapraz doğrulama 2 |
| `val` (= cv3) | 2020-09-09 | 2020-09-15 | Ayar ve erken durdurma; CV'nin 3. dilimi |
| `test` | 2020-09-16 | 2020-09-22 | **Nihai ölçüm, yalnızca bir kez.** Eğitim = `train + val` (16 Eylül öncesi) |

| # | Kural |
|:---|:---|
| **K6** | Model seçimi (ayar, epoch, durdurma) yalnızca `val` ve `cv` pencerelerine bakar. **Test pencerelerine ayar sırasında hiçbir koşuda dokunulmaz.** Hiçbir model kodunda `window == "test"` ayar aşamasında çalıştırılmaz |
| **K7** | Her pencerede model **baştan** eğitilir ve **öğrenilen her şey** (sözlük, popülerlik, graf, özellik, ürün istatistiği) yalnızca o pencerenin eğitim döneminden kurulur |

### 2.3 Hedef, görevler ve kapsamlar

**Hedefin tanımı.** Müşteri `u`, pencere `(cut, end)`:

1. `hist(u)`: `date < cut` olan olaylar. Geçmişi boş müşteri hedef kümesine **girmez** (`new_customer` olarak ayrı sayılır).
2. `fut(u)`: `cut ≤ date ≤ end` olan olaylar. Boşsa müşteri hedef kümesinde yoktur.
3. `tdate(u)` = `fut(u)` içindeki **en erken** tarih.
4. Hedef kümesi `T(u)` = `tdate(u)` tarihinde alınan **farklı** ürünler (çok hedefli).

**Bayraklar** (her hedef satırda): `is_repeat` (ürün `hist(u)` içinde var mı), `in_last_basket` (ürün müşterinin son geçmiş günü sepetinde var mı), `is_cold` (ürünün **eğitim döneminde** hiç işlemi yok mu).

| # | Kural |
|:---|:---|
| **K8** | **Görevler:** `next_distinct` (sıralamadan son sepetin ürünleri çıkarılır; ilgili küme `T(u) \ son_sepet(u)`), `new_item` (sıralamadan müşterinin **tüm** geçmiş ürünleri çıkarılır; ilgili küme `T(u) \ hist_items(u)`). İlgili küme boşsa müşteri o görevden çıkar. **Ana görev `next_distinct`**, model seçim ölçütü bu görevin NDCG@10'udur |
| **K9** | **Havuzlar:** sıcak havuz = eğitim döneminde `n_train > 0` ürünler; tam havuz = 105.542 ürün |
| **K10** | **Kapsamlar:** **T1** (sıcak havuz, sıcak hedefler; **ana tablo**), **T2** (cold hedefler; alt sınır = tam havuz, üst sınır = sıcak havuz + pencerede satılan cold ürünler), **T3** (tam havuz, tüm hedefler). Ana tabloda cold hedefler dışarıda tutulur ve ayrıca raporlanır |
| **K11** | Geçmişi olmayan müşteriler (`new_customer`) ana kapsamda yoktur; yalnızca eğitimsiz referanslarla ayrı tabloda raporlanır |

### 2.4 Ürün tablosu (iki parça)

| # | Kural |
|:---|:---|
| **K12** | **`item_static`**: yalnızca `articles.csv`'den, bir kez üretilir, tüm pencereler ve modeller için ortaktır. İşlemlerden türeyen **hiçbir** sütun içermez (ilk görülme tarihi, fiyat, satış sayısı yok). Sütunlar: `item_idx`, `article_id`, ürün tipi, ürün grubu, desen, renk grubu, algılanan renk değeri ve master, departman, dizin, dizin grubu, bölüm, giysi grubu (kodlar), `detail_desc`. Her kategorik sütun için 0'dan başlayan `*_idx`, **0 = bilinmiyor** *(v1.3 açıklaması: `*_idx` kod üzerinden; null, kod −1 ve etiketi Unknown/Undefined olanlar 0; değişiklik özeti madde 1)* |
| **K13** | **`item_dyn_{pencere}`**: her pencere için ayrı, **yalnızca o pencerenin eğitim dönemi işlemlerinden**. Sütunlar: `item_idx`, `n_train`, `first_seen`, `age_days`, `n_last7`, `n_last14`, `n_last28`, `price_mean`, `price_last28`, `rel_price`, `is_warm`. Hiç satılmamış ürünün fiyatı = ürün tipinin **eğitim** ortalaması *(v1.3 açıklaması: ürün tipi = `product_type_no`, satış ağırlıklı tip ortalaması, son N gün = `day_idx ≤ N`, `item_dyn` paketin kendi örnekleminden; değişiklik özeti madde 2-3)* |
| **K14** | Davranışsal ürün istatistiği (popülerlik, ilk görülme, fiyat) **hiçbir zaman tüm veriden hesaplanmaz**. Bu en sık yapılan sızıntı hatasıdır |

### 2.5 Metrikler ve puanlama

| # | Kural |
|:---|:---|
| **K15** | Tüm havuzda sıralama; **örneklenmiş negatif yok**. Metrikler: Recall@5/10/20, NDCG@5/10/20, HitRate@10, MRR@10. **Ana ölçüt NDCG@10.** Tanımlar (çok hedefli, `R` = ilgili küme): `Recall@K = |top-K ∩ R| / |R|`; `HitRate@K = 1[|top-K ∩ R| ≥ 1]`; `NDCG@K` = Σ 1/log2(sıra+2) bölü ideal DCG (`min(|R|,K)` terim); `MRR@K = 1/ilk ilgili sıra` |
| **K16** | **Modeller metrik hesaplamaz.** Her model, her havuz için **top-20 tahmin dosyası** yazar (`predictions_top20_warm.parquet`, `predictions_top20_full.parquet`; sütunlar `cust_idx, task, rank, item_idx, score`). Top-20'yi `topk_helper_hm.py` üretir. Tek istisna: erken durdurma örneği (K22) |
| **K17** | Eşit skorlarda sabit anahtar: `tie_key(item_idx) = (item_idx × 2654435761) mod 2³²`, küçük olan önce. İndeks sırası avantaj sağlamaz |
| **K18** | Metrikleri **tek bağımsız puanlayıcı** (`score_predictions_hm.py`, model kodundan bağımsız) hesaplar. **Sert kurallar** (ihlalde hata): her hedef müşteri tam bir kez ve 20 satır; rank 1-20 eksiksiz; yinelenen öneri yok; havuz dışı kimlik yok; maskelenen ürün (K8) önerilmemiş; manifest eşleşiyor. Puanlayıcı bir kez yazılır, sha256'sı kayıtlıdır; **kimse kendi puanlayıcısını yazmaz** |
| **K19** | **Birleştirme kuralı:** iki sonuç kümesi yalnızca şu 8 alan eşleşirse aynı tabloya girer: `rules_version, data_version, sample_id, window_id, task_id, protocol_hash, target_hash, pool_policy_hash`. Puanlayıcı sha256'sı da aynı olmalıdır. Uyuşmazlıkta puanlayıcı hata verir *(v1.3 açıklaması: hash tarifleri; değişiklik özeti madde 4)* |

### 2.6 Eğitim protokolü (bütün modeller için aynı)

| # | Kural |
|:---|:---|
| **K20** | Mini-batch, her epoch'ta yeniden karıştırma, her adımda **yeni** negatif (BERT4Rec: yeni maske ve negatif). Full-batch yok |
| **K21** | Epoch üst sınırı **200**; erken durdurma: doğrulama `next_distinct` NDCG@10 **10 epoch** iyileşmezse durur; **en iyi epoch ağırlıkları** saklanır. ALS'de epoch yok, iterasyon sayısı ayarda seçilir |
| **K22** | Epoch'lar arasındaki doğrulama, **sabit 5.000 müşterilik örnekle** (sabit tohum, tüm modellerde aynı müşteriler) yapılır; en iyi epoch'tan sonra tam validation kümesi puanlayıcıdan **bir kez** geçer |
| **K23** | Seed'ler: **42, 43, 44**. Nihai sonuçlar 3 seed ortalaması ± std |
| **K24** | Süre bütçesi: seed başına **150 dk**, ayar koşusu başına **90 dk**. Dolarsa en iyi epoch ile sonuç yazılır ve `stopped_by = "time_budget"` işaretlenir |
| **K25** | **Başlangıç kontrolü (epoch 0):** kayıp rastgele referansta olmalı (BPR için ln 2 = 0,693; softmax için ln(havuz)), eğitimsiz modelin Recall'u rastgele düzeyinde olmalı. Değilse işlem **durur** |
| **K26** | **Kesim kontrolü:** model kodunun ilk hücresinde eğitim verisinde `date ≥ cut` olay olmadığı `assert` ile doğrulanır; ayrıca 3.000 rastgele eğitim örneğinin geçmişi düz dilimlemeyle bağımsız doğrulanır |
| **K27** | **Sorgu anı değişmezliği:** her model ailesi için en az bir kez, hedef penceresindeki tüm olayları rastgele ürünlerle değiştirince tahminlerin değişmediği doğrulanır (60 müşteri, küçük yapılandırma) |
| **K28** | Her koşu şunları kaydeder: `params.json` (ayar, seed, en iyi epoch, durma nedeni, süre, kütüphane sürümleri), `run_manifest.json` (K19'un 8 alanı + puanlayıcı sha256), `curve_seed*.csv` (her epoch'ta kayıp ve N@10), `per_user_metrics.parquet`, tahmin dosyaları, `best_seed*.pt` |
| **K29** | Dizi modellerinde (SASRec, BERT4Rec, SR-GNN) kayıp: **popülerlik ağırlıklı sampled softmax**; aday sınıflar = batch'teki hedefler + eğitim sayısının 0,75 kuvvetiyle orantılı örneklenmiş **4096 negatif**; her logit'ten `log(q_j · 4096)` çıkarılır (logQ). Hedef = sonraki gün sepetinden **rastgele ürün** (her epoch yeniden seçilir); kayıp yalnızca **gün sonu pozisyonlarında** |
| **K30** | Gün sepeti içindeki ürünler birbirini hedef olarak görmez (bir sepetin ürünü aynı sepetin başka ürününü tahmin edemez) |

### 2.7 Ayar, çapraz doğrulama ve test

| # | Kural |
|:---|:---|
| **K31** | **Ayar:** her model için **baz + baza göre tek tek değişen 4 varyant** (Bölüm 3 tablosu) + baz ayarın **bir kez daha** tekrarı; **yalnızca seed 42**, yalnızca `val` penceresi, **`hm-v1-tune` (%10)** paketi. Ayar sayısı bütün modellerde eşittir |
| **K32** | **Kazanç eşiği:** baz ayarın iki koşusu arasındaki mutlak NDCG@10 farkı (en az 0,001). Bir varyant ancak baza göre farkı bu eşiği aşarsa "kazandı" sayılır |
| **K33** | Eşiği aşan varyant **`hm-v1` (%20) üzerinde 3 seed ile baza karşı doğrulanır**; kazanç tutmuyorsa **baz ayar seçilir**. Birden çok varyant eşiği aşar ve birbirlerinden eşik içinde farklıysa **en ucuz olan** seçilir (yargı kararı olarak yazılır) ve 3 seed doğrulaması yine yapılır |
| **K34** | **Çapraz doğrulama:** `cv1`, `cv2`, `val` pencerelerinde, **dondurulmuş ayarla**, her pencerede baştan eğitim. Yeniden ayar yapılmaz. Her pencerenin en iyi epoch'u kaydedilir. Kaç seed koşulduğu tabloda açıkça yazılır |
| **K35** | **Sabit epoch kuralı:** nihai testteki epoch sayısı = bir modelin `cv1, cv2, val` en iyi epoch'larının **alt medyanı** (`sorted(e)[(len(e)-1)//2]`). Kural test hücreleri çalıştırılmadan **önce** `config_hm_v1.json`'a yazılır ve değişmez |
| **K36** | **Nihai test:** ayar ve epoch dondurulur; model `train + validation` (16 Eylül öncesi) üstünde **baştan, sabit epoch** ile eğitilir (erken durdurma ve en iyi epoch seçimi **yok**, son epoch ölçülür); test **her seed için tek sefer** ölçülür. Sonuca bakıp ayar/epoch/kod değiştirilmez. Veri hatası bulunursa düzeltme **tüm modellere** uygulanır ve test yeniden koşulur (rapora yazılır) |
| **K37** | **Bootstrap:** kullanıcı-küme, eşlenik (aynı yeniden örneklenmiş müşteri kümesi tüm modellere), 2000 tekrar, yüzdelik %95, seed 0; model çiftleri ve referanslara karşı fark aralığı |

### 2.8 Eğitimsiz referanslar

| # | Kural |
|:---|:---|
| **K38** | Her sonuç tablosunda şu referanslar yer alır: **R1** Popülerlik (eğitim dönemi toplam satış); **R2** son W gün popülerliği (W ∈ {7, 14, 28}, `val`'de seçilir); **R3** geçmiş + popülerlik (önce müşterinin kendi geçmiş ürünleri kendi içinde popülerliğe göre, sonra R2; `next_distinct`'te son sepet çıkarılır); **R4** ilk 2 slot geçmiş, kalan R2. İsteğe bağlı: R5 ItemKNN *(v1.3 açıklaması: R3/R4'te geçmiş ürünler R2 popülerliğine göre sıralanır; değişiklik özeti madde 5)* |

### 2.9 Cold-start (hiç satılmamış ürün)

| # | Kural |
|:---|:---|
| **K39** | **S1 (zorunlu, özellikli modeller):** ürün vektörü özelliklerden üretilir (kimlik kısmı isteğe bağlı eklenir, eğitimde `id_drop` ile rastgele düşürülür). Cold ürün için kimlik kısmı sıfır/"bilinmiyor". Modeller: Two-Tower, GraphSAGE, LightFM hibrit |
| **K40** | **S2 (zorunlu, ID'ye bağlı modeller):** cold ürün vektörü = özellik uzayında en yakın **k = 20 sıcak ürünün** vektörlerinin softmax ağırlıklı ortalaması (sıcaklık 0,1), ardından normu komşuların ortalama normuna eşitlenir. **Komşu havuzu yalnızca eğitim dönemindeki sıcak ürünlerdir** (hedef penceresinde sıcak olmuş ürün komşu olamaz). Modeller: ALS, LightFM id-only, LightGCN, SASRec, BERT4Rec, SR-GNN |
| **K41** | **S3** (öğrenilmiş eşleme: özellik → ID vektörü MLP'si) zaman kalırsa. **S4** (cold slotu politikası) yalnızca demo içindir, metriklere karıştırılmaz |
| **K42** | Skorlanamayan cold hedefler (ID'ye bağlı, S2 uygulanmamış model) sessizce atılmaz: `coverage_served`, `served_only`, `all_queries` üç değeri ayrı verilir; ana tabloda `all_queries` (skorlanamayan = 0) yer alır |
| **K43** | **Yapay cold (pseudo-cold)** deneyi: eğitim dönemindeki sıcak ürünlerin rastgele %3'ünün tüm eğitim etkileşimleri silinir, bu ürünler cold gibi davranır; `val` haftasında değerlendirilir. Yalnızca özellikli modeller + SASRec için |
| **K44** | Katalog varsayımı raporda sınırlama olarak yazılır: "Cold ürün değerlendirmesinde katalog (`articles.csv`) tahmin anından önce bilinen bir tablo olarak varsayılmıştır" |

### 2.10 Dürüstlük kuralları

| # | Kural |
|:---|:---|
| **K45** | `%1` ve `%10` sayıları **ana sonuç değildir**; ana tablolara girmez |
| **K46** | **Ölçülmeyen değer uydurulmaz.** Çalıştırılmamış, tahmin ya da başlangıç ayarı olan her şey bu etiketle işaretlenir |
| **K47** | Ücretli GPU/servis kullanılmaz (Colab ve Kaggle ücretsiz kaynakları, yerel bilgisayar) |
| **K48** | Hiç kimse kendi veri kopyasını üretmez; yalnızca yayınlanmış paketler kullanılır |
| **K49** | Bir sorun bulunursa (ör. hedef tanımında hata) tüm ekibe duyurulur; düzeltme paketi `hm-v1.1` olur ve eski paketle alınmış sonuçlar yeni sonuçlarla **karıştırılmaz** |

### 2.11 Tam veri (%100): graf modelleri

| # | Kural |
|:---|:---|
| **K50** | **İki aşamalı yapı.** (1) **%20 paketinde tüm 8 model** (klasik, dizi, hibrit ve graf) aynı protokolle eğitilir ve karşılaştırılır; bu, "neden graf?" sorusunun karşılaştırma kanıtını üretir. (2) Sonda **graf modelleri tam veri (%100, `hm-full`) üzerinde** aynı kurallarla (K1-K49) yeniden eğitilir ve **aynı test penceresinde** ölçülür. Tam veride eğitilen graf modeli, projenin nihai önerici modelidir (açıklama modülü ve kullanıcı çalışması bunun üstüne kurulur) |
| **K51** | **Tam veride eğitilecek modeller (sabit liste):** **GraphSAGE** ve **LightGCN** (zorunlu). **SR-GNN** (oturum grafı modeli) yalnızca süre kalırsa, **ALS** ise ucuz bir tam veri referansı olarak (CPU) opsiyoneldir. ALS, LightFM, SASRec, BERT4Rec ve Two-Tower tam veride **eğitilmez**; onların rolü %20'deki karşılaştırmadır. Liste bu belgede sabittir, test sonucuna bakılarak değişmez |
| **K52** | **Protokol:** ayar ve sabit epoch sayısı %20'de donmuştur; tam veride **yeniden ayar yok**. Eğitim `train + validation` (16 Eylül öncesi) ile, sabit epoch, erken durdurma yok (K36). **Adım sayısı çok arttığı için** (graf modellerinde her adım tüm grafta yayılım yaptığından süre veriyle doğrusal değil, daha hızlı büyür) batch boyutu tam veriyle orantılı büyütülebilir; bu zorunlu sapma `params.json`'a ve rapora yazılır. Süre yetmezse eğitim yarıda kesilir ve sonuç **"yarım eğitim"** diye işaretlenir (K46). Seed: en az 42; süre elveriyorsa 3 seed. Referanslar R1-R4 tam veride yeniden hesaplanır. Sonuçlar **Tablo 9**'a yazılır; %20 tablolarıyla **birleştirilmez** (K19: `sample_id` farklı) |
| **K53** | **Paket ve denetim:** `hm-full` aynı kodla üretilir (yalnızca K2'deki `bucket` eşiği değişir); Aşama 4'teki hash karşılaştırması, 30 kontrol ve birim testleri **bu paket için de** çalışır. Bellek: polars lazy, parquet; graf modellerinde mini-batch ve parçalı yayılım |
| **K54** | **"Neden graf?" sorusunun cevabı üç eksende, sonuçlara göre yazılır; sonuç önceden iddia edilmez:** (1) **doğruluk** (Tablo 1, 2: graf modelleri geleneksel ve dizi modellerle aynı protokolde); (2) **cold-start** (Tablo 4: GraphSAGE özellik düğümleri sayesinde yeni ürünü tümevarımlı temsil eder); (3) **açıklanabilirlik** (yol tabanlı açıklama, projenin ana hedefi, graf yapısı olmadan üretilemez). Graf modelleri doğrulukta geleneksel veya dizi modellerin gerisinde kalırsa bu **raporda açıkça yazılır** ve graf seçimi (2) ve (3) ile savunulur. Tam veri sonuçları geleneksel modellerin %20 sonuçlarıyla **doğrudan kıyaslanmaz** (farklı veri); kıyas %20'de yapılır |

### 2.12 Zaman bilgisi (v1.4)

| # | Kural |
|:---|:---|
| **K55** | **Modelin kullanabileceği zaman bilgisi:** (1) eğitim döneminin olay tarihleri (`blocks_train.date`, `day_idx = cut − date ≥ 1`) ve bunlardan türeyen her şey (ör. yakın dönem ağırlığı, ay, `item_dyn`'in son N gün sayıları); (2) **sorgu anının takvim tarihi**, yani pencerenin kesimi `cut` ve ondan türeyen hedef haftası tarihi (ör. hedef haftasının ayı). Hedef haftasının ve sonrasının **hiçbir işlemi** (satış, popülerlik, fiyat, hedef) zaman özelliği olarak kullanılmaz. Takvim tarihi her pencerede kendi `cut`'ından alınır; test penceresinde de aynıdır. K14, K26 ve K27 zaman bilgili modellerde aynen uygulanır: K27 testinde hedef haftası bozulunca tahminler değişmemelidir |
| **K56** | **Zaman sürümleri (LightFM-zaman hibrit + id, MLP-zaman, LightGCN-zaman; ALS zaten zamanlıdır):** ana model dosyası aynen kullanılır, üstüne üç zaman bileşeni eklenir. (a) **Yakın dönem ağırlığı (bütün sürümler):** her epoch'ta tekil (müşteri, ürün) çiftleri `w = exp(−yaş_gün / τ)` ile orantılı olasılıkla, yerine koyarak örneklenir (epoch boyu = çift sayısı; K20'nin karıştırmasının ağırlıklı biçimi); `yaş_gün` = çiftin eğitimdeki son alışverişinden kesime gün (ALS ile aynı tanım); `τ = yok` ise düz karıştırma. Kayıp, ürün temsili, negatif örnekleme ve graf değişmez. (b) **Mevsim (yalnızca ürün özelliği kullanan modeller: LightFM hibrit, MLP):** skora `<A[ay], ürünün özellik gömmelerinin toplamı> + Σ_k B_k[ay, özellik_k]` eklenir (12 ay); eğitim birimi tekil (müşteri, ürün, ay) üçlüsüdür (aynı ürün farklı aylarda alındıysa her ay ayrı birim; τ ağırlığı o aydaki son alışverişe göre), tahminde ay = **hedef haftasının ortası (`cut + 3 gün`)**; A ve B_k L2 düzenlileştirmesine girer. Özelliği olmayan modellerde (LightGCN, LightFM id) mevsim tanımsızdır; LightFM id hibritin seçiminden τ'yu ve readout'u alır, mevsim'i yok sayar. (c) **Pooled readout (v1.7: ağırlıklar öğrenilir; ALS dışındaki bütün modeller):** müşterinin son **50** tekil ürününün vektörleri `v_j` tek vektörde toplanır: `a = softmax(qᵀ tanh(W v_j) + b[yaş_kovası_j])`, havuz = `Σ a_j v_j`. W (d×d), q (d) ve b (8 yaş kovası: 1-7, 8-14, 15-28, 29-56, 57-112, 113-224, 225-364, 365+ gün) modelle birlikte aynı kayıptan öğrenilir; b sıfırdan başlar. Formül (`exp(−yaş_gün/τ)`) kullanılmaz. Müşteri temsili: LightFM ve MLP'de kimlik gömmesi + havuz; LightGCN ve GraphSAGE'de graf temsili + son katman ürün vektörlerinin havuzu (kenarlar eşit ağırlıklı; LightGCN'de katman birleştirme ağırlıkları da öğrenilir); Two-Tower'da kullanıcı kulesinin girdisi; dizi modellerinde kodlayıcı çıktısı + havuz. Puanlanan ürün havuzdan **çıkarılır** (eğitimde pozitif ürün, tahminde aday; kalan ağırlıklar yeniden normalize edilir); havuz boşsa havuz vektörü 0'dır. Havuzun içeriği (g)'deki sorgu anına göre kurulur. Geçmiş yalnızca `date < cut` olaylarıdır (K55). (d) **Ayar (v1.5):** **baz zamanlıdır**: τ = 14, mevsim = ay (ürün özelliği kullanan modellerde), readout = öğrenilen (v1.7); **sonuç her zaman zamanlıdır**. Modelin ayar alanına yalnızca τ ∈ {7, 14, 28, 56} eklenir; mevsim ve readout her zaman açıktır, ayarda kapatılmaz. Deneme 0-1 (K32 eşiği) ve K33'ün geri dönüşü bu zamanlı bazdır. Bileşenler kapalıyken sürüm ana modelle aynı seed'le **birebir aynı** eğitilir; bu yalnızca kodun birim testidir, koşu değildir. Zamanın katkısı için ayrı zamansız koşu yapılmaz: karşılaştırma tabanı ana modellerin mevcut zamansız sonuçlarıdır; GraphSAGE ve Two-Tower'da zamanın katkısı raporlanmaz. (e) **Raporlama:** sürümler ayrı satırda raporlanır ("LightFM-zaman" vb.); seçilen τ, mevsim ve readout yazılır. Bölüm 3'teki 8 modelin sayısını değiştirmez. Zaman sürümleri ALS, LightFM ve MLP'nin ilk test sonuçları görüldükten sonra tanımlandı; sonuç belgelerinde açıkça yazılır (K46). (f) **Kalan modeller (SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower):** zaman bilgisini baştan kullanır, ayrı "zaman sürümü" yoktur. Dizi modelleri (SASRec, BERT4Rec, SR-GNN) alışveriş sırasıyla (K29-K30) ve (c) pooled readout ile zamanlıdır: müşteri temsili = kodlayıcının çıktısı + havuz; τ ve mevsim yoktur (v1.7); çift tabanlı modeller (GraphSAGE, Two-Tower) ürün özelliği ve müşteri geçmişi kullandıkları için (a), (b) ve (c)'nin üçünü de kullanır. Baz ve ayar (d) ile aynıdır (v1.5): baz Bölüm 3'ün bazı + τ 14, mevsim ay, öğrenilen readout; ayarda yalnızca τ. Two-Tower'da kullanıcı geçmişi K56 (c) havuzu + geçmiş uzunluğudur ve Bölüm 3'ün γ ağırlığı kullanılmaz: γ ve iki γ varyantı ayar alanında yoktur. (g) **Tek tanım:** zaman bileşenleri bütün modellerde aynı tanımla uygulanır: aynı `yaş_gün` (çiftin eğitimdeki son alışverişinden kesime gün), aynı τ kümesi, aynı mevsim birimi ve tahmin ayı (`cut + 3 gün`), aynı havuz boyu (50), aynı öğrenilen readout ve yaş kovaları, puanlanan ürünün havuzdan çıkarılması. Tahminde sorgu anı kesimdir. Eğitimde (v1.7, bütün modeller) bir eğitim örneğinin sorgu anı tahmin edilen alışverişin günüdür (çift tabanlılarda birimin alışveriş günü; SASRec ve SR-GNN'de sonraki alışveriş günü, BERT4Rec'te maskelenen sepet): havuz yalnızca o günden önceki olaylardan kurulur ve yaş o güne göre ölçülür; sonraki olaylar havuza girmez. Modele özgü olan yalnızca bileşenin skora nasıl girdiğidir; böylece modeller arasındaki fark zaman tanımından değil modelden gelir |

---

## 3. Modeller ve ayar tabloları

8 model + referanslar. Her modelde **5 yapılandırma** (baz + 4 varyant) taranır (K31). Dizi modelleri için taban yapılandırma: d128, dropout 0,2, AdamW lr 1e-3, wd 0,01, batch 128, gradyan kırpma 5 (SR-GNN: Adam lr 1e-3, wd 1e-5, batch 256).

| # | Model | Aile | Girdi | Özellik | Cold | Baz yapılandırma | 4 varyant |
|:---|:---|:---|:---|:---|:---|:---|:---|
| 1 | ALS | Klasik | Tekil (müşteri, ürün) çifti | id-only + yakın geçmiş ağırlığı | S2 | f128, reg 0,1, α 10, 3 iterasyon, τ 28 gün | τ 14; τ yok; f256; α 40 |
| 2 | LightFM-tarzı | Klasik | Müşteri, ürün | id-only **ve** hibrit | hibrit: S1, id-only: S2 | d64, lr 2e-3, L2 1e-4, id_drop 0,2 | d128; lr 5e-3; id_drop 0,5; L2 1e-5 |
| 3 | SASRec | Dizi | Son 50 olay (gün sepetli) | id-only | S2 | d128, 2 katman, 2 kafa, dropout 0,2, sampled softmax | d64; 3 katman; dropout 0,1; tam softmax |
| 4 | BERT4Rec | Dizi | Son 50 olay | id-only | S2 | d128, 2 katman, p_mask 0,3, p_last 0,5, dropout 0,2, sampled softmax | p_mask 0,2; d64; 3 katman; dropout 0,1 |
| 5 | SR-GNN | Dizi/graf | Son **20** olayın grafı | id-only | S2 | d128, 1 GGNN adımı, sampled softmax | 2 adım; d64; lr 2e-3; son 50 olay |
| 6 | LightGCN | Graf | Müşteri-ürün grafı | id-only | S2 | d64, 2 katman, BPR, lr 1e-3, L2 1e-4 | 3 katman; d128; lr 3e-3; L2 1e-3 |
| 7 | GraphSAGE | Graf (heterojen) | Müşteri-ürün-**özellik** grafı | özellikli (id_drop) | **S1** (graf yoluyla) | d64, 2 katman, id_drop 0,2, BPR | id_drop 0,5; reg 1e-3; d128; 1 katman |
| 8 | Two-Tower | Hibrit | Son 20 olay (yakın geçmiş ağırlıklı) | özellikli ürün kulesi | **S1** | d64, τ 0,1, γ 0,85, id_drop 0,2, sampled softmax + logQ | τ 0,05; d128; γ 0,95; γ 0,7 |

**Model notları (kısa):**

- **ALS:** güven ağırlığı `1 + α·w`, `w = exp(−yaş_gün/τ)`. CPU'da koşar.
- **LightFM hibrit:** ürün vektörü = kimlik + ürün tipi + departman + bölüm + renk + desen gömmelerinin toplamı. Cold ürünü doğal olarak özelliklerle temsil eder.
- **Zaman sürümleri (K56):** LightFM (hibrit + id), MLP ve LightGCN bu tablodaki bazla aynı model + yakın dönem ağırlıklı çift örneklemesi (τ); ürün özelliği kullananlarda (LightFM hibrit, MLP) ay × ürün özellikleri mevsim terimi (ör. kışın örgü kazak); bütün sürümlerde pooled readout (müşteri temsili son satın alımların havuzu, ağırlıklar öğrenilir; v1.7). Baz zamanlıdır (v1.5: τ 14, mevsim ay, readout havuz); ayarda yalnızca τ aranır, sonuç her zaman zamanlıdır. Kalan modeller (SASRec, BERT4Rec, SR-GNN, GraphSAGE, Two-Tower) zamanı baştan, aynı tanımla kullanır (K56 f-g); v1.6'dan beri dizi modellerinde de pooled readout vardır; v1.7'den beri bütün modellerde ağırlıkları öğrenilir. Gerekçe: zaman ağırlıklı ALS'nin zamansız modellerden belirgin iyi çıkması (ilk tur).
- **SASRec:** dizi = gün sepetlerine göre sıralı ürünler (sepet içi sıra `ord_key`), son 50 olay.
- **BERT4Rec:** her adımda yeni maske; **hedef pozisyon maskelenince girdide aynı ürünün sonraki tüm tekrarları da maskelenir**; dizinin son sepeti `p_last = 0,5` olasılıkla tamamen maskelenir.
- **SR-GNN:** oturum yoktur; "oturum grafı" = müşterinin son 20 olayından kurulan yönlü graf. Yavaş modeldir: karışık hassasiyet ve süre bütçesi (K24).
- **LightGCN:** müşteri + ürün düğümleri, tekil çiftler kenar. Cold ürünler **izole düğümdür**, S2 ile vektör alır.
- **GraphSAGE:** düğümler müşteri, ürün, özellik (ürün tipi, departman, renk grubu, desen, bölüm, giysi grubu); kenarlar müşteri-ürün (**yalnızca eğitim dönemi**) ve ürün-özellik (`item_static`). Cold ürün özellik kenarlarıyla temsil alır.
- **Two-Tower:** ürün kulesi = özellikler + fiyat bandı + göreli fiyat + (opsiyonel) kimlik; kullanıcı kulesi = son 20 olay aynı ürün kulesinden geçer, yakın geçmiş ağırlıklı ortalama + geçmiş uzunluğu. **İki sürüm:** `feat+id` ve `feat-only` (ikincisi ayar bütçesine dahil değildir, ablation).

**Opsiyonel ablation'lar (sırasıyla, zaman kalırsa):** A1 son 12 ay vs tüm geçmiş (Two-Tower, SASRec); A2 Two-Tower `feat-only` vs `feat+id`; A3 müşteri özellikleri (yaş, üyelik) açık/kapalı; A4 karışık/tek bölümlü müşteri kırılımı (analiz); A5 görsel gömme (CLIP) ile S1/S2; A6 `week_window` görevi (MAP@12); A7 ALS/LightFM `hist` ve `userid` varyantları.

---
## 4. Aşamalar: ne yapılır, nasıl yapılır, ne zaman bitti sayılır

Her aşamanın şu başlıkları vardır: **Sorumlu**, **Ortam**, **Girdi**, **Adımlar**, **Çıktı**, **Bitti sayılır**. Bir aşama "bitti sayılmadan" ona bağlı aşama başlamaz (paralel yürüyebilenler belirtilmiştir).

### Aşama 0: Onay ve hazırlık (18-20 Kasım)

- **Sorumlu:** hepsi. **Ortam:** yok.
- **Adımlar:**
  1. Herkes bu belgeyi okur, itirazlarını K-numarasıyla yazar. İtiraz yoksa belge dondurulmuş sayılır.
  2. Her kişi Kaggle hesabında GPU kotasını (T4) ve bir test not defterini çalıştırdığını doğrular. Colab erişimi kontrol edilir.
  3. Ortak klasör ve ortak durum tablosu açılır (Bölüm 6.2).
  4. Kişi 1 `config_hm_v1.json` iskeletini açar (kurallar, pencere tarihleri, sürüm numaraları).
- **Çıktı:** onaylı belge, açık hesaplar, boş durum tablosu.
- **Bitti sayılır:** 4 kişi de "okudum, itirazım yok" yazdı ve GPU'su çalışıyor.

### Aşama 1: Ham veri, örneklem, ürün ve müşteri tabloları (19-21 Kasım)

- **Sorumlu:** Kişi 1. **Ortam:** Colab (Hugging Face indirmesi orada çalışıyor). **Girdi:** HF veri seti.
- **Adımlar:**
  1. K1'e göre indir (revision sabit), sha256'ları HF özetleriyle karşılaştır, dosya boyutlarını ve satır sayılarını `config_hm_v1.json`'a yaz.
  2. Sayıları Bölüm 1'deki referansla karşılaştır (31.788.324 işlem, 1.371.980 müşteri, 105.542 ürün, tarih aralığı). Uyuşmazsa **dur**.
  3. `item_index.parquet` ve `item_static.parquet` üret (K5, K12): `articles.csv`'den, işlem tablosuna hiç bakmadan. Kategorik sütunlara `*_idx` (0 = bilinmiyor) ver.
  4. `cust_static.parquet` üret (opsiyonel müşteri özellikleri: yaş + `age_missing` bayrağı, üyelik durumu; `postal_code`, `FN`, `Active` **kullanılmaz**).
  5. K2'ye göre müşteri örneklemini çıkar (%1, %10, %20; iç içelik kontrolü). Örneklem oranı 0,2 ± 0,005 olmalı; cinsiyet/yaş/üyelik dağılımını tam veriyle karşılaştıran `sample_vs_full.csv` yaz.
- **Çıktı:** `item_index`, `item_static`, `cust_static`, örneklenmiş ham işlem tabloları, `sample_vs_full.csv`.
- **Bitti sayılır:** sayılar referansla uyuşuyor; `item_static` 105.542 satır, `item_idx` tekil ve 0..105.541; `item_static`'te işlemden türemiş sütun yok.

### Aşama 2: Olay tablosu, pencereler, hedefler (19-21 Kasım)

- **Sorumlu:** Kişi 1. **Ortam:** Colab. **Girdi:** Aşama 1 çıktıları.
- **Adımlar:**
  1. Olay tablosunu üret (K3, K4): `(customer_id, article_id, date)` birleştirme, `price`, `channel`, `ord_key`, `cust_idx`, `item_idx`. `events_stats.txt` yaz: olay sayısı, birleştirmeyle kaybolan satır oranı, **gerçek tekrar alım oranı** (aynı müşteri-ürün çiftinin farklı günlerde tekrarı), müşteri başına olay medyanı.
  2. Her pencere için (`cv1, cv2, val, test`; K6, K7): `blocks_train` (`date < cut`; `test` için train + val), `item_dyn` (K13), `targets` (Bölüm 2.3'teki tanım, bayraklar `is_repeat`, `in_last_basket`, `is_cold`).
  3. Her pencere için istatistik yaz: hedef müşteri sayısı, toplam hedef ürün sayısı, `is_repeat` ve `is_cold` oranları, **`n_cold_targets`**, `new_customer` sayısı, havuz boyutları. `n_cold_targets` 300'den azsa T2 için pencereleri havuzlama kararı verilir (Bölüm 9, R5).
  4. Her hedef dosyası için 12 karakterlik sha256 parmak izi `config_hm_v1.json`'a yazılır.
- **Çıktı:** `events.parquet`, pencere başına `blocks_train`, `targets`, `item_dyn`, istatistik dosyaları, parmak izleri.
- **Bitti sayılır:** beklenen büyüklüklerden (Bölüm 7.2) %5'ten fazla sapma yok ya da sapma açıklandı; dosyalar şemaya (Bölüm 11) uygun.

### Aşama 3: Puanlayıcı, top-20 yardımcısı ve referanslar (19-22 Kasım)

- **Sorumlu:** Kişi 1. **Ortam:** Colab/yerel. **Girdi:** Aşama 2 hedefleri.
- **Adımlar:**
  1. `rec_eval_hm.py` (metrik fonksiyonları, K15), `topk_helper_hm.py` (top-20 üretimi, `tie_key` K17) ve `score_predictions_hm.py` (K18 sert kurallar + K19 manifest karşılaştırması) yazılır.
  2. **Kaba kuvvet testi:** puanlayıcının hızlı uygulaması ile saf Python/NumPy uygulaması 5.000 rastgele müşteride 1e-12 hassasiyetle aynı olmalı.
  3. Sabit skor veren model, rastgele skor veren model ve "gelecek hedeflerini bilen" sahte model puanlanır; sonuçlar beklenen düzeyde olmalı (sahte model çok yüksek çıkmalı ve denetimde alarm vermeli).
  4. R1-R4 referansları (K38) her pencere için hesaplanır; R2'nin W değeri `val`'de seçilir; `refs_{pencere}.csv` yazılır.
  5. Müşteri soğuk başlangıcı raporu: `new_customer` grubu için R1/R2 skoru ayrı tabloya.
- **Çıktı:** üç kod dosyası, `refs_*.csv`, puanlayıcı sha256'sı `config_hm_v1.json`'da.
- **Bitti sayılır:** kaba kuvvet testi geçti; puanlayıcı sert kural testlerinde (eksik satır, yinelenen öneri, havuz dışı kimlik, maskeli ürün, manifest uyuşmazlığı) **hata veriyor**.

### Aşama 4: Bağımsız uygulama, sızıntı denetimi, birim testleri (20-25 Kasım)

- **Sorumlu:** Kişi 3 (veriyi hazırlayan kişiden farklı biri). **Ortam:** Colab. **Girdi:** Bölüm 2 (yazılı kurallar), Aşama 1-3 çıktıları.
- **Adımlar:**
  1. **İkinci bağımsız veri hattı uygulaması:** Kişi 3, Kişi 1'in kodunu görmeden, yalnızca bu belgeden örneklem, olay tablosu, pencereler, hedefler, `item_static`, `item_dyn` ve sıcak havuzu yeniden üretir.
  2. **Hash karşılaştırması:** `sample_hash`, `events_hash`, `blocks_hash` (her pencere), `target_hash`, `item_static_hash`, `item_dyn_hash`, `pool_hash`, `protocol_hash` iki uygulamada **sıfır uyuşmazlıkla** eşleşmeli. Satır ve sütun sırası sabitlenir (`cust_idx, item_idx, date`). Uyuşmazlık, kuralın belirsiz yazıldığının bulgusudur: belge netleştirilir, iki kod düzeltilir, hash'ler yeniden karşılaştırılır.
  3. **30 kontrollük sızıntı denetimi** (aşağıda), yayınlanan dosyalar üzerinden tüm müşteriler için.
  4. **Enjeksiyon testi:** denetime kasıtlı olarak en az 10 farklı hata enjekte edilir (hedef günü kayması, geçmişe hedef satırı sızdırma, `item_dyn`'e test haftası satırı, yinelenen satır, sıralama bozma vb.); denetimin **hepsini yakaladığı** kayda geçer.
  5. **Birim testleri** (`unit_tests/`): örneklem kuralı (iç içelik), aynı-gün birleştirme, `ord_key` determinizmi, pencere filtreleri, hedef günü seçimi, bayraklar (elle kurulmuş 10+ minik vaka), `item_dyn` (yalnızca eğitim dönemi, fiyat yedek kuralı), metrikler (elle hesap, `|R|=0` ve `|R|>K` vakaları), `tie_key` ve 20. sıradaki eşitlik, puanlayıcı sert kuralları, hash fonksiyonları, S2 komşu havuzu (yalnızca eğitim sıcak ürünleri).
- **30 kontrol:**

| Grup | Kontroller |
|:---|:---|
| **A. Pencere ve zaman (1-6)** | 1. `cv1_cut < cv2_cut < val_cut < test_cut < veri_sonu`. 2. Her `blocks_train_{p}`'de en geç olay `< cut_p`. 3. `blocks_train_cv1 ⊂ cv2 ⊂ val ⊂ test`. 4. Hedef tarihi `cut ≤ tdate ≤ end`. 5. Hedef günü, müşterinin geçmişindeki tüm günlerden sonra. 6. Müşteri başına tek hedef günü ve bu gün penceredeki en erken alışveriş günü |
| **B. Olay tablosu (7-11)** | 7. `(customer, article, date)` tekil. 8. Veri aralığı dışında tarih yok (`≤ 2020-09-22`). 9. Örneklem kuralı yeniden hesaplanınca aynı müşteri kümesi. 10. %1 ⊂ %10 ⊂ %20. 11. Aynı müşteri kümesi tüm pencerelerde |
| **C. Hedef ve bayraklar (12-18)** | 12. `is_repeat` bağımsız hesapla tutarlı. 13. `is_cold` = `item_dyn.n_train == 0`. 14. **Kritik:** `new_item` hedef çiftleri `blocks_train`'de yok. 15. `in_last_basket` doğru. 16. Hedef müşterinin geçmişi var. 17. Hedef kümesi ilk gün sepetiyle birebir aynı ve `target_hash` iki uygulamada eşleşiyor. 18. Parmak izleri `config`'teki değerlerle aynı |
| **D. Ürün tablosu (19-25)** | 19. `item_static` yalnızca `articles.csv` sütunlarını içeriyor. 20. 105.542 satır, `item_idx` tekil. 21. `item_dyn.n_train` bağımsız yeniden sayımla aynı, `item_dyn_hash` eşleşiyor. 22. `first_seen < cut`. 23. **Pertürbasyon testi:** hedef penceresi işlemlerini rastgele ürünlerle değiştir, `item_dyn` yeniden üret, çıktı **aynı** olmalı. 24. Hiç satılmamış ürünlerin fiyatı ürün tipinin eğitim ortalaması. 25. Sıcak havuz = `n_train > 0`, tam havuz = 105.542 |
| **E. Puanlama ve enjeksiyon (26-30)** | 26. `tie_key` birim testi, 20. sıradaki eşitliklerde 0 uyuşmazlık. 27. Puanlayıcı kaba kuvvet eşitliği (5.000 müşteri). 28. Rastgele model rastgele düzeyinde. 29. Geleceği bilen sahte model denetimde fark ediliyor. 30. Enjeksiyon testi: en az 10 hata, hepsi yakalandı |

- **Çıktı:** `sizinti_denetimi_hm.py` ve çıktısı, `unit_tests/`, hash karşılaştırma raporu.
- **Bitti sayılır:** 30 kontrolün **hepsi** geçti, hash'ler sıfır uyuşmazlık, birim testleri hepsi geçti. **Tek bir kontrol bile geçmezse paket yayınlanmaz.**

### Aşama 5: Paket yayını (smoke 22 Kasım; tune ve ana paket 25 Kasım)

- **Sorumlu:** Kişi 1 (yayın), Kişi 3 (onay). **Ortam:** Kaggle Dataset.
- **Adımlar:**
  1. Paketler yayınlanır: **`hm-v1-smoke`** (%1), **`hm-v1-tune`** (%10), **`hm-v1`** (%20); özel veri seti, 4 kişi katkıcı. Dört hesap aynı paketi bağlar.
  2. Her paket Bölüm 11'deki düzende, `config_hm_v1.json`, `README.md`, puanlayıcı ve yardımcı kodlarla birlikte yüklenir.
  3. Yayın sonrası her paket için `shasum -c` ile dosya özetleri doğrulanır.
  4. Ekibe duyuru yapılır: paket adı, sürüm, parmak izleri, ne değişti.
- **Çıktı:** üç Kaggle Dataset.
- **Bitti sayılır:** Aşama 4 "bitti sayılır" koşulu sağlandı; her üye paketi kendi not defterinde bağlayıp okuyabiliyor.
- **Kural:** Sonradan düzeltme `hm-v1.1` olur (K49); herkes duyurulur.

### Aşama 6: Model duman testi, %1 (22-24 Kasım)

- **Sorumlu:** her model sahibi. **Ortam:** Kaggle/Colab/yerel. **Girdi:** `hm-v1-smoke`.
- **Adımlar:**
  1. Her model **iki hücrelik** not defteri olarak yazılır: **Hücre 1** = veri yükleme, kesim kontrolleri (K26), model ve eğitim fonksiyonu; **Hücre 2** = eğitim, tahmin dosyalarının yazılması, kayıtlar. Pencere tek satırda seçilir: `FOLD = "val"` (`"cv1"`, `"cv2"`, `"test"`).
  2. Model, tahminleri `topk_helper_hm.py` ile üretip tahmin dosyalarına yazar; metrikler **yalnızca puanlayıcıdan** gelir.
  3. Aşağıdaki **duman testi kontrol listesi** geçer. Bu aşamadaki sayılar **yorumlanmaz** (K45).
- **Duman testi kontrol listesi:**
  - [ ] Kesim kontrolü (`date < cut`) `assert`'i var ve geçiyor (K26).
  - [ ] 3.000 örneğin geçmişi düz dilimleme ile bağımsız doğrulandı.
  - [ ] Epoch 0: kayıp rastgele referansta; eğitimsiz modelin Recall'u rastgele düzeyinde (K25).
  - [ ] Gün sepeti içi ürünler birbirini hedef olarak görmüyor (K30); dizi modellerinde kayıp yalnızca gün sonu pozisyonlarında.
  - [ ] Eğitim kaybı düşüyor; doğrulama N@10 izleniyor.
  - [ ] Erken durdurma çalışıyor (sabır 10); en iyi epoch ağırlıkları kayıtlı; `stopped_by` yazılıyor.
  - [ ] Tahmin dosyaları puanlayıcıdan **hatasız** geçiyor.
  - [ ] `per_user_metrics.parquet` özetle uyumlu.
  - [ ] Kırılımlar (geçmiş uzunluğu, tekrar/yeni) ve popülerlik yanlılığı (kapsama@10, ilk-100 pay, 5 kovalı pay) yazıldı.
  - [ ] Referanslar R1-R4 aynı çıktı biçimiyle tabloda.
  - [ ] Cold desteği (doğal / S1 / S2 / yok) `params.json`'da.
  - [ ] Sorgu anı değişmezliği testi (K27) bu model ailesi için en az bir kez geçti.
  - [ ] `run_manifest.json` 8 birleşme alanını ve puanlayıcı sha256'sını içeriyor.
  - [ ] Sonuç dosyaları klasör düzeninde (Bölüm 11).
- **Çıktı:** çalışan iki hücrelik not defteri + dolu `results/{model}/val/` klasörü (%1).
- **Bitti sayılır:** kontrol listesinin hepsi işaretli.

### Aşama 7: Ayar taraması, %10 alt küme (25-29 Kasım)

- **Sorumlu:** her model sahibi. **Girdi:** `hm-v1-tune`, `val` penceresi.
- **Adımlar:**
  1. Bölüm 3'teki **baz + 4 varyant**, **yalnızca seed 42** (K31). Baz ayarı **bir kez daha** koşarak eşik belirle (K32: iki koşunun mutlak farkı, en az 0,001).
  2. Seçim ölçütü `val` `next_distinct` NDCG@10. Test pencerelerine dokunulmaz.
  3. Eşiği aşan varyant için **`hm-v1` (%20) üzerinde 3 seed koşusu** yap, baza karşı karşılaştır (K33). Tutmayan kazanç reddedilir (baz seçilir). Birden çok varyant eşiği aşıp birbirine eşitse en ucuz olan seçilir, yargı kararı olarak yazılır, yine 3 seed doğrulaması yapılır.
  4. Her model için `tuning/{model}_tuning.csv` doldurulur (Bölüm 11).
- **Çıktı:** her model için **seçilmiş ayar**, ayar tablosu, doğrulama koşuları.
- **Bitti sayılır:** her modelin 5 yapılandırması (+ baz tekrarı) koşulmuş, eşik yazılmış, seçilen ayar `config_hm_v1.json`'a işlenmiş.

### Aşama 8: Validation 3 seed + çapraz doğrulama + dondurma (29 Kasım - 3 Aralık)

- **Sorumlu:** her model sahibi (dondurma: Kişi 1). **Girdi:** `hm-v1`, seçilen ayar.
- **Adımlar:**
  1. Seçilen ayarla `val` penceresinde **3 seed** (42, 43, 44) koş; ana validation sonuçları.
  2. **`cv1` ve `cv2`** pencerelerinde dondurulmuş ayarla baştan eğit (K34); her pencerenin en iyi epoch'unu kaydet. Kaç seed koşulduğunu tabloda yaz.
  3. **3 Aralık dondurma:** Kişi 1, her modelin `cv1, cv2, val` en iyi epoch'larından **alt medyanı** hesaplar (K35) ve `config_hm_v1.json`'a yazar. **Bu andan sonra ayar, epoch ve kod değişmez.**
  4. Test not defterleri hazırlanır ama **çalıştırılmaz**.
- **Çıktı:** her model için `val`, `cv1`, `cv2` sonuç klasörleri; sabit epoch sayıları.
- **Bitti sayılır:** 8 modelin üç pencerede sonuçları var, sabit epoch kuralı dosyaya yazıldı, test hücreleri hazır.

### Aşama 9: Nihai test ve bootstrap (4-7 Aralık)

- **Sorumlu:** her model sahibi (bootstrap: Kişi 1). **Girdi:** `hm-v1` `test` penceresi.
- **Adımlar:**
  1. Her model, `train + validation` (16 Eylül öncesi) üstünde **baştan, sabit epoch** ile eğitilir (K36); son epoch ölçülür; 3 seed; her seed için **tek sefer** test.
  2. Referanslar R1-R4 test penceresi için hesaplanır.
  3. Her koşu `per_user_metrics.parquet` ve tahmin dosyalarını yazar; puanlayıcıdan geçer.
  4. **Eşlenik bootstrap** (K37): model çiftleri ve referanslara karşı fark aralıkları.
  5. Sonuca bakıp **hiçbir şey değiştirilmez**. Hata bulunursa K36'daki kural işler.
- **Çıktı:** her model için `results/{model}/test/`, bootstrap tabloları.
- **Bitti sayılır:** 8 model x 3 seed test koşusu ve referanslar puanlandı, birleştirme alanları eşleşiyor.

### Aşama 10: Cold-start deneyleri (1-10 Aralık, Aşama 8-9 ile paralel)

- **Sorumlu:** Kişi 1 (S2/S3 modülü), Kişi 2 (S1 ve yapay cold), diğerleri kendi ağırlıklarını verir. **Girdi:** kayıtlı `best_seed*.pt` ağırlıkları, `item_static`, `item_dyn`.
- **Adımlar:**
  1. **Gerçek cold (T2, T3):** her modelin `val`/`test` ağırlıklarıyla, ek eğitim gerekmeden, tam havuz tahminleri yazılır. ID'ye bağlı modellere S2 uygulanır (K40; komşu havuzu yalnızca eğitim sıcak ürünleri). T2 için alt ve üst sınır, K42'deki üçlü raporlanır.
  2. S2 modülünde pertürbasyon testi (Kontrol 23 mantığı) çalıştırılır: hedef penceresi işlemleri değişirse cold vektörleri değişmemeli.
  3. **Yapay cold (K43):** Two-Tower, GraphSAGE, LightFM hibrit ve SASRec için ayrı eğitim koşusu; %3 sıcak ürünün eğitim etkileşimleri silinir.
  4. Zaman kalırsa S3 ve görsel gömme (A5).
- **Çıktı:** T2/T3 tabloları, yapay cold sonuçları, S2 modülü kodu.
- **Bitti sayılır:** 8 modelin cold desteği tablosu (doğal / S1 / S2 / yok) ve en az T2/T3 sonuçları var; `n_cold_targets` yeterli değilse havuzlanmış pencere sonucu raporlandı.

### Aşama 11: Birleştirme ve tablolar (8-10 Aralık)

- **Sorumlu:** Kişi 1; herkes kendi klasörünü eksiksiz teslim eder.
- **Adımlar:**
  1. Teslim kontrolü: her `results/{model}/{pencere}/` klasöründe K28 dosyaları var mı, tahminler puanlayıcıdan geçiyor mu, 8 birleşme alanı eşleşiyor mu.
  2. `tum_sonuclar_ortak.md` derlenir: **Tablo 1** ana sonuçlar (`val` ve `test`, T1; model, ayar sayısı, seed sayısı, `next_distinct` N@10 ve R@10, `new_item` R@10; referanslar); **Tablo 2** çapraz doğrulama (cv1, cv2, val, test); **Tablo 3** tekrar/yeni ve geçmiş uzunluğu kırılımları; **Tablo 4** cold (T2, T3, destek türü, üçlü değerler, yapay cold); **Tablo 5** popülerlik yanlılığı; **Tablo 6** süreler, en iyi epoch'lar, durma nedenleri; **Tablo 7** bootstrap fark aralıkları; **Tablo 8** ayar tablosu (5 koşu, eşik, seçilen ayar, 3 seed doğrulaması); **Tablo 9** (Aşama 12 bitince) tam veri: graf modellerinin %20 ve %100 sonuçları yan yana.
  3. Grafikler üretilir (ana tablo çubuğu, CV çizgileri, cold karşılaştırması).
  4. Sınırlamalar listesi güncellenir (Bölüm 9'daki bilinen sınırlamalar + gerçekleşenler).
- **Çıktı:** `tum_sonuclar_ortak.md`, grafik klasörü.
- **Bitti sayılır:** 8 tablo dolu, her sayının kaynağı bir sonuç dosyası.

### Aşama 12: Tam veri (%100) ile graf modelleri (paket 1-5 Aralık, koşular 8-15 Aralık)

- **Sorumlu:** Kişi 1 (paket + LightGCN), Kişi 2 (GraphSAGE), Kişi 3 (paket denetimi), Kişi 4 (SR-GNN/ALS, opsiyonel). **Ortam:** Kaggle (RAM ≈ 29 GB; Colab 12 GB yetmezse paket de Kaggle'da üretilir). **Girdi:** %20'de dondurulmuş ayarlar ve epoch'lar.
- **Adımlar:**
  1. **Paket (1-5 Aralık, paralel):** Kişi 1, Aşama 1-3'ün kodunu `bucket < 1000` ile çalıştırıp `hm-full` paketini üretir (≈ 1,36 milyon aktif müşteri, ≈ 29 milyon olay). Kişi 3 hash karşılaştırmasını, 30 kontrolü ve birim testlerini tekrarlar (K53).
  2. **Süre ve batch planı (3 Aralık):** Kişi 1 ve Kişi 2, `hm-full` üzerinde tek epoch'luk süre ölçümü yapar; adım sayısı beklenenden çok artıyorsa batch ölçeklemesine karar verilir (K52) ve kayda geçer.
  3. **Koşular (8-15 Aralık):** GraphSAGE ve LightGCN, `hm-full` `test` penceresinde, dondurulmuş ayar ve sabit epoch ile eğitilir. Test ≈ 69 bin hedef müşteri verir (≈ %8'i yeni müşteri, ana kapsamdan çıkar); bu, %20'deki ≈ 13.800 hedeften çok daha güçlü bir ölçümdür. Zaman kalırsa SR-GNN; ucuz tam veri referansı olarak ALS (CPU).
  4. **Raporlama:** Tablo 9: graf modellerinin %20 ve %100 sonuçları yan yana (ölçekte skorlar nasıl değişti, referanslarla fark büyüdü mü küçüldü, cold ve popülerlik yanlılığı). Sıralama ya da davranış değişirse bu bir bulgudur ve raporlanır. Tam veri sonuçları, geleneksel modellerin %20 sonuçlarıyla kıyaslanmaz (K54).
- **Tahmini maliyet (tahmindir, ölçülmemiştir):** %20'deki tek seed test koşusunun yaklaşık **5 katı**, batch ölçeklemesi yapılırsa. GraphSAGE ≈ 3-4 sa, LightGCN ≈ 6-8 sa; **1 seed ≈ 9-12 GPU saati, 3 seed ≈ 27-36 saat**. SR-GNN eklenirse +≈ 7 / +≈ 20 saat. **Uyarı:** batch ölçeklenmezse ve her adımda tüm grafta yayılım sürerse süre veriyle doğrusal değil yaklaşık 25 kata kadar artabilir (LightGCN tek seed için 30 saati aşabilir); bu yüzden adım 2'deki ölçüm şarttır. Kaggle'da tek oturum yaklaşık 12 saatle sınırlıdır.
- **Çıktı:** `hm-full` paketi, `results/{model}/test_full/` (GraphSAGE, LightGCN, opsiyoneller), **Tablo 9**.
- **Bitti sayılır:** `hm-full` denetimden geçti; GraphSAGE ve LightGCN tam veride test sonucunu verdi (yarım eğitim varsa işaretli); Tablo 9 yazıldı.

> Bundan sonrası (açıklama modülü, kullanıcı çalışması, rapor ve sunum) bu belgenin konusu değildir; takvim özetle Bölüm 6'dadır.

---

## 5. Kişi bazında iş bölümü (Kişi 1, 2, 3, 4)

| | **Kişi 1** | **Kişi 2** | **Kişi 3** | **Kişi 4** |
|:---|:---|:---|:---|:---|
| **Ana rol** | Veri hattı sahibi ve ekip koordinatörü | Özellikli modeller ve cold S1 | Bağımsız denetim ve dizi modelleri | Klasik modeller ve SR-GNN |
| **Modeller** | **LightGCN** | **Two-Tower, GraphSAGE** | **SASRec, BERT4Rec** | **ALS, LightFM (id-only + hibrit), SR-GNN**; LightFM zaman sürümüyle koşulur (LightFM-zaman, K56) |
| **Aşama 1-3** | Tüm aşamaları yürütür: ham veri, örneklem, tablolar, pencereler, hedefler, puanlayıcı, referanslar | Aşama 3'te R1-R4 referanslarının bağımsız kontrolü | Aşama 3 çıktılarını bağımsız doğrular | Beklerken kendi modelinin kodunu %1 paketiyle hazırlar |
| **Aşama 4** | İkinci uygulamanın hash'lerini yanıtlar, düzeltmeleri yapar | - | **Sorumlu:** ikinci bağımsız uygulama, 30 kontrol, enjeksiyon, birim testleri | - |
| **Aşama 5** | **Yayın** (smoke, tune, hm-v1) | Paketi bağlayıp doğrular | Yayın onayı | Paketi bağlayıp doğrular |
| **Aşama 6-9** | Kendi modeli (LightGCN) + dondurma (3 Aralık) + bootstrap | İki model | İki model | Üç model |
| **Aşama 10** | **S2/S3 modülü** (ID'ye bağlı modeller için) | **S1** + yapay cold deneyi | Kendi ağırlıklarını verir (SASRec yapay cold) | Kendi ağırlıklarını verir |
| **Aşama 12** | **`hm-full` paketi**, tam veri koşularının koordinasyonu, Tablo 9 | **GraphSAGE'i tam veride koşar** | `hm-full` hash karşılaştırması ve denetimi | Opsiyonel: SR-GNN/ALS tam veri |
| **Aşama 11** | **Birleştirme ve tablolar** | Grafik katkısı | Denetim özeti | A7 sonucu |
| **Ablation (opsiyonel)** | A4, A5, A6 | A1, A2, A3 | A1 (SASRec) | A7 |
| **Tahmini GPU** | ≈ 16-18 sa | ≈ 15-18 sa | ≈ 22-26 sa | ≈ 19-22 sa GPU (SR-GNN) + CPU işleri |

GPU saatleri **tahmindir**, ölçülmemiştir (K46); ayar, validation, CV ve test dahil. Gerekçe: Kişi 1 veri hattı yüzünden başta meşgul olduğu için tek model alır; ağır modeller (LightGCN, GraphSAGE, SR-GNN) üç farklı kişide; veriyi hazırlayan ile denetleyen farklı kişidir.

**Kişi başına teslim edilecekler (ortak):** dolu `results/{model}/{pencere}/` klasörleri (K28), kapsamlı `tuning/{model}_tuning.csv`, not defteri (iki hücreli), `params.json`'da cold desteği ve seçilen ayar, günlük durum satırı.

**Birbirinin işine bağımlılıklar:**

| Kim kime bağımlı | Ne için |
|:---|:---|
| Kişi 2, 3, 4 → Kişi 1 | Paketler (Aşama 5), puanlayıcı, ayar sırasında sorulara cevap |
| Kişi 1 → Kişi 3 | Aşama 4 hash uyuşmazlıkları ve denetim sonuçları |
| Kişi 1 → Kişi 2, 3, 4 | Dondurma (3 Aralık): sabit epoch kuralını hesaplayıp yazması için herkesin `cv1, cv2, val` en iyi epoch'larını vermesi |
| Kişi 2 ↔ Kişi 1 | Cold: S1 (Kişi 2) ve S2 (Kişi 1) aynı özellik tablosunu kullanır; `item_static` sözleşmesi değişmez |

---

## 6. Takvim

### 6.1 Tarihler

Bugün 18 Kasım 2026. Teklifteki hedefler: GNN modelleri 21 Kasım - 5 Aralık, açıklama/değerlendirme/kullanıcı çalışması 5-19 Aralık, rapor ve sunum 19 Aralık - 1 Ocak 2027.

| Tarih | Aşama | İş | Kim |
|:---|:---|:---|:---|
| 18-20 Kas | 0 | Belge onayı, hesaplar, durum tablosu | Hepsi |
| 19-21 Kas | 1-2 | %1 paketi: ham veri, örneklem, tablolar, olaylar, pencereler, hedefler | Kişi 1 |
| 19-22 Kas | 3 | Puanlayıcı, top-20 yardımcısı, referanslar | Kişi 1 |
| 20-22 Kas | 4 | İkinci uygulama, hash'ler, denetim, birim testleri (%1 paketi için) | Kişi 3 |
| **22 Kas** | **5** | **`hm-v1-smoke` yayını** | Kişi 1, Kişi 3 |
| 22-24 Kas | 6 | Her model %1'de duman testi | Hepsi |
| 23-25 Kas | 1-4 | %10 ve %20 paketlerinin üretimi, hash'ler, denetim | Kişi 1, Kişi 3 |
| **25 Kas** | **5** | **`hm-v1-tune` ve `hm-v1` yayını** | Kişi 1, Kişi 3 |
| 25-29 Kas | 7 | Ayar taraması (%10) ve eşiği aşanların %20'de 3 seed doğrulaması | Her model sahibi |
| 29 Kas - 3 Ara | 8 | `val` 3 seed, `cv1`, `cv2` | Hepsi |
| **3 Ara** | **8** | **Dondurma:** sabit epoch kuralı, kod ve ayar donar | Kişi 1 |
| 4-7 Ara | 9 | **Nihai test** (3 seed), bootstrap | Hepsi, Kişi 1 |
| 1-10 Ara | 10 | Cold deneyleri | Kişi 1, Kişi 2 + herkes |
| 1-5 Ara | 12 | `hm-full` paketi: üretim, hash karşılaştırması, denetim | Kişi 1, Kişi 3 |
| 8-10 Ara | 11 | Birleştirme, tablolar, grafikler | Kişi 1 |
| **3 Ara** | **12** | Tam veri için süre ve batch planı (`hm-full`'da 1 epoch ölçümü, K52) | Kişi 1, Kişi 2 |
| 8-15 Ara | 12 | **Graf modelleri tam veride (%100)**, Tablo 9 | Kişi 1 (LightGCN), Kişi 2 (GraphSAGE) |
| 10-19 Ara | | Açıklama modülü, kullanıcı çalışması (teklifteki plan) | Hepsi |
| 19 Ara - 1 Oca | | Rapor ve sunum | Hepsi |

**Not:** teklifte GNN modelleri 5 Aralık'ta bitecekti; bu planda nihai test 7 Aralık'ta biter (**2 gün sapma**). Sapma kabul edilmiştir; danışmana bildirilir.

**Takvim gecikirse atılacak adımlar (sırasıyla):** (0) tam veri koşularında seed sayısını 3'ten 1'e indir, opsiyonel SR-GNN ve ALS tam veri koşularını at (GraphSAGE ve LightGCN kalır), (1) görsel gömme (A5), (2) S3, (3) `week_window` (A6), (4) yapay cold deneyi, (5) ablation A1/A3, (6) çapraz doğrulamada 3 seed yerine 1 seed. **Asla atılmayacaklar:** sızıntı denetimi, referanslar, 3 seed'li nihai test, sabit epoch kuralı, puanlayıcı kaba kuvvet testi.

### 6.2 Günlük durum tablosu

Her gün sonunda herkes **tek satır** yazar:

| Tarih | Kişi | Model/iş | Aşama | Durum (devam / bitti / bloklu) | Sorun veya ihtiyaç |
|:---|:---|:---|:---|:---|:---|
| 2026-11-20 | 1 | Aşama 1 | 1 | devam | Colab'da bellek, polars lazy'ye geçiyorum |

Bloklu durumda, kim ne bekliyor açıkça yazılır.

---

## 7. En son ne yapılmış olacak (bitiş durumu)

### 7.1 10 Aralık'ta elimizde olması gerekenler

- [ ] Üç yayınlanmış veri paketi (`hm-v1-smoke`, `hm-v1-tune`, `hm-v1`), 30 kontrolden ve birim testlerinden geçmiş, iki bağımsız uygulamayla hash'leri eşleşmiş.
- [ ] Bağımsız puanlayıcı ve top-20 yardımcısı, sha256 kayıtlı; tüm sonuçlar bu puanlayıcıdan geçmiş.
- [ ] 8 modelin hepsi: ayarlı (5 yapılandırma + eşik + 3 seed doğrulaması), `val` 3 seed, `cv1`/`cv2`, **nihai test 3 seed** sonuçlarıyla. Zaman sürümleri (K56) aynı protokolle, ayrı satırda; seçilen τ yazılır, zamansız ana modelin mevcut sonucu karşılaştırma tabanıdır.
- [ ] Referanslar R1-R4, her pencerede.
- [ ] **Tam veri (%100) graf modelleri:** `hm-full` paketi denetimden geçti; GraphSAGE ve LightGCN tam veride test penceresinde ölçüldü; **Tablo 9** yazıldı; "neden graf?" cevabı üç eksende yazıldı (K54).
- [ ] Cold sonuçları: T2, T3, modelin cold desteği tablosu, yapay cold deneyi.
- [ ] Bootstrap fark aralıkları (eşlenik, 2000 tekrar).
- [ ] `tum_sonuclar_ortak.md` içinde 8 tablo, grafikler.
- [ ] `config_hm_v1.json`: sürümler, parmak izleri, seçilen ayarlar, sabit epoch'lar, puanlayıcı sha256.
- [ ] Sınırlamalar listesi.

### 7.2 Bitiş dosya düzeni

```
hm-v1/                          # yayınlanmış paket (aynı yapıda hm-v1-tune, hm-v1-smoke ve Aşama 12'de hm-full)
  config_hm_v1.json  README.md
  rec_eval_hm.py  score_predictions_hm.py  topk_helper_hm.py
  sizinti_denetimi_hm.py  sizinti_denetimi_cikti.txt  unit_tests/
  item_index.parquet  item_static.parquet  cust_static.parquet  events.parquet
  cv1/ cv2/ val/ test/          # her birinde: blocks_train.parquet, targets.parquet, item_dyn.parquet
  refs/ refs_cv1.csv refs_cv2.csv refs_val.csv refs_test.csv

results/{model}/{pencere}/      # pencere = cv1 | cv2 | val | test
  summary.csv  groups_*.csv  popbias.csv  curve_seed{42,43,44}.csv
  per_user_metrics.parquet  predictions_top20_warm.parquet  predictions_top20_full.parquet
  params.json  run_manifest.json  best_seed{42,43,44}.pt

tuning/{model}_tuning.csv
tum_sonuclar_ortak.md
```

**Beklenen büyüklükler (tahmin, ölçülmemiştir; %20 paketi için):**

| Büyüklük | Değer |
|:---|:---|
| Müşteri | ≈ 274.000 (aktif ≈ 272.000) |
| Ham işlem | ≈ 6,4 milyon |
| Birleştirmeden sonra olay | ≈ 5,8 milyon |
| Tam havuz | 105.542 ürün |
| Sıcak havuz | ≈ 100 bin (pencereye göre) |
| Test haftası hedef müşteri | ≈ 13.800 (≈ %8'i yeni müşteri, ana kapsamdan çıkar) |
| `hm-v1-tune` (%10) | ≈ 137 bin müşteri, ≈ 2,9 milyon olay, validation'da ≈ 6.000-6.900 hedef |

Gerçekleşen sayılar bunlardan %5'ten fazla sapıyorsa nedeni açıklanmadan ilerlenmez.

---

## 8. AI asistanına verilecek talimat şablonları

Bu belgenin tamamını asistana ver, sonra aşağıdakilerden birini yapıştır. Asistan **kuralları değiştirmemeli**; belirsizlik görürse varsayım uydurmak yerine **hangi K-numarasının belirsiz olduğunu** söyleyerek sormalı.

### 8.1 Genel şablon

> Ekteki "H&M Projesi: Donmuş Kurallar ve İş Planı" belgesi bu projenin bağlayıcı kurallarıdır. Ben **Kişi [N]**'im. Görevim: **[Aşama X / model Y]**. Kuralları (K1-K49) asla değiştirme ve kendi kararını ekleme. Kod yazarken Bölüm 11'deki dosya adlarına ve şemalara birebir uy. Belirsiz ya da çelişkili bir nokta görürsen hangi K-numarasının sorunlu olduğunu söyleyip bana sor. Çıktıyı yazarken kesim kontrolü (K26), epoch 0 kontrolü (K25) ve puanlayıcıya uygun tahmin dosyası (K16) için gerekli kodu da ekle. Bir sızıntı riski görürsen (özellikle K14) hemen belirt.

### 8.2 Kişiye özel ek cümleler

**Kişi 1:** "Aşama 1-3 ve 5'i yürütüyorum. Polars lazy kullan, `customer_id` ve `article_id` sayıya çevir (Colab 12 GB belleğe sığmalı). K2, K3, K4, K12, K13'ü kod olarak yaz; her çıktı için parmak izi hesapla; puanlayıcıyı K15-K19'a göre yaz ve kaba kuvvet testini ekle."

**Kişi 2:** "Two-Tower ve GraphSAGE'i (Bölüm 3) `hm-v1-smoke` ile başlayıp `hm-v1-tune`'da ayarlıyorum. S1 cold yaklaşımını (K39) uygula: ürün kulesi özelliklerden, kimlik kısmı `id_drop` ile düşürülebilir. GraphSAGE grafında ürün-özellik kenarları `item_static`'ten, müşteri-ürün kenarları yalnızca eğitim döneminden."

**Kişi 3:** "İkinci bağımsız veri hattı uygulamasını ve sızıntı denetimini yazıyorum (Aşama 4). Kişi 1'in kodunu görmeden yalnızca belgeden üret; hash'leri karşılaştır; 30 kontrolü, enjeksiyon testini ve birim testlerini kodla. Sonra SASRec ve BERT4Rec'i K29'a göre (sampled softmax, 4096 negatif, logQ, gün sonu pozisyonlarında kayıp) uygula."

**Kişi 4:** "ALS, LightFM (id-only ve hibrit) ve SR-GNN'i uyguluyorum (Bölüm 3). ALS yakın geçmiş ağırlığı `exp(−yaş_gün/τ)`; LightFM hibritte ürün vektörü kimlik + özellik gömmelerinin toplamı; SR-GNN grafı müşterinin son 20 olayından. SR-GNN için karışık hassasiyet ve 150 dk süre bütçesi kuralını (K24) uygula."

### 8.3 Asistanın yapmaması gerekenler

- Test penceresine ayar aşamasında dokunmak (K6), test sonucuna bakıp ayar/epoch değiştirmek (K36).
- Tüm veriden ürün istatistiği (popülerlik, ilk görülme, fiyat) hesaplamak (K14).
- Kendi puanlayıcısını yazmak (K18) ya da modelin içinde "son" metrik hesaplamak (K16).
- `article_id` sırasını gün içi sıra olarak kullanmak (K4).
- Cold ürün komşusu olarak hedef penceresinde sıcak olmuş ürünleri kullanmak (K40).
- Yeni veri kopyası üretmek (K48) ya da kuralları "iyileştirmek" (K49: değişiklik sürümle yapılır).

---

## 9. Riskler ve yedek planlar

| # | Risk | Önlem / yedek plan |
|:---|:---|:---|
| R1 | Danışman H&M'e geçişi onaylamaz | Veri hattı genel yazılır (yol ve sütun eşlemesi parametre); daha önceki veri setlerinin sonuçları raporda zaten var; H&M ek deney olarak kalır |
| R2 | Kaggle GPU kotası yetmez | Dört hesap; ALS/LightFM CPU'da; ağır modelleri (SR-GNN, LightGCN, GraphSAGE) önce başlat; süre bütçesi (K24) |
| R3 | Bellek yetmez (Colab 12 GB) | Polars lazy, kimlikleri sayıya çevir; veri hazırlama bir kez yapılır, modeller hazır parquet okur |
| R4 | Test haftasında hedef sayısı az (≈ 12.700) | Eşlenik bootstrap; 3 pencereli CV birlikte yorum; gerekirse en iyi 3 model için %40 teyit koşusu |
| R5 | Cold hedef sayısı az (`n_cold_targets` < 300) | T2 için `cv1+cv2+val+test` pencerelerini havuzla; yapay cold deneyi |
| R6 | Tekrar alım düşük çıkar, R3 zayıflar | Bu bir bulgudur; raporlanır |
| R7 | Mevsimsellik (yaz → sonbahar geçişi) | 3 pencereli CV, R2 (son hafta popülerliği) referansı, sınırlama olarak yaz |
| R8 | Aynı seed farklı sonuç (GPU belirleyici değil) | 3 seed, eşik baz tekrarından, bootstrap |
| R9 | SR-GNN/BERT4Rec çok yavaş | Karışık hassasiyet, süre bütçesi, kısaltılmış dizi (30); durum rapora yazılır |
| R10 | Paket hatası bulunur | Yayın öncesi 30 kontrol + enjeksiyon + iki uygulama; hata çıkarsa `hm-v1.1` ve tüm sonuçlar yeniden; bu yüzden önce %1 paketi sınanır |
| R11 | S2 cold modülünde sızıntı | Komşu havuzu yalnızca eğitim sıcak ürünleri; pertürbasyon testi (Aşama 10) |
| R13 | Tam veri koşuları süreye/kotaya sığmaz | Seed 1'e, batch ölçekleme (K52), yarım eğitim etiketi; ana tablolar zaten %20'dir |
| R12 | Katalog bilgisi gelecek ipucu içerir | T2'de alt ve üst sınır; sınırlama yazılır (K44) |

**Bilinen sınırlamalar (rapora yazılacak):** ana deney örneklemi %20'dir (havuz ve popülerlik tam veriye göre farklı); tam veri yalnızca graf modellerinde (GraphSAGE, LightGCN) çalıştırılmıştır ve geleneksel modellerle kıyaslanmaz; günlük zaman çözünürlüğü (gün içi sıra yok); marka yok; müşteri yaşı işlem anındaki değil veri tarihindeki yaştır; test haftası yaz → sonbahar geçişindedir; cold değerlendirmesinde katalog varsayımı; ayar belirsizliği bootstrap'e girmez; çapraz doğrulamada en iyi epoch dilimin kendi verisinde seçilir (hafif iyimser); tek sorgu (müşteri başına bir hedef sepeti).

---

## 10. Sık yapılan hatalar (kontrol et)

1. **Tüm veriden ürün tablosu çıkarmak** (ilk satış tarihi, popülerlik, fiyat). Doğrusu: `item_static` statik, `item_dyn` yalnızca eğitim döneminden (K12-K14).
2. **Aynı gün aynı ürünü birleştirmemek:** sahte tekrar alım ve sahte güçlü referanslar üretir (K3).
3. **Gün içi sıra için `article_id` kullanmak** (K4).
4. **Sepet içi ürünlerin birbirini hedef görmesi** (K30).
5. **`val` penceresinde ayar yapıp aynı sayıları "nihai sonuç" diye sunmak:** nihai sonuç yalnızca `test`; `val` ve CV iyimserdir.
6. **Test sonucuna bakıp ayarı değiştirmek** (K36).
7. **Farklı veri paketi sürümüyle alınmış sonuçları aynı tabloya koymak** (K19).
8. **Sabit epoch kuralını testten sonra seçmek** (K35 testten önce yazılır).
9. **%10 ve %1 sayılarını ana sonuç gibi sunmak** (K45).
10. **Modelin içinde kendi metriğini hesaplayıp raporlamak** (K16, K18).
11. **Cold ürünler için hedef penceresinde sıcak olmuş ürünleri komşu almak** (K40).
12. **Tek seed farkını "kanıt" saymak** (K23, K32, K33).
13. **Zaman özelliğini hedef haftasından ya da kesimden sonrasından hesaplamak** (ör. hedef haftasının popülerliği). Doğrusu: yalnızca `date < cut` olayları ve sorgu anının takvim tarihi (K55).

---

## 11. Dosya adları ve şemalar

**Paket sütunları:**

- `events.parquet`: `cust_idx` int32, `item_idx` int32, `date` date, `price` float32, `channel` int8, `ord_key` uint32, `n_rows` int16 (bilgi için).
- `blocks_train.parquet` (pencere başına): `cust_idx`, `item_idx`, `date`, `day_idx` int16 (kesimden geriye gün), `ord_key`, `price`.
- `targets.parquet`: `cust_idx`, `item_idx`, `tdate`, `is_repeat` bool, `is_cold` bool, `in_last_basket` bool.
- `item_dyn.parquet`: `item_idx`, `n_train`, `first_seen`, `age_days`, `n_last7`, `n_last14`, `n_last28`, `price_mean`, `price_last28`, `rel_price`, `is_warm`.
- `item_static.parquet`: `item_idx`, `article_id`, ürün tipi/grubu, desen, renk grubu, algılanan renk değeri ve master, departman, dizin, dizin grubu, bölüm, giysi grubu (kodlar ve `*_idx`), `detail_desc`.
- `cust_static.parquet`: `cust_idx`, `age`, `age_missing`, `club_member_status`, `fashion_news_frequency`.

**Tahmin dosyası:** `cust_idx`, `task` (`next_distinct` | `new_item` | `cold_scope`), `rank` (1..20), `item_idx`, `score`.

**Sonuç `summary.csv`:** `task`, `scope` (T1|T2|T3), `n`, `recall@5/10/20`, `ndcg@5/10/20`, `hitrate@10`, `mrr@10`, `coverage_served`, `served_only`, `all_queries` (T2 için).

**`params.json`:** `model`, `variant`, `seed`, `window`, `best_epoch`, `stopped_by`, `train_seconds`, `device`, `library_versions`, `cold_support` (`native` | `S1` | `S2` | `none`), `config`.

**`run_manifest.json`:** `rules_version`, `data_version`, `sample_id`, `window_id`, `task_id`, `protocol_hash`, `target_hash`, `pool_policy_hash`, `scorer_sha256`.

**`tuning/{model}_tuning.csv`:** `variant`, `seed`, `best_epoch`, `ndcg10_val`, `recall10_val`, `delta_vs_base`, `threshold`, `exceeded`, `validated_3seed`, `selected`.

**Adlandırma:** not defterleri `hm_{model}_{hucre1|hucre2}_{pencere}.py` (pencere tek satırda `FOLD`); test hücreleri ayrı dosyada (`hm_{model}_test_hucre{1,2}.py`) ve Aşama 9'a kadar çalıştırılmaz.

---

## 12. Bu belgenin değiştirilmesi

1. Kural değişikliği isteyen kişi, hangi K-numarasının neden değişmesi gerektiğini yazar.
2. Ekip karar verir (Kişi 1 kaydı tutar). Değişiklik **yeni sürüm numarasıyla** (`v1.1`, `v1.2`, ...) yayınlanır ve üstte "değişiklik özeti" tablosu eklenir.
3. Veriyi etkileyen değişiklik (K1-K14) yeni paket sürümü gerektirir ve o sürümle alınmış tüm sonuçlar yeniden üretilir (K49).
4. Eski sürümle alınmış sonuçlar yeni sürümle **aynı tabloya konmaz** (K19).
5. Bir kural "yanlış" bulunsa bile **önce ekibe bildir**, sonra değiştir; kimse tek başına sapmaz.
