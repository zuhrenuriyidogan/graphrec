# GraphRec dönem raporu (26 Aralık 2026 itibarıyla)

COMP491 Senior Design. Kaynaklar: `main` dalındaki sonuç dosyaları ve `sonuclar/tablolar_v1.8/`, teklif formu ve 13 Kasım ilerleme raporu.

## Kısa özet

- Amacımız: ürün önerisi yapmak, öneriyi kısa bir cümleyle açıklamak ve bu açıklamanın güveni artırıp artırmadığını ölçmek.
- Bu dönemde sızıntısız bir H&M veri hattı, ortak bir eğitim ve puanlama düzeni kurduk ve modelleri bu düzende karşılaştırdık.
- Hazır referans R4'ü (müşterinin geçmişi + son dönemin çok satanları) iki test yılında da anlamlı biçimde geçen tek model ALS.
- Açıklanabilirlik ve kullanıcı çalışması gelecek döneme kaldı.

## 1. Projenin amacı

E-ticarette etkileşim verisi seyrek, popülerlik yanlılığı güçlü, yeni ürünlerin geçmişi yok ve öneriler çoğu zaman "neden bu ürün?" sorusunu cevaplamıyor. Proje iki soruya bakıyor:

1. Öneri modelleri, aynı ve sıkı bir değerlendirme protokolünde basit popülerlik + geçmiş sıralamasından daha iyi mi?
2. Üretilen açıklamalar kullanıcının anlama, şeffaflık ve güven algısını artırıyor mu?

## 2. Dönem başında ne amaçladık (teklif formu)

| Planlanan iş | Planlanan tarih |
|---|---|
| Literatür taraması ve veri seti seçimi | 5–18 Ekim |
| Ön işleme ve kullanıcı, ürün ve kategori verisinin hazırlanması | 19 Ekim – 1 Kasım |
| Temel model (matrix factorization) | 2–15 Kasım |
| Doğal dil açıklaması | Gelecek döneme kaldı (kod hazır, nihai model üzerinde sonuç yok). |
| Değerlendirme (Recall@K, NDCG) | 21 Aralık – 3 Ocak |
| Küçük kullanıcı çalışması | 4–10 Ocak |
| Final raporu ve sunum | 11–17 Ocak |

Teslim takvimi sonradan öne alındı: **sunum 28 Aralık 2026, son yükleme 29 Aralık 2026.**

## 3. Neler yaptık

| Tarih | Yapılan |
|---|---|
| Ekim sonu | REES46 üzerinde ilk veri hattı. İlk hatta bilgi sızıntısı bulundu; hat zamansal bölme, ortak değerlendirici ve bağımsız denetimle yeniden kuruldu. |
| Ekim sonu – Kasım başı | REES46'da (%10 örneklem) modeller eğitildi; ikinci veri seti olarak MerRec üzerinde paralel çalışma yapıldı. |
| 13 Kasım | İlerleme sunumu: en iyi modeller "geçmiş + popülerlik" referansını geçemedi; veri seti kararı açıktı (H&M'e yakındık). |
| 18 Kasım sonrası | H&M'e geçildi: kural belgesi, veri hattı (Aşama 1–5), 30 kontrollük sızıntı denetimi (30/30), smoke (%1), tune (%10) ve v1 (%20) paketleri. |
| Kasım sonu – Aralık başı | İlk H&M koşuları (ALS, LightFM, MLP), Optuna ile ayar, zaman bilgisi ve öğrenilen ağırlıklı geçmiş temsili (kural v1.4–v1.7). |
| 17–19 Aralık | Kod taramasında eski koşuları geçersiz kılan hatalar bulundu ve düzeltildi (v1.8). Ön kayıt 19 Aralık'ta onaylandı. |
| 21–22 Aralık | Yeni ürünler için benzer ürün yöntemi (S2), süre ölçümleri ve bütçe kararı. |
| 22–23 Aralık | Ayar ve ana koşular; geçmiş ve popülerlik karışımı eklendi. |
| 24–26 Aralık | 2019 ve 2020 testleri. |

**Ortaya çıkan araçlar:** veri hattı ve denetimi, 2019 test paketleri, tek puanlayıcı, ortak model şablonu (sızıntı testi dahil), Optuna düzeni, Kaggle not defterleri, açıklama ve tablo kodu, anket protokolü ve analiz kodu, demo sayfası.

## 4. Neye karar verdik

| Tarih | Karar | Neden | Test sonucu görülmüş müydü? |
|---|---|---|---|
| Ekim | Sıralı modeller (SASRec, BERT4Rec) eklensin | Danışman isteği | — |
| Ekim sonu | REES46 hattı yeniden kurulsun: zamansal bölme, tek değerlendirici, bağımsız denetim | İlk hatta sızıntı bulundu | — |
| Ekim–Kasım | MLP ek model olsun (kural belgesindeki 8 modelin dışında) | Danışman isteği | — |
| Kasım sonu | Ayar Optuna ile baştan yapılsın | Danışman isteği | İlk H&M testleri görülmüştü |
| Kasım sonu – Aralık | Modellere zaman bilgisi ve mevsim eklensin (v1.4–v1.5) | Danışmanın "zaman noktalarını kullanın" isteği; zamansız modeller popülerliğe çöküyordu | İlk H&M testleri görülmüştü |
| 17 Aralık | Geçmiş ürünlerin ağırlıkları formülle değil, modelin öğrenmesiyle belirlensin (v1.7) | Yakın alışverişin önemini veri belirlesin | Eski koşular görülmüştü |
| Kasım | Veri seti H&M | İki yıllık veri (REES46 iki ay) ve zengin ürün bilgisi | — |
| Kasım | Ana deney %20 örneklem (274.008 müşteri) | Danışman %30–40 önermişti; ekip mevcut %20 paketini yeterli buldu | — |
| 17 Aralık | Bütün eski koşular geçersiz; hepsi baştan | Negatif örnekleme hatası, ayar korumalarında eksikler | Eski 2020 testleri görülmüştü |
| 17 Aralık | Birincil test 2019 haftası, 2020 ikincil | 2020 haftası eski koşularda görülmüştü | Yeni kodla hayır |
| 17 Aralık | Tam veri (%100) eğitimi ve cold-start aşaması kapsam dışı | Kapsamı daraltmak; puanlayıcıyı değiştirmemek | Eski koşular görülmüştü |
| 21 Aralık | Kimliğe bağlı modeller yeni ürünü benzer ürünlerden puanlar (S2) | Yeni ürünler tamamen dışarıda kalmasın | Hayır |
| 22 Aralık | ItemKNN koşulmasın (25 Aralık'ta geri alındı) | Süre | Hayır |
| 22 Aralık | Model başına 8 ayar denemesi; cv1/cv2 tek seed, val 3 seed; ücretli GPU yok | Ücretsiz kota ve süre | Hayır |
| 22 Aralık | ALS güven ağırlığı düzeltildi | Hata düzeltmesi | Hayır |
| 23 Aralık | Karışım katmanı: skor + popülerlik + müşterinin geçmişi; ağırlıklar val'de seçilir | Danışman isteği: eskiden alınan ürün de önerilebilsin. Sonuçları **keşif** sayılır | Hayır |
| 23 Aralık | BERT4Rec bırakıldı | Süre | Hayır |
| 24 Aralık | "26 Aralık'tan önce test yok" şartı kaldırıldı; seçim dosyası ve epoch sayısı commit edilen model test edilebilir | Takvim | Hayır |
| 25 Aralık | ItemKNN koşulsun; sunum geleneksel modellere ağırlık versin | Danışman isteği | **Evet** (ALS, FunkSVD görülmüştü) |

## 5. Ne oldu

### 5.1 Dönem içi ilk bulgular

- REES46'da en iyi modeller basit "geçmiş + popülerlik" referansını geçemedi; yeni ürün önerisinde hiçbiri popülerliği geçemedi.
- H&M'deki ilk koşularda zaman bilgisi kullanan ALS güçlü, zaman bilgisi olmayan LightFM ve MLP popülerliğe çöktü. Bu koşuların sayıları v1.8 ile geçersizdir ve aşağıdaki tablolarda yoktur.

### 5.2 Test sonuçları

Ölçü: T1 `next_distinct`, **×1000**, 3 seed ortalaması (2019 birincil, 2020 ikincil). "Ham" birincil sonuçtur.

**NDCG@10**

| Model | 2019 ham | 2019 karışımlı | 2020 ham | 2020 karışımlı |
|---|---|---|---|---|
| ALS | 22,55 | 22,84 | 22,22 | 25,95 |
| LightFM-dikkat hibrit | 16,71 | 22,65 | 17,97 | 28,00 |
| ItemKNN † | 16,04 | 23,01 | 15,24 | 26,32 |
| LightFM-dikkat id | 14,15 | 19,31 | 14,64 | 23,44 |
| FunkSVD | 12,83 | 17,70 | 15,16 | 21,45 |
| MLP-dikkat | 9,80 | 16,76 | 13,90 | 21,54 |
| Modelsiz (karışım kontrolü) | — | 16,17 | — | 20,58 |

† ItemKNN, başka modellerin test sonuçları görüldükten sonra eklendi (`DEGISIKLIKLER_v1.8.md` §22); böyle belirtilerek raporlanır.

**Referans tabanları (NDCG@10)**

| Taban | 2019 | 2020 |
|---|---|---|
| R1: tüm zamanların en çok satanları | 8,13 | 5,28 |
| R2: son 14 günün en çok satanları | 10,40 | 14,88 |
| R3: önce müşterinin geçmişi, sonra R2 | 14,22 | 15,93 |
| R4: ilk 2 sıra geçmiş, kalanı R2 | 15,17 | 19,01 |

**Onaylayıcı karşılaştırmalar: ham model − R4** (eşlenik bootstrap, 2000 tekrar)

| Model − R4 | 2019: fark [%95], Holm p | 2020: fark [%95], Holm p |
|---|---|---|
| ALS | +7,38 [+5,69, +9,01], p=0,011 | +3,21 [+1,61, +4,90], p=0,011 |
| LightFM-dikkat hibrit | +1,54 [−0,43, +3,46], p=0,412 | −1,04 [−3,02, +0,87], p=0,586 |
| ItemKNN † | +0,87 [−1,28, +3,11], p=0,828 | −3,78 [−5,98, −1,53], p=0,011 |
| LightFM-dikkat id | −1,02 [−2,61, +0,61], p=0,714 | −4,37 [−6,15, −2,59], p=0,011 |
| FunkSVD | −2,34 [−3,96, −0,79], p=0,025 | −3,85 [−5,65, −2,24], p=0,011 |
| MLP-dikkat | −5,38 [−6,89, −3,91], p=0,011 | −5,12 [−6,71, −3,58], p=0,011 |

- **R4'ü iki test yılında da anlamlı biçimde geçen tek model ALS'dir** (onaylayıcı aile, Holm).
- Karışım sonuçları **keşiftir** (Holm ailesinde değil). Karışımlı modellerin hepsi iki yılda da R4'ü geçer; modelsiz kontrolü de geçer, tek istisna 2019'da MLP (+0,59 [−0,20; +1,33]). Tablo: `sonuclar/README.md`. "Modelsiz" karışım kontrolüdür, R4 ile aynı şey değildir.
- ALS'nin diğer modellerden ve LightFM hibritin id kipinden farkı da aralıklarda sıfırı dışarıda bırakır, ama bu karşılaştırmalar keşiftir.
- Holm düzeltmesi önceden yazılı 11 karşılaştırmalık ailenin tamamında yapılır (gelecek döneme bırakılan graf karşılaştırmaları dahil). En küçük p_boot 2/2001'dir (≤ 0,001).

**Recall@10 ve HitRate@10 (ham; güven aralığı yok; koşu özetlerinden, Recall ×1000)**

| Model | 2019 Recall@10 | 2019 HitRate@10 | 2020 Recall@10 | 2020 HitRate@10 |
|---|---|---|---|---|
| ALS | 32,32 | %6,54 | 33,42 | %6,68 |
| LightFM-dikkat hibrit | 26,76 | %5,98 | 28,84 | %6,23 |
| ItemKNN † | 23,08 | %4,23 | 23,14 | %4,23 |
| LightFM-dikkat id | 21,02 | %4,83 | 23,28 | %4,98 |
| FunkSVD | 19,85 | %4,40 | 24,11 | %5,08 |
| MLP-dikkat | 16,00 | %3,98 | 21,61 | %4,77 |

### 5.3 Testi olmayan modeller

| Model | Durum |
|---|---|
| SASRec | Yalnız süre ölçümü var; test koşulmadı |
| Two-Tower | Test koşulmadı |
| BERT4Rec | 23 Aralık'ta bırakıldı |

### 5.4 Plan ile gerçekleşen

| Teklifteki hedef | Gerçekleşen |
|---|---|
| Veri seti ve ön işleme | Tamam. REES46 ve MerRec denendi, H&M seçildi; sızıntı denetimli hat kuruldu. |
| Temel model | Tamam, planın ötesinde (ALS, FunkSVD, ItemKNN, LightFM, MLP). |
| Doğal dil açıklaması | Gelecek döneme kaldı (kod hazır, nihai model üzerinde sonuç yok). |
| Değerlendirme | Tamam: NDCG@10, Recall@10, HitRate@10, %95 güven aralıkları ve Holm düzeltmesi. |
| Kullanıcı çalışması | Gelecek döneme kaldı (protokol ve analiz kodu hazır; yapılmadı). |

## 6. Sınırlılıklar ve gelecek dönem

**Sınırlılıklar:** tek veri seti; %20 müşteri örneklemi; model başına 8 ayar denemesi; cv1/cv2 tek seed; 2020 haftası eski koşularda görülmüştü; ItemKNN sonradan eklendi; karışım sonuçları keşif niteliğinde (çoklu karşılaştırma düzeltmesi yok).

**Gelecek dönem:**
- Graf tabanlı modeller.
- Doğal dil açıklamaları ve açıklama sadakatinin ölçülmesi.
- Kullanıcı çalışması (anlama, şeffaflık, güven).
