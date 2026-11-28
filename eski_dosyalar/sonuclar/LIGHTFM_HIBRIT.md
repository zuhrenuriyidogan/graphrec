# LightFM hibrit: sonuçlar ve yorum

> **Eski dosya (1. bulgu, eski K31 sabit tarama: baz + 4 varyant); kullanılmaz, yalnızca kayıt.** Ayar artık Optuna
> ile baştan yapılıyor (AGENTS.md "Ekip kararları" madde 10). Bu belgedeki sayılar yeni sonuçlarla aynı tabloya
> konmaz; Optuna koşuları bu testler görüldükten sonra başladı. Bkz. `eski_dosyalar/README.md`.

Bölüm 3, model 2 (LightFM-tarzı, hibrit kip). Ayar taraması (Aşama 7), validation + çapraz doğrulama (Aşama 8)
ve nihai test (Aşama 9) tamamlandı. Bütün koşular ortak şablonla (`hm_model/sablon.py`) ve tek puanlayıcıyla
(K18) Kaggle'da GPU (T4) üzerinde yapıldı. Koşu hücreleri:
[`kaggle_pasteable/kosular/HM_LightFM_hibrit_kosulari.py`](../kaggle_pasteable/kosular/HM_LightFM_hibrit_kosulari.py).

Sonuç dosyaları (`results/`, `tuning/`) repoda değildir; Kaggle not defterinin sürüm çıktılarında ve
birleştirmeyi yapacak kişidedir. Bu belgedeki her sayı o dosyalardan hesaplandı.

---

## 1. Kısa özet

| | Değer |
|:---|:---|
| Seçilen ayar | `baz` (d64, lr 2e-3, L2 1e-4, id_drop 0,2, BPR, batch 8192, Adam) |
| Sabit epoch (K35) | 5 |
| **Test, `next_distinct`, T1, NDCG@10** | **0,00596 ± 0,0002** (3 seed) |
| Test, `next_distinct`, T1, Recall@10 | 0,00947 ± 0,0004 |
| Test, `new_item`, T1, Recall@10 | 0,00761 ± 0,0004 |
| Referanslarla (test, NDCG@10) | R1 0,00528 < **LightFM 0,00596** < R2 0,01488 < R3 0,01593 < R4 0,01901 |

**Bir cümleyle:** LightFM hibrit, genel popülerliği (R1) az farkla geçiyor; ama yakın dönem popülerliğinin (R2)
ve müşterinin kendi geçmişini kullanan basit kuralların (R3, R4) yaklaşık üçte biri ile yarısı arasında kalıyor.
Sonuç dört pencerede ve üç seed'de tutarlı. Protokol eksiksiz uygulandı; sayı güvenilir.

---

## 2. Model

- **Müşteri:** kimlik gömmesi (d = 64).
- **Ürün:** kimlik gömmesi + ürün tipi + departman + bölüm + renk grubu + desen gömmelerinin toplamı
  (`item_static`'teki `*_idx` sütunları; K12/K14: yalnızca `articles.csv`, işlemden türeyen sütun yok).
- **Skor:** müşteri vektörü · ürün vektörü + ürün sapması.
- **Kayıp:** BPR; her adımda sıcak ürünlerden düzgün dağılımla yeni negatif (K20).
- **id_drop 0,2:** eğitimde ürünün kimlik kısmı %20 olasılıkla düşürülür; model özelliklere de dayanmayı
  öğrenir. Bu sayede eğitimde hiç satılmamış (cold) ürün yalnızca özellikleriyle puanlanabilir (S1, K39).
- **id kipinden farkı:** id kipinde ürün yalnızca kimlik gömmesidir; cold ürün puanlanamaz (−1e9, S2 Aşama 10'da).
  İkisi yan yana konunca ürün özelliklerinin katkısı ölçülür.

---

## 3. Yapılan koşular

| Oturum | Aşama | Paket | Pencere | Ayar | Seed | Koşu | Eğitim süresi (koşu başına) |
|:---|:---|:---|:---|:---|:---|:---|:---|
| 1 | 7 (ayar) | `hm-v1-tune` (%10) | val | baz, baz_tekrar + 4 varyant | 42 | 6 | ~3 dk (186–211 sn) |
| 2 | 8 (val + CV) | `hm-v1-ana` (%20) | val, cv1, cv2 | baz | 42, 43, 44 | 9 | 4–9 dk (264–529 sn) |
| 3 | 9 (test) | `hm-v1-ana` (%20) | test | baz, 5 epoch sabit | 42, 43, 44 | 3 | ~1,5 dk (88–90 sn) |

Toplam 18 koşu, yaklaşık 2,5–3 saat Kaggle süresi. Hiçbir koşu süre bütçesine (K24) takılmadı.

**Her koşuda doğrulanan (şablon otomatik yapar):** kesim kontrolü ve 3.000 örneğin bağımsız doğrulanması (K26);
epoch 0 kaybı ≈ ln 2 (0,692–0,694; K25); puanlayıcı sha256 `09fc22f7…` (K18); manifest alanları (K19:
`rules_version` 1.3, `sample_id`, `window_id`, protokol/hedef/havuz hash'leri); puanlayıcı alarmı hiçbir satırda
yok. Kod sürümü bütün koşularda aynı: şablon `3f63a9e3…`, model `50e6109f…`. Cihaz `cuda`.

---

## 4. Ayar taraması (Aşama 7, `hm-v1-tune`, val, seed 42)

`tuning/lightfm_hibrit_tuning.csv` (Bölüm 11 sütunları):

| Varyant | En iyi epoch | NDCG@10 | Recall@10 | Bazdan fark | Eşik | Aştı mı | Seçilen |
|:---|---:|---:|---:|---:|---:|:---|:---|
| **baz** | 2 | 0,00692 | 0,01004 | 0 | 0,001 | – | **evet** |
| baz_tekrar | 2 | 0,00692 | 0,01004 | 0 | 0,001 | hayır | |
| d128 | 2 | 0,00683 | 0,00996 | −0,00008 | 0,001 | hayır | |
| id_drop0.5 | 2 | 0,00684 | 0,00970 | −0,00008 | 0,001 | hayır | |
| l2_1e-5 | 2 | 0,00683 | 0,00980 | −0,00009 | 0,001 | hayır | |
| lr5e-3 | 2 | 0,00642 | 0,00934 | −0,00049 | 0,001 | hayır | |

**Yorum:**
- **Eşik (K32):** baz ve baz_tekrar birebir aynı çıktı (GPU'da bile deterministik), bu yüzden eşik alt sınır
  olan 0,001. Hiçbir varyant bazı geçmedi; dördü de bazdan biraz kötü. K33 doğrulamasına gerek kalmadı,
  **baz seçildi**.
- **Varyantlar arasında fark yok denecek kadar küçük** (lr5e-3 hariç hepsi bazın ±0,0001'i içinde). Modelin
  performansını sınırlayan şey bu ayarlar değil (bkz. bölüm 9).
- **Hepsinde en iyi epoch 2.** Model çok hızlı en iyi noktasına ulaşıyor, sonra doğrulama skoru düşüyor.
- Aynı pakette R2 = 0,01241: model %10 pakette de R2'nin altında.

---

## 5. Validation ve çapraz doğrulama (Aşama 8, `hm-v1-ana`, baz, 3 seed)

`next_distinct`, NDCG@10, ortalama ± std (3 seed). Referanslar aynı pencerenin `refs_{pencere}.csv`'sinden.

| Pencere | Kesim | Müşteri (n) | **LightFM hibrit** | R1 | R2 (W=14) | R3 | R4 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| cv1 | 2020-08-26 | 14.312 | **0,00669 ± 0,0001** | 0,00652 | 0,01153 | 0,01467 | 0,01549 |
| cv2 | 2020-09-02 | 13.354 | **0,00641 ± 0,0005** | 0,00590 | 0,01218 | 0,01563 | 0,01729 |
| val | 2020-09-09 | 12.548 | **0,00621 ± 0,0004** | 0,00533 | 0,01205 | 0,01467 | 0,01611 |
| test | 2020-09-16 | 11.991 | **0,00596 ± 0,0002** | 0,00528 | 0,01488 | 0,01593 | 0,01901 |

Tüm metrikler (T1; T3 = cold ürünler dahil tam havuz):

| Pencere | Görev | Kapsam | NDCG@10 | Recall@10 | Recall@20 | HitRate@10 | MRR@10 |
|:---|:---|:---|---:|---:|---:|---:|---:|
| cv1 | next_distinct | T1 | 0,00669 | 0,00992 | 0,01630 | 0,02478 | 0,00949 |
| cv1 | new_item | T1 | 0,00569 | 0,00835 | 0,01416 | 0,02117 | 0,00811 |
| cv1 | next_distinct | T3 | 0,00643 | 0,00943 | 0,01555 | 0,02433 | 0,00932 |
| cv2 | next_distinct | T1 | 0,00641 | 0,01013 | 0,01574 | 0,02316 | 0,00847 |
| cv2 | new_item | T1 | 0,00530 | 0,00847 | 0,01318 | 0,01837 | 0,00672 |
| cv2 | next_distinct | T3 | 0,00612 | 0,00957 | 0,01486 | 0,02268 | 0,00829 |
| val | next_distinct | T1 | 0,00621 | 0,00952 | 0,01460 | 0,02330 | 0,00828 |
| val | new_item | T1 | 0,00528 | 0,00811 | 0,01247 | 0,01970 | 0,00724 |
| val | next_distinct | T3 | 0,00597 | 0,00909 | 0,01395 | 0,02276 | 0,00809 |

**Yorum:**
- **Tutarlı:** dört pencerede NDCG@10 0,0060–0,0067 aralığında; seed'ler arası std ≤ 0,0005. Sonuç tek bir
  haftanın ya da seed'in şansı değil.
- **Her pencerede sıralama aynı:** R1 < LightFM < R2 < R3 < R4.
- Zamanla hafif bir düşüş var (cv1 0,0067 → test 0,0060), R1'de de benzer düşüş var: ileriki haftalarda genel
  (tüm zaman) popülerlik daha az işe yarıyor. Testte R2'nin sıçraması (0,0122 → 0,0149) son haftalarda
  trendin daha belirleyici olduğunu gösteriyor.

---

## 6. Sabit epoch (K35)

Her koşunun `params_seed*.json`'undaki en iyi epoch:

| Pencere | seed 42 | seed 43 | seed 44 |
|:---|---:|---:|---:|
| cv1 | 5 | 2 | 1 |
| cv2 | 2 | 4 | 12 |
| val | 7 | 6 | 9 |

**Karar:** birden çok seed olduğu için `e`'ye **9 değerin hepsi** girer (belge "hangi değerlerin girdiği
yazılır" diyor). `e = [1, 2, 2, 4, 5, 6, 7, 9, 12]`, alt medyan `sorted(e)[(9−1)//2]` = **5**.
(Önce her pencerenin seed medyanı alınsaydı `[2, 4, 7]` → 4 çıkardı.) Aynı yöntem bütün modellerde
kullanılmalıdır.

**En iyi epoch'un bu kadar dağınık olmasının sebebi:** öğrenme eğrisinde doğrulama skoru 1. epoch'tan itibaren
0,005–0,007 arasında yatay ve gürültülü (örnek: val seed 42'de epoch 1–12 arası 0,0052 / 0,0066 / 0,0057 /
0,0068 / 0,0062 / 0,0069 …). 5.000 müşterilik doğrulama örneğinde (K22) bu farklar gürültü düzeyinde; "en iyi"
epoch bu düzlükte rastgele bir noktaya düşüyor. Kayıp ise düzenli düşmeye devam ediyor (0,38 → 0,09): model
eğitim verisini ezberliyor ama genelleme artmıyor. Bu yüzden 1 ile 12 arasındaki herhangi bir epoch benzer
sonuç verir; 5 makul bir orta nokta.

---

## 7. Nihai test (Aşama 9)

Eğitim: 16 Eylül 2020 öncesinin tamamı (train + val), tam 5 epoch, ara değerlendirme ve erken durdurma yok,
son epoch puanlandı (K36). Her seed bir kez koşuldu.

| Görev | Kapsam | n | NDCG@10 | Recall@10 | Recall@20 | HitRate@10 | MRR@10 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| next_distinct | **T1** | 11.991 | **0,00596 ± 0,0002** | 0,00947 ± 0,0004 | 0,01505 ± 0,0001 | 0,02218 ± 0,0008 | 0,00772 ± 0,0004 |
| new_item | T1 | 11.847 | 0,00478 ± 0,0002 | 0,00761 ± 0,0004 | 0,01238 ± 0,0003 | 0,01823 ± 0,0010 | 0,00627 ± 0,0003 |
| next_distinct | T3 | 12.310 | 0,00573 ± 0,0002 | 0,00904 ± 0,0004 | 0,01435 ± 0,0002 | 0,02161 ± 0,0008 | 0,00752 ± 0,0004 |
| new_item | T3 | 12.169 | 0,00457 ± 0,0002 | 0,00723 ± 0,0004 | 0,01177 ± 0,0003 | 0,01775 ± 0,0010 | 0,00611 ± 0,0003 |

Seed bazında `next_distinct` T1 NDCG@10: 0,00574 / 0,00607 / 0,00608.

**Somut anlamı:** müşterilerin ~%2,2'sinde ilk 10 öneriden en az biri o hafta gerçekten satın alındı
(HitRate@10). Satın alınan ürünlerin ~%1,5'i ilk 20 öneride (Recall@20). Havuzda ~93 bin ürün olduğu düşünülünce
rastgele öneriden çok iyi (rastgele Recall@20 ≈ 0,0002), ama basit kurallardan kötü.

---

## 8. Kırılımlar (test, `next_distinct`, T1, 3 seed ortalaması)

### 8.1 Tekrar ve yeni alım

| Hedef türü | n | NDCG@10 | Recall@10 | HitRate@10 |
|:---|---:|---:|---:|---:|
| Tekrar (müşterinin daha önce aldığı ürün) | 620 | **0,0540** | 0,1015 | 0,1059 |
| Yeni (müşterinin daha önce almadığı ürün) | 11.847 | 0,0045 | 0,0072 | 0,0172 |

Model, müşterinin **daha önce aldığı** bir ürünü tekrar almasını ~12 kat daha iyi yakalıyor. Müşteri vektörü
eğitimde aldığı ürünlerin vektörlerine yaklaştığı için bu ürünler müşterinin öneri listesinde üste çıkıyor.
Hedeflerin büyük çoğunluğu (~%95) yeni ürün olduğu için genel skoru belirleyen düşük olan ikinci satır.

### 8.2 Geçmiş uzunluğu (eğitimdeki alışveriş günü sayısı)

| Alışveriş günü | n | NDCG@10 | Recall@10 | HitRate@10 |
|:---|---:|---:|---:|---:|
| 1 | 646 | 0,0080 | 0,0122 | 0,0274 |
| 2–4 | 1.615 | 0,0071 | 0,0114 | 0,0219 |
| 5–9 | 2.309 | 0,0053 | 0,0091 | 0,0225 |
| 10–19 | 3.359 | 0,0073 | 0,0117 | 0,0272 |
| 20+ | 4.062 | **0,0045** | 0,0067 | 0,0172 |

Beklenenin tersine, **en çok alışveriş yapan müşteriler (20+ gün) en kötü sonucu alıyor.** Çok alışveriş yapan
müşterinin zevki geniş ve zaman içinde değişiyor; tek bir müşteri vektörü iki yıllık alışverişin ortalamasını
temsil ettiği için o müşterinin *şu anki* ilgisini kaçırıyor. Az geçmişi olan müşterilerde model fiilen popüler
ürünleri öneriyor ve bu onlar için daha isabetli. (Kova tanımı ekip kararıdır; AGENTS.md "Ekip kararları" madde 1.)

---

## 9. Popülerlik yanlılığı (test, top-10 öneriler)

| Görev / kapsam | Kapsama@10 | İlk-100 payı | Kova 1 | Kova 2 | Kova 3 | Kova 4 | Kova 5 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| next_distinct / T1 | 0,066 | 0,476 | **0,775** | 0,113 | 0,056 | 0,036 | 0,020 |
| next_distinct / T3 | 0,059 | 0,474 | 0,774 | 0,113 | 0,056 | 0,037 | 0,020 |

(Kovalar: havuz satış sayısına göre sıralanıp birikimli satış payı %20/40/60/80 sınırlarıyla bölünür; kova 1 =
satışların ilk %20'sini oluşturan az sayıdaki en popüler ürün.)

- Önerilerin **%78'i kova 1'den**; oysa tanım gereği gerçek satışların yalnızca %20'si o kovadan. Model en
  popüler ürünleri ~4 kat fazla öneriyor.
- Önerilerin **%48'i en çok satan 100 üründen**.
- Bütün müşterilere toplam önerilen farklı ürün sayısı havuzun yalnızca **%6,6'sı** (~6.100 / 92.769 ürün).

---

## 10. Sonuçlar neden böyle? (yorum)

**1. Zaman sinyali yok.** H&M verisinde iki güçlü sinyal var: **yakın dönem trendi** (moda haftadan haftaya
değişir; yeni koleksiyon, sezon, kampanya) ve **müşterinin kendi son alışverişleri**. LightFM ikisini de
görmüyor: 2 yıllık bütün alışverişleri aynı ağırlıkla öğreniyor (iki yıl önceki satış = geçen haftaki satış)
ve müşteriyi tek, zamandan bağımsız bir vektörle temsil ediyor. R2 (yalnızca son 14 günün çok satanları) bu
yüzden LightFM'in ~2,5 katı. Aynı etki ALS'de de görüldü: yakın dönem ağırlığı (τ) kaldırılınca ALS'nin skoru
yarıya düşüyor.

**2. Model popülerliğe çöküyor.** BPR, düzgün dağılımla çekilen negatiflerle eğitilince, "popüler ürün > rastgele
ürün" ayrımını öğrenmek kaybı en hızlı düşüren yol. Model bunu 1–2 epoch'ta öğreniyor (en iyi epoch'un erken
gelmesi), sonra kaybı müşteriye özgü ayrıntıları ezberleyerek düşürmeye devam ediyor ama bu, gelecek haftayı
tahmine yansımıyor (doğrulama düzlüğü). Popülerlik yanlılığı tablosu (%78 kova 1) bunun doğrudan izi. Model
R1'i (tüm zaman popülerliği) geçiyor çünkü popülerliği müşteri ve ürün özelliklerine göre biraz kişiselleştiriyor;
ama yakın dönem popülerliğine (R2) erişemiyor.

**3. Müşterinin geçmişi zayıf kullanılıyor.** R3/R4 müşterinin geçmiş ürünlerini doğrudan öne koyuyor ve en güçlü
referanslar. LightFM bu bilgiyi yalnızca müşteri vektörü üzerinden dolaylı kullanıyor: tekrar alımlarda iyi
(NDCG 0,054), ama geçmiş ürünleri R4 kadar sistematik öne çıkarmıyor. Uzun geçmişli müşterilerde tek vektörün
yetersizliği (bölüm 8.2) aynı sorunun başka bir yüzü.

**4. Ayarlar sınırlayıcı değil.** Altı ayar birbirinin ±0,0005'i içinde. Boyutu iki katına çıkarmak, öğrenme
oranını ya da düzenlileştirmeyi değiştirmek sonucu değiştirmiyor; darboğaz modelin girdisinde (zaman ve sıra
bilgisi yok), parametrelerde değil.

**Bu sonuç kabul edilir mi?** Evet, **karşılaştırma modeli (baseline) olarak**. Projenin sorusu "LightFM iyi
mi?" değil, "graf ve dizi modelleri klasik modellere göre ne kazandırıyor?". LightFM alt çıtayı koyuyor ve
bulgu açık: *zamandan bağımsız klasik işbirlikçi filtreleme, H&M'de basit yakın dönem kurallarını geçemiyor.*
Bu, son alışveriş sırasını kullanan dizi modellerinin (SASRec, BERT4Rec, SR-GNN) ve yakın geçmişi ağırlıklayan
Two-Tower'ın motivasyonudur. Sonuç dürüst ve temiz bir protokolle elde edildi; şişirilmiş bir sayıdan daha
değerli.

**Yapılmayacak olan:** test sonucunu görüp ayarı ya da modeli değiştirip yeniden koşmak (K36). İyileştirme
denenirse (zaman ağırlıklı kayıp, popülerliğe göre negatif örnekleme, son N haftayla eğitim) raporda **sonradan
yapılmış ek deney** olarak ayrı yazılır, ana tabloya girmez.

---

## 11. Sınırlamalar ve açık işler

- **Cold-start henüz ölçülmedi.** T3 (tam havuz) T1'e çok yakın (0,00573 vs 0,00596), ama bu tek başına
  "cold-start iyi çalışıyor" demek değil: test hedeflerinin yalnızca ~%5,6'sı cold ürün, T3 ağırlıkla sıcak
  hedeflerden oluşuyor. Cold ürünlerdeki başarı **T2** ile ölçülür (Aşama 10; puanlayıcıda T2 kapsamı henüz yok).
  S1'in (bu model) S2'ye (id kipi + komşu vektörü) karşı değeri orada görülecek.
- **Anlamlılık:** R1'e karşı fark küçük (+0,0007). Farkın anlamlı olup olmadığını bootstrap (K37, Aşama 9)
  gösterecek; girdi `per_user_metrics_seed*.parquet`.
- **%20 örneklem:** sonuçlar `hm-v1` (274.008 müşteri) içindir; tam veriye genellenmez (K52, K54).
- **Belgenin tanımlamadığı, ekipçe karara bağlanan noktalar** (AGENTS.md "Ekip kararları"): geçmiş uzunluğu ve popülerlik kovaları, LightFM batch 8192 + Adam (belge
  tanımlamıyor), LightFM tek ayar bütçesi (id kipi hibritte seçilen ayarla koşar). Bunlar değişirse kırılım
  tabloları tahmin dosyalarından yeniden üretilir; ana metrikler etkilenmez.
- **Sıradaki:** LightFM id kipi (`KIP = "id"`, `baz`, val/cv1/cv2 × 3 seed, kendi sabit epoch'u, test).

---

## 12. Yeniden üretme

1. Not defteri: `kaggle_pasteable/HM_LightFM_kaggle.py` (şablon `3f63a9e3…` ve model `50e6109f…` gömülü).
2. Oturum ayarları ve Hücre 2 döngüleri: `kaggle_pasteable/kosular/HM_LightFM_hibrit_kosulari.py`.
3. Girdiler: `hm-v1-tune`, `hm-v1-ana` (puanlayıcı `09fc22f7…`).
4. Çıktı düzeni: `results/hm-v1-tune/lightfm_hibrit/val/{varyant}/`, `results/hm-v1/lightfm_hibrit/{cv1,cv2,val,test}/baz/`,
   `tuning/lightfm_hibrit_tuning.csv`.

Aynı kod ve seed'le baz ve baz_tekrar birebir aynı çıktı; aynı ayarla koşu tekrarlanırsa sonuçlar aynı gelir.
