# Klasik modellerin karşılaştırması: ALS, LightFM hibrit, MLP

> **Eski dosya (1. bulgu, eski K31 sabit tarama: baz + 4 varyant); kullanılmaz, yalnızca kayıt.** Ayar artık Optuna
> ile baştan yapılıyor (AGENTS.md "Ekip kararları" madde 10). Bu belgedeki sayılar yeni sonuçlarla aynı tabloya
> konmaz; Optuna koşuları bu testler görüldükten sonra başladı. Bkz. `eski_dosyalar/README.md`.

Üç klasik modelin (Aşama 7-9 tamamlanmış) aynı protokolle alınmış sonuçlarının yan yana karşılaştırması.
Ayrıntı ve model başına yorum: [`ALS.md`](ALS.md), [`LIGHTFM_HIBRIT.md`](LIGHTFM_HIBRIT.md), [`MLP.md`](MLP.md).
Bütün sayılar `hm-v1` (%20 örneklem) paketinden, ana ölçüt `next_distinct` görevi, T1 (sıcak havuz), NDCG@10.
Nihai sonuç test penceresidir (K36); val/CV seçimin ve tutarlılığın kanıtıdır.

**Referanslar (K38), öğrenmeyen basit kurallar:** R1 = eğitim dönemindeki toplam satışa göre en popüler ürünler
(herkese aynı liste). R2 = son 14 günün en popülerleri (herkese aynı; W = 14 val'de seçildi). R3 = müşterinin daha
önce aldığı ürünler (R2 popülerliğine göre sıralı; `next_distinct`'te son sepet çıkarılır), liste dolmazsa R2.
R4 = ilk 2 sıra müşterinin geçmişinden, kalanı R2. Bir model bu kuralları geçemiyorsa öğrenmesi bir şey
kazandırmıyor demektir.

---

## 1. Üç model nedir?

| | ALS | LightFM hibrit | MLP (ek model) |
|:---|:---|:---|:---|
| Belgedeki yeri | Bölüm 3, model 1 | Bölüm 3, model 2 | Bölüm 3 dışı, danışman isteği (Ekip kararları madde 9) |
| Fikir | Müşteri-ürün matrisini iki küçük matrise ayırır (matris çarpanlarına ayırma) | Müşteri ve ürün vektörlerinin iç çarpımı; ürün vektörü özelliklerden de kurulur | LightFM hibritle aynı vektörler; iç çarpım yerine öğrenilen bir sinir ağı |
| Skor | müşteri · ürün | müşteri · ürün + ürün sapması | MLP([müşteri ; ürün]) + ürün sapması |
| Ürün bilgisi | yalnızca kimlik | kimlik + ürün tipi, departman, bölüm, renk, desen | LightFM ile aynı |
| **Zaman bilgisi** | **var:** yakın alışverişlere üstel ağırlık, `w = exp(−yaş_gün / τ)`, τ = 28 gün | yok (iki yıllık geçmiş eşit ağırlıkta) | yok |
| Eğitim | kapalı form, 3 iterasyon (epoch yok) | BPR kaybı, Adam, erken durdurma | BPR kaybı, Adam, erken durdurma, dropout |
| Cold ürün (hiç satılmamış) | puanlayamaz (S2 Aşama 10'da) | özelliklerle puanlar (S1) | özelliklerle puanlar (S1) |
| Seçilen ayar | baz (f128, α 10, τ 28) | baz (d64, lr 2e-3, L2 1e-4, id_drop 0,2) | baz (d64, [128, 64], dropout 0,2) |
| Sabit epoch (K35) | gerekmez | 5 | 20 |
| Donanım | Kaggle CPU | Kaggle GPU (T4) | yerel GPU (RTX 4060) |

LightFM hibrit ile MLP'nin tek farkı skor fonksiyonudur; bu ikisi yan yana konunca "iç çarpım yerine sinir ağı
ne kazandırır?" sorusu doğrudan ölçülür. ALS ile diğer ikisi arasındaki en önemli fark ise **zaman bilgisidir**.

---

## 2. Ana sonuç: test (3 seed ortalaması ± std)

| Model | NDCG@10 | Recall@10 | Recall@20 | HitRate@10 | MRR@10 |
|:---|---:|---:|---:|---:|---:|
| **ALS** | **0,01917 ± 0,0006** | **0,02816** | **0,03997** | **0,05707** | **0,02410** |
| LightFM hibrit | 0,00596 ± 0,0002 | 0,00947 | 0,01505 | 0,02218 | 0,00772 |
| MLP | 0,00559 ± 0,0002 | 0,00867 | 0,01566 | 0,02121 | 0,00755 |
| R1 (tüm zaman popülerliği) | 0,00528 | | | | |
| R2 (son 14 günün popülerliği) | 0,01488 | | | | |
| R3 (müşterinin daha önce aldığı ürünler, popülerliğe göre; boş kalan yer R2) | 0,01593 | | | | |
| R4 (ilk 2 sıra müşterinin geçmişinden, kalan 8 sıra R2) | 0,01901 | | | | |

**Sıralama (test, NDCG@10):** R1 0,00528 < MLP 0,00559 < LightFM 0,00596 < R2 0,01488 < R3 0,01593 < R4 0,01901
≈ ALS 0,01917.

- **ALS, LightFM ve MLP'nin ~3,2-3,4 katı.** Müşterilerin %5,7'sinde ilk 10 öneriden biri o hafta satın alındı;
  LightFM'de %2,2, MLP'de %2,1.
- **ALS en güçlü referansla (R4) başa baş.** Fark +0,0002; üç seed'in ikisi R4'ün altında, biri üstünde.
- **LightFM ve MLP yalnızca R1'i geçiyor** (+0,0007 ve +0,0003); yakın dönem popülerliğinin (R2) yaklaşık
  %40'ında kalıyorlar.
- Diğer görev ve kapsamlarda sıralama aynı (NDCG@10): `new_item` T1 ALS 0,01573 / LightFM 0,00478 / MLP 0,00461;
  `next_distinct` T3 (cold dahil tam havuz) ALS 0,01846 / LightFM 0,00573 / MLP 0,00535.

---

## 3. Pencereler boyunca (NDCG@10, 3 seed ortalaması)

| Pencere | ALS | LightFM hibrit | MLP | R1 | R2 | R3 | R4 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| cv1 | **0,01657** | 0,00669 | 0,00781 | 0,00652 | 0,01153 | 0,01467 | 0,01549 |
| cv2 | **0,01753** | 0,00641 | 0,00741 | 0,00590 | 0,01218 | 0,01563 | 0,01729 |
| val | **0,01853** | 0,00621 | 0,00674 | 0,00533 | 0,01205 | 0,01467 | 0,01611 |
| test | **0,01917** | 0,00596 | 0,00559 | 0,00528 | 0,01488 | 0,01593 | 0,01901 |

- **ALS dört pencerede de en iyi model** ve R1-R3'ü her pencerede açıkça geçiyor. R4'ü val (+0,0024) ve cv1'de
  (+0,0011) geçiyor; cv2'de az üstünde (+0,0002), testte başa baş.
- **ALS zamanla iyileşiyor** (cv1 0,0166 → test 0,0192); LightFM ve MLP ise düşüyor (MLP −%28, LightFM −%11).
  Testte yakın dönem trendi güçleniyor (R2 0,0121 → 0,0149); zaman ağırlığı olan ALS bunu yakalıyor, diğer ikisi
  yakalayamıyor.
- **MLP ile LightFM yer değiştiriyor:** val/CV'de MLP biraz önde (+0,0005 ile +0,0011), testte biraz geride
  (−0,0004). Fark küçük; anlamlı olup olmadığını bootstrap (K37) gösterecek.

---

## 4. Ayar taraması (Aşama 7, `hm-v1-tune`, 6 koşu)

| Model | baz = baz_tekrar | Eşik (K32) | Eşiği aşan | K33 (3 seed) | Seçilen |
|:---|:---|---:|:---|:---|:---|
| ALS | evet (0,016261) | 0,001 | f256 (+0,00111) | f256 ortalamada +0,00069 < 0,001, geçmedi | baz |
| LightFM hibrit | evet (0,00692) | 0,001 | yok | gerekmedi | baz |
| MLP | evet (0,00673) | 0,001 | yok | gerekmedi | baz |

Üç modelde de aynı seed iki koşuda birebir aynı sonucu verdi (CPU ve GPU'da deterministik), bu yüzden eşik alt
sınır 0,001. **Ayarların etkisi küçük:** LightFM'de altı ayar ±0,0005, MLP'de 0,0067-0,0072 aralığında. ALS'de tek
büyük etki zaman ağırlığı: τ kaldırılınca skor %34 düşüyor (0,0163 → 0,0108).

---

## 5. Kırılımlar (test, `next_distinct`, T1, 3 seed ortalaması)

### 5.1 Tekrar ve yeni alım (NDCG@10)

| Hedef türü | n | ALS | LightFM hibrit | MLP |
|:---|---:|---:|---:|---:|
| Tekrar (müşterinin daha önce aldığı ürün) | 620 | **0,1970** | 0,0540 | 0,0486 |
| Yeni (müşterinin daha önce almadığı ürün) | 11.847 | **0,0132** | 0,0045 | 0,0043 |

ALS tekrar alımları LightFM ve MLP'nin ~3,6-4 katı, yeni ürünleri ~3 katı daha iyi yakalıyor. Hedeflerin ~%95'i yeni
ürün olduğu için genel skoru ikinci satır belirliyor; ALS'nin üstünlüğü yalnızca tekrar alımlardan gelmiyor.

### 5.2 Geçmiş uzunluğu (eğitimdeki alışveriş günü sayısı; NDCG@10)

| Alışveriş günü | n | ALS | LightFM hibrit | MLP |
|:---|---:|---:|---:|---:|
| 1 | 646 | 0,0159 | 0,0080 | 0,0068 |
| 2-4 | 1.615 | 0,0196 | 0,0071 | 0,0071 |
| 5-9 | 2.309 | 0,0177 | 0,0053 | 0,0055 |
| 10-19 | 3.359 | 0,0213 | 0,0073 | 0,0068 |
| 20+ | 4.062 | 0,0185 | **0,0045** | **0,0039** |

LightFM ve MLP'de **en çok alışveriş yapan müşteriler (20+ gün) en kötü sonucu alıyor**: zamandan bağımsız tek bir
müşteri vektörü iki yıllık, değişen bir geçmişi ortalıyor. ALS'de bu düşüş yok; yakın alışverişlere ağırlık verdiği
için uzun geçmişli müşterinin şu anki ilgisini daha iyi yakalıyor.

---

## 6. Popülerlik yanlılığı (test, top-10 öneriler, 3 seed ortalaması)

| Model | Kapsama@10 | İlk-100 payı | Kova 1 (en popüler) | Kova 2 | Kova 3 | Kova 4 | Kova 5 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| ALS | 0,019 | **0,166** | **0,419** | 0,173 | 0,216 | 0,161 | 0,031 |
| LightFM hibrit | 0,066 | 0,476 | 0,775 | 0,113 | 0,056 | 0,036 | 0,020 |
| MLP | 0,054 | 0,574 | 0,820 | 0,090 | 0,041 | 0,025 | 0,023 |

(Kovalar: havuz satış sayısına göre sıralanıp birikimli satış payı %20/40/60/80 sınırlarıyla bölünür; kova 1 =
satışların ilk %20'sini oluşturan az sayıdaki en popüler ürün. Tam dengeli bir model her kovadan ~%20 önerir.)

- **LightFM ve MLP popülerliğe çöküyor:** önerilerin %78-82'si en popüler kovadan, %48-57'si en çok satan 100
  üründen. MLP bu konuda LightFM'den de uç.
- **ALS çok daha dengeli:** önerilerin %42'si kova 1'den, yalnızca %17'si en çok satan 100 üründen; kova 2-4'ten
  de önemli pay öneriyor.
- **Ama ALS'nin kapsaması en düşük (%1,9, ~1.800 ürün):** bütün müşterilere toplamda daha az farklı ürün öneriyor.
  Olası açıklama: zaman ağırlığı, tüm zamanların en çok satanları yerine son haftalarda alınan dar bir ürün
  kümesini öne çıkarıyor (ölçülmedi). Yani ALS "en popüler 100 ürün"e değil "şu an alınanlar"a yöneliyor.

---

## 7. Ne öğrendik?

1. **Zaman bilgisi en önemli fark.** Aynı ailedeki klasik modeller arasında yakın dönem alışverişlere ağırlık veren
   tek model ALS; ve hem diğer iki modeli ~3 kat geçiyor hem de en güçlü referansla (R4) başa baş. ALS'nin kendi
   ayar taramasında da zaman ağırlığını kaldırmak skoru %34 düşürüyor. H&M'de moda haftadan haftaya değiştiği için
   "ne zaman alındı" bilgisi "ne alındı" kadar önemli.
2. **İç çarpım yerine sinir ağı koymak sonucu değiştirmiyor.** MLP, LightFM hibritle aynı girdi ve eğitimle ona çok
   yakın (testte −0,0004, val/CV'de +0,0005 ile +0,0011); popülerlik yanlılığı ise daha güçlü. Darboğaz skor
   fonksiyonunda değil, **girdide** (zaman ve sıra bilgisi yok).
3. **Zamandan bağımsız modeller popülerliğe çöküyor.** BPR + düzgün negatif örnekleme "popüler ürün > rastgele ürün"
   ayrımını ödüllendiriyor; LightFM ve MLP bunu öğrenip tüm zaman popülerliğini (R1) biraz kişiselleştiriyor ama
   yakın dönem popülerliğine (R2) erişemiyor.
4. **Ayarlar sınırlayıcı değil.** Üç modelde de baz seçildi; boyut, öğrenme oranı, derinlik ya da dropout eşiği
   aşan bir fark yaratmadı (ALS'deki f256 3 seed doğrulamasında elendi).
5. **Projenin sorusu için anlamı:** Bu üç model "graf ve dizi modelleri klasik modellere göre ne kazandırıyor?"
   sorusunun alt çıtasıdır. Çıta ALS ile R4 düzeyinde (0,019). Müşterinin alışveriş **sırasını** kullanan dizi
   modelleri (SASRec, BERT4Rec, SR-GNN) ve yakın geçmişi ağırlıklayan Two-Tower'ın bu çıtayı geçip geçmediği
   sıradaki karşılaştırmadır. "Neden graf?" sorusu sonuçlardan yazılır, önceden iddia edilmez (K54).

---

## 8. Sınırlamalar

- **Anlamlılık henüz test edilmedi.** ALS-R4 (+0,0002) ve MLP-LightFM (−0,0004) farkları seed yayılmasıyla aynı
  büyüklükte; müşteri düzeyinde bootstrap (K37, Aşama 9) yapılınca kesinleşecek. ALS'nin LightFM ve MLP'ye karşı
  ~3 kat farkı ise gürültünün çok üstünde.
- **Testler dondurmadan önce koşuldu.** ALS ve MLP testi danışmanın isteğiyle 28 Kasım'da, LightFM hibrit testi 27
  Kasım'da, 3 Aralık dondurmasından önce koşuldu. Üçünde de ayar ve sabit epoch test görülmeden belirlenmişti ve
  testten sonra hiçbir şey değiştirilmedi (K36). LightFM hibritin sabit epoch'u için testten önce ayrı bir kayıt
  yok (AGENTS.md "Ekip kararları" madde 8).
- **Cold-start ölçülmedi.** Hiç satılmamış ürünlerdeki başarı T2 kapsamıyla ve ALS için S2 desteğiyle Aşama 10'da
  ölçülecek. T3 sayıları ağırlıkla sıcak hedeflerden oluşur.
- **Farklı donanım.** Modeller farklı makinelerde koşuldu (Kaggle CPU, Kaggle T4, RTX 4060); her model kendi
  koşularının hepsini aynı makinede yaptı. Sonuçlar deterministik, süreler karşılaştırılamaz.
- **%20 örneklem.** Sonuçlar `hm-v1` (274.008 müşteri, test 11.991 hedef müşteri) içindir; tam veriye genellenmez
  (K52, K54).
- ALS'nin kırılım ve popülerlik yanlılığı sayıları (bölüm 5-6) ALS'nin Kaggle test çıktısındaki `groups_seed*.csv`
  ve `popbias_seed*.csv` dosyalarından hesaplandı; `ALS.md`'de bu tablolar yoktur.
