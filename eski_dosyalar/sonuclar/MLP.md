# MLP: sonuçlar ve yorum

> **Eski dosya (1. bulgu, eski K31 sabit tarama: baz + 4 varyant); kullanılmaz, yalnızca kayıt.** Ayar artık Optuna
> ile baştan yapılıyor (AGENTS.md "Ekip kararları" madde 10). Bu belgedeki sayılar yeni sonuçlarla aynı tabloya
> konmaz; Optuna koşuları bu testler görüldükten sonra başladı. Bkz. `eski_dosyalar/README.md`.

Danışmanın istediği ek klasik model (NCF-tarzı MLP); Bölüm 3'teki 8 modelin dışında, **ek model** olarak
raporlanır (kurallar değişmez). Ayar taraması (Aşama 7), validation + çapraz doğrulama (Aşama 8) ve nihai test
(Aşama 9) tamamlandı. Bütün koşular ortak şablonla (`hm_model/sablon.py`) ve tek puanlayıcıyla (K18), **yerelde
tek makinede** (RTX 4060 dizüstü GPU, Windows; K47) yapıldı. Koşu betiği:
[`kaggle_pasteable/kosular/HM_MLP_kosulari.py`](../kaggle_pasteable/kosular/HM_MLP_kosulari.py).

Sonuç dosyaları (`results/`, `tuning/`, koşu günlükleri) repoda değildir; ağırlık dosyaları (`best_*.pt`) hariç
Kaggle Dataset olarak ekiple paylaşılır. Bu belgedeki her sayı o dosyalardan hesaplandı.

---

## 1. Kısa özet

| | Değer |
|:---|:---|
| Seçilen ayar | `baz` (d64, katmanlar [128, 64], dropout 0,2, lr 2e-3, L2 1e-4, id_drop 0,2, BPR, batch 8192, Adam) |
| Sabit epoch (K35) | 20 |
| **Test, `next_distinct`, T1, NDCG@10** | **0,00559 ± 0,0002** (3 seed) |
| Test, `next_distinct`, T1, Recall@10 | 0,00867 ± 0,0006 |
| Test, `new_item`, T1, Recall@10 | 0,00740 ± 0,0004 |
| Referanslarla (test, NDCG@10) | R1 0,00528 < **MLP 0,00559** < LightFM hibrit 0,00596 < R2 0,01488 < R3 0,01593 < R4 0,01901 ≈ ALS 0,01917 |

**Bir cümleyle:** MLP, LightFM hibritle aynı girdiyi kullanıp iç çarpımın yerine öğrenilen bir ağ koyuyor;
val/cv1/cv2'de LightFM'in ve R1'in biraz üstünde, testte LightFM'in biraz altında ve R1'e çok yakın. İki model
birbirine yakın; ikisi de yakın dönem popülerliğinin (R2) ve müşterinin kendi geçmişini kullanan kuralların
(R3, R4) çok altında. **İç çarpım yerine MLP koymak sonucu anlamlı biçimde değiştirmiyor.**

---

## 2. Model

LightFM hibritle (model 2) **aynı girdi ve eğitim düzeni**; tek fark skor fonksiyonu. Böylece "iç çarpım yerine
MLP ne kazandırır?" sorusu doğrudan ölçülür.

- **Müşteri:** kimlik gömmesi (d = 64).
- **Ürün:** kimlik gömmesi + ürün tipi + departman + bölüm + renk grubu + desen gömmelerinin toplamı
  (`item_static` `*_idx`; K12/K14: yalnızca `articles.csv`). LightFM hibritle aynı.
- **Skor:** `MLP([müşteri ; ürün])` + ürün sapması. MLP: 128 → 64 gizli birim (ReLU + dropout 0,2), tek çıktı
  (NCF'nin MLP kolu). LightFM'de bu yer müşteri · ürün iç çarpımıdır.
- **Kayıp:** BPR, her adımda sıcak ürünlerden düzgün dağılımla yeni negatif (K20); batch 8192, Adam (LightFM'le
  aynı ekip kararı).
- **Düzenlileştirme:** L2 1e-4 (LightFM gibi) yalnızca batch'teki gömmelere; MLP ağırlıklarını dropout düzenler.
- **id_drop 0,2 ve cold (S1, K39):** eğitimde ürünün kimlik kısmı %20 olasılıkla düşer; eğitimde hiç satılmamış
  ürün yalnızca özellikleriyle puanlanır.
- **Deterministik:** `torch.use_deterministic_algorithms(True)` ve cuBLAS çalışma alanı ayarı; aynı seed GPU'da
  birebir aynı sonucu verir (baz = baz_tekrar, bölüm 4). Dropout yalnızca eğitimde açık, puanlama eval kipinde.
- **Puanlama:** ilk katman müşteri ve ürün kısmına ayrılır, ürün kısmı bir kez hesaplanır, ürünler parça parça
  işlenir (GPU belleği < 1 GB); tek seferde puanlamayla aynı sonucu verdiği birim testte doğrulanır.

---

## 3. Yapılan koşular

| Oturum | Aşama | Paket | Pencere | Ayar | Seed | Koşu | Eğitim süresi (koşu başına) |
|:---|:---|:---|:---|:---|:---|:---|:---|
| 1 | 7 (ayar) | `hm-v1-tune` (%10) | val | baz, baz_tekrar + 4 varyant | 42 | 6 | 9–24 dk (537–1.449 sn) |
| 2 | 8 (val + CV) | `hm-v1` (%20) | val, cv1, cv2 | baz | 42, 43, 44 | 9 | 12–34 dk (739–2.069 sn) |
| 3 | 9 (test) | `hm-v1` (%20) | test | baz, 20 epoch sabit | 42, 43, 44 | 3 | ~6,5 dk (379–387 sn) |

Toplam 18 koşu, aynı makinede. Hiçbir koşu süre bütçesine (K24: ayar 90 dk, seed 150 dk) takılmadı; en uzunu
katman3 (24 dk) ve cv2 seed 44 (34 dk eğitim, 37 dk toplam).

**Her koşuda doğrulanan (şablon otomatik yapar):** kesim kontrolü ve bağımsız örnek doğrulaması (K26); epoch 0
kaybı ≈ ln 2 (ayar ve val/CV koşularında 0,692–0,697; K25); puanlayıcı sha256 `09fc22f7…` (K18); manifest
alanları (K19: `rules_version` 1.3, `sample_id`, `window_id`, protokol/hedef/havuz hash'leri); puanlayıcı alarmı
hiçbir satırda yok. Kod sürümü bütün koşularda aynı: şablon `3f63a9e3…`, model `e0257239…`. Cihaz `cuda`.
Kütüphaneler: Python 3.12.10, torch 2.14.1+cu126, polars 2.2.0, numpy 2.5.5.

---

## 4. Ayar taraması (Aşama 7, `hm-v1-tune`, val, seed 42)

`tuning/mlp_tuning.csv` (Bölüm 11 sütunları):

| Varyant | En iyi epoch | NDCG@10 | Recall@10 | Bazdan fark | Eşik | Aştı mı | Seçilen |
|:---|---:|---:|---:|---:|---:|:---|:---|
| **baz** | 18 | 0,00673 | 0,01043 | 0 | 0,001 | – | **evet** |
| baz_tekrar | 18 | 0,00673 | 0,01043 | 0 | 0,001 | hayır | |
| lr5e-3 | 18 | 0,00723 | 0,01030 | +0,00049 | 0,001 | hayır | |
| d128 | 17 | 0,00722 | 0,01056 | +0,00049 | 0,001 | hayır | |
| katman3 ([256, 128, 64]) | 39 | 0,00692 | 0,01011 | +0,00019 | 0,001 | hayır | |
| dropout0.5 | 15 | 0,00692 | 0,01037 | +0,00018 | 0,001 | hayır | |

**Yorum:**
- **Eşik (K32):** baz ve baz_tekrar birebir aynı (GPU'da deterministik), eşik alt sınır olan 0,001. Dört
  varyant da bazdan biraz iyi ama hiçbiri eşiği aşmadı; K33 doğrulamasına gerek kalmadı, **baz seçildi**.
  Fark eşiğin yarısından küçük; tek seed'de (5.000 müşterilik doğrulama örneği, K22) bu düzey gürültü içinde.
- **Varyantlar dar bir aralıkta** (0,0067–0,0072). Boyut, öğrenme oranı, derinlik ve dropout performansı
  sınırlayan şey değil (bkz. bölüm 10).
- **En iyi epoch LightFM'den çok daha geç** (LightFM'de hepsi 2; MLP'de 15–39). MLP en iyi noktasına daha geç
  ulaşıyor; olası sebepler küçük başlatılan çıktı katmanı ve dropout (ölçülmedi).
- Aynı pakette R1 = 0,00495, R2 = 0,01241: MLP %10 pakette de R1'in üstünde, R2'nin altında.

---

## 5. Validation ve çapraz doğrulama (Aşama 8, `hm-v1`, baz, 3 seed)

`next_distinct`, T1, NDCG@10, ortalama ± std (3 seed). Referanslar aynı pencerenin referans dosyalarından;
LightFM hibrit ve ALS kendi raporlarından ([LIGHTFM_HIBRIT.md](LIGHTFM_HIBRIT.md), [ALS.md](ALS.md)).

| Pencere | Kesim | Müşteri (n) | **MLP** | LightFM hibrit | R1 | R2 (W=14) | R3 | R4 |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| cv1 | 2020-08-26 | 14.312 | **0,00781 ± 0,0002** | 0,00669 | 0,00652 | 0,01153 | 0,01467 | 0,01549 |
| cv2 | 2020-09-02 | 13.354 | **0,00741 ± 0,0003** | 0,00641 | 0,00590 | 0,01218 | 0,01563 | 0,01729 |
| val | 2020-09-09 | 12.548 | **0,00674 ± 0,0005** | 0,00621 | 0,00533 | 0,01205 | 0,01467 | 0,01611 |
| test | 2020-09-16 | 11.991 | **0,00559 ± 0,0002** | 0,00596 | 0,00528 | 0,01488 | 0,01593 | 0,01901 |

Seed bazında NDCG@10: cv1 0,00799 / 0,00771 / 0,00772; cv2 0,00763 / 0,00747 / 0,00713; val 0,00700 /
0,00618 / 0,00704.

Tüm metrikler (T1; T3 = cold ürünler dahil tam havuz):

| Pencere | Görev | Kapsam | NDCG@10 | Recall@10 | Recall@20 | HitRate@10 | MRR@10 |
|:---|:---|:---|---:|---:|---:|---:|---:|
| cv1 | next_distinct | T1 | 0,00781 | 0,01145 | 0,01795 | 0,02818 | 0,01101 |
| cv1 | new_item | T1 | 0,00670 | 0,00996 | 0,01555 | 0,02433 | 0,00933 |
| cv1 | next_distinct | T3 | 0,00753 | 0,01096 | 0,01713 | 0,02767 | 0,01081 |
| cv2 | next_distinct | T1 | 0,00741 | 0,01182 | 0,01861 | 0,02823 | 0,00985 |
| cv2 | new_item | T1 | 0,00636 | 0,01028 | 0,01615 | 0,02393 | 0,00827 |
| cv2 | next_distinct | T3 | 0,00711 | 0,01122 | 0,01768 | 0,02764 | 0,00964 |
| val | next_distinct | T1 | 0,00674 | 0,01041 | 0,01623 | 0,02683 | 0,00949 |
| val | new_item | T1 | 0,00571 | 0,00900 | 0,01423 | 0,02309 | 0,00803 |
| val | next_distinct | T3 | 0,00649 | 0,00997 | 0,01552 | 0,02621 | 0,00927 |

**Yorum:**
- **val/cv1/cv2'de tutarlı:** NDCG@10 0,0067–0,0078; seed'ler arası std ≤ 0,0005. Üç pencerede de sıralama
  R1 < LightFM < MLP < R2 < R3 < R4; MLP LightFM'in +0,0005–0,0011 üstünde.
- **Testte sıra değişiyor:** MLP 0,00559, LightFM 0,00596. MLP'nin R1'e oranı cv1/cv2/val'de 1,20–1,27 iken
  testte 1,06; LightFM'inki pencereler boyunca 1,03–1,17 arasında kalıyor. Olası sebepler bölüm 7'de.
- Zamanla düşüş üç modelde de var (cv1 → test: MLP −%28, R1 −%19, LightFM −%11): ileriki haftalarda tüm zaman
  popülerliği daha az işe yarıyor; testte R2'nin sıçraması (0,0122 → 0,0149) son haftalarda trendin daha
  belirleyici olduğunu gösteriyor.

---

## 6. Sabit epoch (K35)

Her koşunun `params_seed*.json`'undaki en iyi epoch (erken durdurma, sabır 10):

| Pencere | seed 42 | seed 43 | seed 44 |
|:---|---:|---:|---:|
| cv1 | 20 | 24 | 12 |
| cv2 | 21 | 25 | 33 |
| val | 12 | 6 | 17 |

**Karar (Ekip kararları madde 8, bütün modellerde aynı):** 9 değerin hepsi `e`'ye girer;
`e = [6, 12, 12, 17, 20, 21, 24, 25, 33]`, alt medyan `sorted(e)[(9−1)//2]` = **20**. Sayı ve 9 değer, test
koşulmadan önce koşu betiğine yazılıp git'e gönderildi (commit `4b4891b`, 28.11.2026 09:18; AGENTS.md "Ekip kararları" madde 8 test öncesi tarihli commit'i geçerli kayıt sayar);
test bunun hemen ardından başladı. Betik farklı bir `--sabit-epoch` ile testi başlatmaz.

**En iyi epoch'un dağınıklığı:** LightFM'de olduğu gibi doğrulama eğrisi birkaç epoch'tan sonra yatay ve
gürültülü (5.000 müşterilik doğrulama örneğinde, K22; val seed 42: epoch 1'de 0,0063, sonraki 21 epoch 0,0048–0,0072 arasında inip çıkıyor; en yüksek
epoch 12'de 0,0072, epoch 19'da 0,0071). Kayıp düzenli düşüyor
(0,36 → 0,15): model eğitim verisini daha iyi açıklıyor ama gelecek haftayı tahmin etmede iyileşmiyor. "En iyi"
epoch bu düzlükte rastgele bir noktaya düşüyor (cv1/cv2'de 12–33, val'de 6–17; bu farkın sebebi ölçülmedi).

---

## 7. Nihai test (Aşama 9)

Eğitim: 16 Eylül 2020 öncesinin tamamı (train + val), tam 20 epoch, ara değerlendirme ve erken durdurma yok,
son epoch puanlandı (K36). Her seed bir kez koşuldu; testten sonra hiçbir şey değiştirilmedi. Test, ALS gibi
danışmanın isteğiyle 28 Kasım'da, 3 Aralık dondurmasından önce koşuldu; seçim (baz) ve sabit epoch
testten önce belirlenmişti.

| Görev | Kapsam | n | NDCG@10 | Recall@10 | Recall@20 | HitRate@10 | MRR@10 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| next_distinct | **T1** | 11.991 | **0,00559 ± 0,0002** | 0,00867 ± 0,0006 | 0,01566 ± 0,0006 | 0,02121 ± 0,0005 | 0,00755 ± 0,0002 |
| new_item | T1 | 11.847 | 0,00461 ± 0,0001 | 0,00740 ± 0,0004 | 0,01316 ± 0,0006 | 0,01837 ± 0,0003 | 0,00612 ± 0,0001 |
| next_distinct | T3 | 12.310 | 0,00535 ± 0,0002 | 0,00817 ± 0,0006 | 0,01481 ± 0,0006 | 0,02066 ± 0,0005 | 0,00735 ± 0,0002 |
| new_item | T3 | 12.169 | 0,00440 ± 0,0001 | 0,00693 ± 0,0004 | 0,01240 ± 0,0005 | 0,01789 ± 0,0003 | 0,00595 ± 0,0001 |

Seed bazında `next_distinct` T1 NDCG@10: 0,00572 / 0,00569 / 0,00537 (LightFM hibrit: 0,00574 / 0,00607 /
0,00608).

**Somut anlamı:** müşterilerin ~%2,1'inde ilk 10 öneriden en az biri o hafta gerçekten satın alındı
(HitRate@10); satın alınan ürünlerin ~%1,6'sı ilk 20 öneride (Recall@20). Rastgele öneriden çok iyi (rastgele
Recall@20 ≈ 0,0002), basit kurallardan kötü.

**MLP'nin val/CV'deki üstünlüğü testte neden kayboldu?** Kesin sebebi ölçülmedi; ölçmek için ek deney
gerekir. Olası iki açıklama, ikisi de bütün epoch'lu modeller için geçerli:
1. **Seçim etkisi:** Aşama 8'deki sayı, en iyi epoch'un aynı pencerenin 5.000 müşterilik örneğinde seçildiği
   koşudan gelir (K22); bu, val/CV sayısını biraz iyimser yapar. Testte epoch önceden sabittir (20), bu etki
   yoktur. MLP'nin doğrulama eğrisi LightFM'den daha uzun ve gürültülü olduğu için bu etki MLP'de daha büyük
   olabilir.
2. **Hafta farkı:** test haftasında yakın dönem trendi daha baskın (R2 sıçraması); her iki model de bunu
   görmüyor, MLP'nin daha güçlü popülerlik eğilimi (bölüm 9) bu haftada daha az işe yarıyor olabilir.

Hangi sonucun ana sonuç olduğu açık: **test sayısı** (K36). val/CV, seçimin ve tutarlılığın kanıtıdır.

---

## 8. Kırılımlar (test, `next_distinct`, T1, 3 seed ortalaması)

### 8.1 Tekrar ve yeni alım

| Hedef türü | n | NDCG@10 | Recall@10 | HitRate@10 | (LightFM NDCG@10) |
|:---|---:|---:|---:|---:|---:|
| Tekrar (müşterinin daha önce aldığı ürün) | 620 | **0,0486** | 0,0831 | 0,0914 | 0,0540 |
| Yeni (müşterinin daha önce almadığı ürün) | 11.847 | 0,0043 | 0,0069 | 0,0170 | 0,0045 |

MLP de daha önce alınan ürünün tekrar alımını ~11 kat daha iyi yakalıyor; ama bu konuda LightFM'den biraz
zayıf. Hedeflerin ~%95'i yeni ürün olduğu için genel skoru ikinci satır belirliyor.

### 8.2 Geçmiş uzunluğu (eğitimdeki alışveriş günü sayısı)

| Alışveriş günü | n | NDCG@10 | Recall@10 | HitRate@10 | (LightFM NDCG@10) |
|:---|---:|---:|---:|---:|---:|
| 1 | 646 | 0,0068 | 0,0107 | 0,0253 | 0,0080 |
| 2–4 | 1.615 | 0,0071 | 0,0116 | 0,0225 | 0,0071 |
| 5–9 | 2.309 | 0,0055 | 0,0090 | 0,0225 | 0,0053 |
| 10–19 | 3.359 | 0,0068 | 0,0101 | 0,0249 | 0,0073 |
| 20+ | 4.062 | **0,0039** | 0,0058 | 0,0162 | 0,0045 |

LightFM'le aynı desen: **en çok alışveriş yapan müşteriler (20+ gün) en kötü sonucu alıyor.** Tek, zamandan
bağımsız müşteri vektörü uzun ve değişen bir geçmişi ortalıyor ve müşterinin şu anki ilgisini kaçırıyor. MLP'nin
farkı bu kovada (−0,0006) ve tek günlük müşterilerde (−0,0012) en büyük. (Kova tanımı: AGENTS.md "Ekip
kararları" madde 1.)

---

## 9. Popülerlik yanlılığı (test, top-10 öneriler, 3 seed ortalaması)

| Görev / kapsam | Kapsama@10 | İlk-100 payı | Kova 1 | Kova 2 | Kova 3 | Kova 4 | Kova 5 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| next_distinct / T1 | 0,054 | 0,574 | **0,820** | 0,090 | 0,041 | 0,025 | 0,023 |
| next_distinct / T3 | 0,048 | 0,572 | 0,818 | 0,091 | 0,042 | 0,025 | 0,024 |
| (LightFM hibrit, next_distinct / T1) | 0,066 | 0,476 | 0,775 | 0,113 | 0,056 | 0,036 | 0,020 |

(Kovalar: havuz satış sayısına göre sıralanıp birikimli satış payı %20/40/60/80 sınırlarıyla bölünür; kova 1 =
satışların ilk %20'sini oluşturan en popüler ürünler.)

- Önerilerin **%82'si kova 1'den** (gerçek satışların %20'si): MLP en popüler ürünleri ~4 kat fazla öneriyor,
  **LightFM'den de daha fazla** (%78).
- Önerilerin **%57'si en çok satan 100 üründen** (LightFM %48).
- Bütün müşterilere önerilen farklı ürün sayısı havuzun **%5,4'ü** (~5.000 / 92.769; LightFM %6,6).

MLP, LightFM'den daha az kişiselleştiriyor: öneri listeleri müşteriler arasında birbirine daha çok benziyor.

---

## 10. Sonuçlar neden böyle? (yorum)

**1. İç çarpım darboğaz değil.** MLP, LightFM hibritle aynı girdiyi (müşteri kimliği, ürün kimliği + 5 özellik)
ve aynı eğitimi kullanıyor; skor fonksiyonu daha esnek (doğrusal olmayan etkileşim). Sonuç LightFM'e çok yakın
(val/CV'de biraz üstte, testte biraz altta). Bu, NCF'nin MLP kolunun iyi ayarlanmış bir iç çarpıma karşı
genellikle büyük kazanç sağlamadığını gösteren literatürle uyumlu. Darboğaz skor fonksiyonunda değil, **girdide**.

**2. Zaman sinyali yok.** H&M'de iki güçlü sinyal var: yakın dönem trendi ve müşterinin kendi son alışverişleri.
MLP de LightFM gibi iki yıllık alışverişi aynı ağırlıkla öğreniyor ve müşteriyi tek, zamandan bağımsız bir
vektörle temsil ediyor. R2 (yalnızca son 14 günün çok satanları) MLP'nin testte ~2,7 katı.

**3. Popülerliğe çöküş daha belirgin.** BPR + düzgün negatif örnekleme "popüler ürün > rastgele ürün" ayrımını
ödüllendiriyor. MLP'de popülerlik yanlılığı LightFM'den daha güçlü (%82 kova 1, kapsama %5,4); bir olasılık,
doğrusal olmayan ağın müşteri vektörünü daha az kullanan, müşteriler arasında benzer skorlar üretmesi (ölçülmedi). Bu, R1'i
(tüm zaman popülerliği) geçmesini sağlıyor ama yakın dönem popülerliğine (R2) erişemiyor.

**4. Ayarlar sınırlayıcı değil.** Altı ayar 0,0067–0,0072 aralığında; boyutu ikiye katlamak, öğrenme oranını,
derinliği ya da dropout'u değiştirmek eşiği aşan bir fark yaratmıyor.

**Bu sonuç kabul edilir mi?** Evet, **karşılaştırma modeli olarak**. Bulgu açık: *zamandan bağımsız klasik
işbirlikçi filtreleme, skor fonksiyonu iç çarpım da olsa MLP de olsa, H&M'de basit yakın dönem kurallarını
geçemiyor.* ALS'nin R4 düzeyine çıkabilmesi yakın dönem ağırlığı (τ) sayesinde; bu, zaman ve sıra bilgisini
kullanan dizi modellerinin (SASRec, BERT4Rec, SR-GNN) motivasyonudur.

**Yapılmayacak olan:** test sonucunu görüp ayarı, epoch'u ya da modeli değiştirip yeniden koşmak (K36). Bölüm
7'deki seçim etkisi ya da zaman ağırlıklı eğitim denenirse raporda **sonradan yapılmış ek deney** olarak ayrı
yazılır, ana tabloya girmez.

---

## 11. Sınırlamalar ve açık işler

- **MLP Bölüm 3'te tanımlı değil.** Baz ayar ve 4 varyant (d128, lr5e-3 LightFM'le ortak; katman3, dropout0.5
  MLP'ye özgü) ekip kararıyla belirlendi (AGENTS.md "Ekip kararları" madde 9); kurallar (K20–K36) aynen uygulandı.
- **LightFM'e karşı fark küçük** (testte −0,0004, val/CV'de +0,0005–0,0011). Farkın anlamlı olup olmadığını
  bootstrap (K37) gösterecek; girdi `per_user_metrics_seed*.parquet`. R1'e karşı testte fark +0,0003.
- **Cold-start henüz ölçülmedi.** T3 T1'e yakın (0,00535 vs 0,00559), ama test hedeflerinin küçük bir kısmı
  cold ürün; cold ürünlerdeki başarı **T2** ile ölçülür (Aşama 10).
- **%20 örneklem:** sonuçlar `hm-v1` (274.008 müşteri) içindir; tam veriye genellenmez (K52, K54). %10
  paketteki ayar sayıları ana sonuç değildir (K45).
- **Donanım farkı:** MLP yerel GPU'da (RTX 4060), LightFM ve ALS Kaggle'da koşuldu. Kod ve seed aynıysa
  sonuçlar deterministik; süreler donanımlar arasında karşılaştırılamaz.

---

## 12. Yeniden üretme

1. Kod: `hm_model/mlp.py` (`e0257239…`), şablon `hm_model/sablon.py` (`3f63a9e3…`); Kaggle için aynı kod
   `kaggle_pasteable/HM_MLP_kaggle.py` içinde gömülü.
2. Koşular (repo kökünden, Windows'ta `PYTHONUTF8=1`):
   `python kaggle_pasteable/kosular/HM_MLP_kosulari.py --oturum 1` (ayar), `--oturum 2` (val/CV + sabit epoch),
   `--oturum 3 --test-onay --sabit-epoch 20` (test).
3. Girdiler: `hm-v1-tune`, `hm-v1` paketleri (puanlayıcı `09fc22f7…`).
4. Çıktı düzeni: `results/hm-v1-tune/mlp/val/{varyant}/`, `results/hm-v1/mlp/{cv1,cv2,val,test}/baz/`,
   `tuning/mlp_tuning.csv`.

Aynı kod ve seed'le baz ve baz_tekrar birebir aynı çıktı; koşu tekrarlanırsa sonuçlar aynı gelir.
