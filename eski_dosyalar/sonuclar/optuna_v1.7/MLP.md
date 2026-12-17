# MLP (Optuna ile ayar): sonuçlar ve yorum

> **Not:** Optuna koşuları, eski sabit taramanın (1. bulgu, `eski_dosyalar/`) ALS, LightFM hibrit ve MLP testleri
> görüldükten sonra başladı. Bu belgedeki sayılar yalnızca Optuna koşularının dosyalarından hesaplandı; eski
> tarama sayılarıyla aynı tabloya konmaz.

Danışmanın istediği ek klasik model (NCF-tarzı MLP; AGENTS.md "Ekip kararları" madde 9); Bölüm 3'teki 8 modelin
dışında **ek model** olarak raporlanır, kurallar (K20–K36) aynen uygulanır. Ayar Optuna ile yapıldı (madde 10).
Aşama 7 (ayar), Aşama 8 (validation + çapraz doğrulama) ve Aşama 9 (nihai test) tamamlandı. Bütün koşular ortak
şablonla (`hm_model/sablon.py`), tek puanlayıcıyla (K18) ve `hm_model/optuna_ayar.py` ile, **yerelde tek
makinede** (RTX 4060 dizüstü GPU, Windows; K47) yapıldı.

Sonuç dosyaları (`results_optuna/`, `tuning/mlp_optuna.csv`, Optuna çalışması `optuna/mlp.db`, koşu günlükleri)
repoda değildir. Bu belgedeki her sayı o dosyalardan hesaplandı.

---

## 1. Kısa özet

| | Değer |
|:---|:---|
| Ayar yöntemi | Optuna, 20 deneme (`hm-v1-tune`, val, seed 42) |
| Seçilen ayar | **deneme 0 = baz** (d64, katmanlar [128, 64], dropout 0,2, lr 2e-3, L2 1e-4, id_drop 0,2, BPR, batch 8192, Adam) |
| En iyi deneme | deneme 14, NDCG@10 0,00751; bazdan +0,00078 < eşik 0,001 (K32) → seçilmedi, K33 gerekmedi |
| Sabit epoch (K35) | 20 (testten önce commit `b731345`) |
| **Test, `next_distinct`, T1, NDCG@10** | **0,00559 ± 0,0002** (3 seed) |
| Test, `next_distinct`, T1, Recall@10 | 0,00867 ± 0,0006 |
| Test, `new_item`, T1, Recall@10 | 0,00740 ± 0,0004 |
| Referanslarla (test, NDCG@10) | R1 0,00528 < **MLP 0,00559** < R2 0,01488 < R3 0,01593 < R4 0,01901 |

**Bir cümleyle:** Optuna 20 denemede bazı eşikten fazla geçen bir ayar bulamadı; bütün denemeler dar bir aralıkta
(0,0065–0,0075). MLP'yi sınırlayan şey ayarlar değil. Seçilen ayar baz olduğu ve kod deterministik olduğu için
Aşama 8-9 çıktıları eski taramadaki baz koşularıyla **bayt bayt aynı** çıktı (bölüm 3).

---

## 2. Model

LightFM hibritle **aynı girdi ve eğitim düzeni**; tek fark skor fonksiyonu.

- **Müşteri:** kimlik gömmesi (d).
- **Ürün:** kimlik gömmesi + ürün tipi + departman + bölüm + renk grubu + desen gömmelerinin toplamı
  (`item_static` `*_idx`; K12/K14: yalnızca `articles.csv`).
- **Skor:** `MLP([müşteri ; ürün])` + ürün sapması (ReLU + dropout, tek çıktı; NCF'nin MLP kolu).
- **Kayıp:** BPR, her adımda sıcak ürünlerden düzgün dağılımla yeni negatif (K20); batch 8192, Adam.
- **Düzenlileştirme:** L2 yalnızca batch'teki gömmelere; MLP ağırlıklarını dropout düzenler.
- **id_drop ve cold (S1, K39):** eğitimde ürünün kimlik kısmı id_drop olasılığıyla düşer; eğitimde hiç satılmamış
  ürün yalnızca özellikleriyle puanlanır.
- **Deterministik:** `torch.use_deterministic_algorithms(True)`; aynı seed GPU'da birebir aynı sonucu verir
  (deneme 0 = deneme 1, bölüm 4).

**Arama alanı** (`hm_model/mlp.py` `ARAMA_ALANI`, ilk denemeden önce commit edildi, değişmedi):

| Parametre | Alan |
|:---|:---|
| d | {32, 64, 128} |
| katmanlar | {64-32, 128-64, 256-128, 256-128-64} |
| dropout | [0, 0,5] düzgün |
| lr | [5e-4, 1e-2] log |
| L2 | [1e-6, 1e-3] log |
| id_drop | [0, 0,6] düzgün |

---

## 3. Yapılan koşular

| Adım | Aşama | Paket | Pencere | Ayar | Seed | Koşu | Eğitim süresi (koşu başına) | Zaman |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| `ayar` | 7 | `hm-v1-tune` (%10) | val | 20 Optuna denemesi | 42 | 20 | 5,5–20 dk (333–1.227 sn) | 1–2 Ara gecesi, 05:16'da bitti |
| `ana` | 8 | `hm-v1` (%20) | val, cv1, cv2 | deneme 0 (baz) | 42, 43, 44 | 9 | 7,5–21 dk (449–1.276 sn) | 2 Ara 14:30–16:52 |
| `test` | 9 | `hm-v1` (%20) | test | baz, 20 epoch sabit | 42, 43, 44 | 3 | 5,5–15 dk (332–896 sn) | 2 Ara 17:05–17:46 |

Toplam 32 koşu, aynı makinede. Hiçbir koşu süre bütçesine (K24) takılmadı. Test seed 42'nin uzun sürmesi (896 sn)
bilgisayarın o sırada pilde çalışmasından; sonuç etkilenmez (deterministik).

**Her koşuda doğrulanan (şablon otomatik yapar):** kesim kontrolü ve bağımsız örnek doğrulaması (K26); epoch 0
kaybı ≈ ln 2 (ayar ve val/CV koşularında 0,6915–0,6969; K25); puanlayıcı sha256 `09fc22f7…` (K18); manifest
alanları (K19); puanlayıcı alarmı hiçbir satırda yok. Her koşunun `params` dosyasında `ayar_yontemi: optuna-v1`
ve `optuna_deneme` kayıtlı. Kod sürümü bütün koşularda aynı: şablon `3f63a9e3…`, model `bdce5919…`, Optuna
koşucusu `abe1639d…`. Cihaz `cuda`. Kütüphaneler: Python 3.12.10, torch 2.14.1+cu126, polars 2.2.0, numpy 2.5.5,
optuna 5.1.0.

**Tekrarlanabilirlik:** `hm-v1` üzerindeki 12 koşunun (val/cv1/cv2/test × 3 seed) bütün çıktı dosyaları (özet,
kullanıcı bazında metrikler, top-20 tahminler, eğriler, kırılımlar, popülerlik) eski taramadaki baz koşularının
dosyalarıyla `cmp` ile karşılaştırıldı: **hepsi bayt bayt aynı**. Model kodundaki tek değişiklik (`ARAMA_ALANI`,
`ayar_coz`) eğitimi etkilemiyor.

---

## 4. Ayar (Aşama 7, `hm-v1-tune`, val, seed 42)

`tuning/mlp_optuna.csv`. Deneme 0 ve 1 baz (eşik için); 2–19 TPE (`TPESampler(seed=42 + tamamlanan deneme)`).

| Deneme | d | Katmanlar | Dropout | lr | L2 | id_drop | En iyi epoch | NDCG@10 | Recall@10 | Bazdan fark |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0 (baz)** | 64 | 128-64 | 0,20 | 2,0e-3 | 1,0e-4 | 0,20 | 18 | **0,00673** | 0,01043 | 0 |
| 1 (baz) | 64 | 128-64 | 0,20 | 2,0e-3 | 1,0e-4 | 0,20 | 18 | 0,00673 | 0,01043 | 0 |
| 2 | 32 | 256-128 | 0,21 | 2,3e-3 | 1,4e-4 | 0,58 | 14 | 0,00720 | 0,01155 | +0,00047 |
| 3 | 32 | 256-128 | 0,08 | 7,1e-4 | 7,6e-5 | 0,51 | 29 | 0,00707 | 0,01109 | +0,00034 |
| 4 | 32 | 256-128 | 0,22 | 7,7e-3 | 2,3e-5 | 0,31 | 15 | 0,00699 | 0,01009 | +0,00025 |
| 5 | 64 | 256-128 | 0,21 | 4,2e-3 | 5,5e-6 | 0,15 | 5 | 0,00720 | 0,01047 | +0,00046 |
| 6 | 64 | 256-128-64 | 0,22 | 2,6e-3 | 1,2e-5 | 0,07 | 15 | 0,00665 | 0,00984 | −0,00008 |
| 7 | 128 | 64-32 | 0,11 | 5,0e-3 | 4,9e-4 | 0,43 | 15 | 0,00679 | 0,00890 | +0,00005 |
| 8 | 32 | 256-128 | 0,39 | 4,9e-3 | 8,5e-6 | 0,21 | 16 | 0,00737 | 0,01119 | +0,00064 |
| 9 | 32 | 256-128 | 0,19 | 2,9e-3 | 2,9e-5 | 0,11 | 18 | 0,00721 | 0,01099 | +0,00048 |
| 10 | 32 | 256-128 | 0,49 | 6,7e-3 | 1,4e-5 | 0,13 | 14 | 0,00708 | 0,01062 | +0,00035 |
| 11 | 32 | 256-128 | 0,35 | 2,2e-3 | 1,9e-6 | 0,22 | 20 | 0,00733 | 0,01144 | +0,00060 |
| 12 | 32 | 256-128 | 0,41 | 2,1e-3 | 5,1e-6 | 0,27 | 18 | 0,00684 | 0,00980 | +0,00011 |
| 13 | 32 | 256-128 | 0,37 | 8,2e-4 | 2,0e-6 | 0,16 | 15 | 0,00749 | 0,01168 | +0,00076 |
| **14 (en iyi)** | 32 | 64-32 | 0,41 | 8,1e-4 | 6,9e-6 | 0,26 | 15 | **0,00751** | 0,01155 | **+0,00078** |
| 15 | 32 | 64-32 | 0,48 | 8,5e-4 | 6,1e-6 | 0,22 | 15 | 0,00648 | 0,00999 | −0,00025 |
| 16 | 128 | 256-128 | 0,30 | 8,3e-4 | 1,9e-6 | 0,06 | 15 | 0,00729 | 0,01133 | +0,00055 |
| 17 | 32 | 256-128 | 0,43 | 1,0e-3 | 1,1e-5 | 0,04 | 28 | 0,00733 | 0,01057 | +0,00059 |
| 18 | 32 | 256-128 | 0,31 | 7,1e-4 | 4,3e-6 | 0,28 | 22 | 0,00677 | 0,01044 | +0,00004 |
| 19 | 32 | 64-32 | 0,28 | 5,9e-4 | 8,7e-6 | 0,14 | 15 | 0,00645 | 0,01038 | −0,00028 |

**Karar (K32, K33):** deneme 0 ve 1 birebir aynı (GPU'da deterministik), |d0 − d1| = 0; eşik alt sınır olan
**0,001**. En iyi deneme (14) bazı +0,00078 geçti; eşiği aşmadı. Eşiği aşan deneme olmadığı için K33 3-seed
doğrulamasına gerek kalmadı; **seçilen: deneme 0 (baz)**.

**Yorum:**
- **Bütün denemeler dar bir aralıkta** (0,00645–0,00751; aralık genişliği ≈ 0,001, yani eşik kadar). Boyut,
  katman, dropout, öğrenme oranı, L2 ve id_drop'u alanın tamamında değiştirmek bazdan eşik kadar bir fark
  yaratmıyor.
- **Optuna'nın yöneldiği bölge:** 18 TPE denemesinin 14'ü d = 32, 13'ü 256-128 katman; son yedi denemede (13–19) lr
  6e-4–1e-3 ve çok küçük L2 (2e-6–1e-5). En iyi iki deneme (13, 14) bu bölgede; ama aynı bölgedeki 15 ve 19
  bazın altında. Fark
  tek seed'deki gürültü düzeyinde (5.000 müşterilik doğrulama örneği, K22).
- Aynı pakette R1 = 0,00495, R2 = 0,01241: bütün denemeler R1'in üstünde, R2'nin çok altında.

---

## 5. Validation ve çapraz doğrulama (Aşama 8, `hm-v1`, baz, 3 seed)

`next_distinct`, T1, NDCG@10, ortalama ± std (3 seed). Referanslar paketin referans dosyalarından
(`refs/refs_{pencere}.csv`).

| Pencere | Kesim | Müşteri (n) | **MLP** | R1 | R2 (W=14) | R3 | R4 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| cv1 | 2020-08-26 | 14.312 | **0,00781 ± 0,0002** | 0,00652 | 0,01153 | 0,01467 | 0,01549 |
| cv2 | 2020-09-02 | 13.354 | **0,00741 ± 0,0003** | 0,00590 | 0,01218 | 0,01563 | 0,01729 |
| val | 2020-09-09 | 12.548 | **0,00674 ± 0,0005** | 0,00533 | 0,01205 | 0,01467 | 0,01611 |
| test | 2020-09-16 | 11.991 | **0,00559 ± 0,0002** | 0,00528 | 0,01488 | 0,01593 | 0,01901 |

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
  R1 < MLP < R2 < R3 < R4; MLP R1'in 1,20–1,27 katı.
- **Zamanla düşüş:** cv1 → test MLP −%28, R1 −%19; testte R2 sıçrıyor (0,0122 → 0,0149): son haftalarda yakın
  dönem trendi daha belirleyici, tüm zaman popülerliği daha az işe yarıyor.

---

## 6. Sabit epoch (K35)

Her koşunun `params_seed*.json`'undaki en iyi epoch (erken durdurma, sabır 10):

| Pencere | seed 42 | seed 43 | seed 44 |
|:---|---:|---:|---:|
| cv1 | 20 | 24 | 12 |
| cv2 | 21 | 25 | 33 |
| val | 12 | 6 | 17 |

**Karar (Ekip kararları madde 8):** `e = [6, 12, 12, 17, 20, 21, 24, 25, 33]`, alt medyan
`sorted(e)[(9−1)//2]` = **20**. Sayı ve 9 değer test koşulmadan önce AGENTS.md madde 8 tablosuna yazılıp
`mlp-optuna` dalına commit edildi ve gönderildi (commit `b731345`, 2 Aralık 2026 17:04); test 17:05'te başladı.

**En iyi epoch'un dağınıklığı:** doğrulama eğrisi birkaç epoch'tan sonra yatay ve gürültülü (val seed 42: epoch
1'de 0,0063, sonra 0,0048–0,0072 arasında inip çıkıyor). Kayıp düzenli düşüyor (0,36 → 0,15): model eğitim
verisini daha iyi açıklıyor ama gelecek haftayı tahmin etmede iyileşmiyor; "en iyi" epoch bu düzlükte rastgele bir
noktaya düşüyor.

---

## 7. Nihai test (Aşama 9)

Eğitim: 16 Eylül 2020 öncesinin tamamı (train + val), tam 20 epoch, ara değerlendirme ve erken durdurma yok, son
epoch puanlandı (K36). Her seed bir kez koşuldu; testten sonra hiçbir şey değiştirilmedi.

| Görev | Kapsam | n | NDCG@10 | Recall@10 | Recall@20 | HitRate@10 | MRR@10 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| next_distinct | **T1** | 11.991 | **0,00559 ± 0,0002** | 0,00867 ± 0,0006 | 0,01566 ± 0,0006 | 0,02121 ± 0,0005 | 0,00755 ± 0,0002 |
| new_item | T1 | 11.847 | 0,00461 ± 0,0001 | 0,00740 ± 0,0004 | 0,01316 ± 0,0006 | 0,01837 ± 0,0003 | 0,00612 ± 0,0001 |
| next_distinct | T3 | 12.310 | 0,00535 ± 0,0002 | 0,00817 ± 0,0006 | 0,01481 ± 0,0006 | 0,02066 ± 0,0005 | 0,00735 ± 0,0002 |
| new_item | T3 | 12.169 | 0,00440 ± 0,0001 | 0,00693 ± 0,0004 | 0,01240 ± 0,0005 | 0,01789 ± 0,0003 | 0,00595 ± 0,0001 |

Seed bazında `next_distinct` T1 NDCG@10: 0,00572 / 0,00569 / 0,00537.

**Somut anlamı:** müşterilerin ~%2,1'inde ilk 10 öneriden en az biri o hafta gerçekten satın alındı
(HitRate@10); satın alınan ürünlerin ~%1,6'sı ilk 20 öneride (Recall@20). Rastgele öneriden çok iyi, basit
kurallardan (R2–R4) kötü; R1'in biraz üstünde (+0,0003).

**val/CV'deki R1 farkı testte neden küçüldü?** (MLP/R1: cv1/cv2/val 1,20–1,27, test 1,06.) Kesin sebebi
ölçülmedi. Olası iki açıklama:
1. **Seçim etkisi:** Aşama 8'deki sayı, en iyi epoch'un aynı pencerenin 5.000 müşterilik örneğinde seçildiği
   koşudan gelir (K22); bu val/CV sayısını biraz iyimser yapar. Testte epoch önceden sabittir (20).
2. **Hafta farkı:** test haftasında yakın dönem trendi daha baskın (R2 sıçraması); MLP bunu görmüyor.

Ana sonuç **test sayısıdır** (K36); val/CV seçimin ve tutarlılığın kanıtıdır.

---

## 8. Kırılımlar (test, `next_distinct`, T1, 3 seed ortalaması)

### 8.1 Tekrar ve yeni alım

| Hedef türü | n | NDCG@10 | Recall@10 | HitRate@10 |
|:---|---:|---:|---:|---:|
| Tekrar (müşterinin daha önce aldığı ürün) | 620 | **0,0486** | 0,0831 | 0,0914 |
| Yeni (müşterinin daha önce almadığı ürün) | 11.847 | 0,0043 | 0,0069 | 0,0170 |

Daha önce alınan ürünün tekrar alımı ~11 kat daha iyi yakalanıyor; ama hedeflerin ~%95'i yeni ürün olduğu için
genel skoru ikinci satır belirliyor.

### 8.2 Geçmiş uzunluğu (eğitimdeki alışveriş günü sayısı)

| Alışveriş günü | n | NDCG@10 | Recall@10 | HitRate@10 |
|:---|---:|---:|---:|---:|
| 1 | 646 | 0,0068 | 0,0107 | 0,0253 |
| 2–4 | 1.615 | 0,0071 | 0,0116 | 0,0225 |
| 5–9 | 2.309 | 0,0055 | 0,0090 | 0,0225 |
| 10–19 | 3.359 | 0,0068 | 0,0101 | 0,0249 |
| 20+ | 4.062 | **0,0039** | 0,0058 | 0,0162 |

**En çok alışveriş yapan müşteriler (20+ gün) en kötü sonucu alıyor.** Tek, zamandan bağımsız müşteri vektörü uzun
ve değişen bir geçmişi ortalıyor ve müşterinin şu anki ilgisini kaçırıyor. (Kova tanımı: AGENTS.md "Ekip
kararları" madde 1.)

---

## 9. Popülerlik yanlılığı (test, top-10 öneriler, 3 seed ortalaması)

| Görev / kapsam | Kapsama@10 | İlk-100 payı | Kova 1 | Kova 2 | Kova 3 | Kova 4 | Kova 5 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| next_distinct / T1 | 0,054 | 0,574 | **0,820** | 0,090 | 0,041 | 0,025 | 0,023 |
| next_distinct / T3 | 0,048 | 0,572 | 0,818 | 0,091 | 0,042 | 0,025 | 0,024 |

(Kovalar: havuz satış sayısına göre sıralanıp birikimli satış payı %20/40/60/80 sınırlarıyla bölünür; kova 1 =
satışların ilk %20'sini oluşturan en popüler ürünler.)

- Önerilerin **%82'si kova 1'den** (gerçek satışların %20'si): en popüler ürünler ~4 kat fazla öneriliyor.
- Önerilerin **%57'si en çok satan 100 üründen**.
- Bütün müşterilere önerilen farklı ürün sayısı havuzun **%5,4'ü** (~5.000 / 92.769).

---

## 10. Sonuçlar neden böyle? (yorum)

**1. Ayarlar sınırlayıcı değil.** Optuna altı parametreyi geniş bir alanda 18 denemeyle aradı; bütün denemeler
0,0065–0,0075 arasında kaldı ve en iyisi bazı eşiğin altında bir farkla geçti. Performansı belirleyen şey ayar
değil, modelin gördüğü bilgi.

**2. Zaman sinyali yok.** H&M'de iki güçlü sinyal var: yakın dönem trendi ve müşterinin kendi son alışverişleri.
MLP iki yıllık alışverişi aynı ağırlıkla öğreniyor ve müşteriyi tek, zamandan bağımsız bir vektörle temsil
ediyor. R2 (yalnızca son 14 günün çok satanları) MLP'nin testte ~2,7 katı.

**3. Popülerliğe çöküş.** BPR + düzgün negatif örnekleme "popüler ürün > rastgele ürün" ayrımını ödüllendiriyor;
önerilerin %82'si en popüler kovadan. Bu R1'i (tüm zaman popülerliği) geçmeyi sağlıyor ama yakın dönem
popülerliğine (R2) erişemiyor.

**Bu sonuç kabul edilir mi?** Evet, **karşılaştırma modeli olarak**. Bulgu: *zamandan bağımsız klasik işbirlikçi
filtreleme, iyi ayarlansa da H&M'de basit yakın dönem kurallarını geçemiyor.* Bu, zaman ve sıra bilgisini
kullanan dizi modellerinin (SASRec, BERT4Rec, SR-GNN) motivasyonudur.

**Yapılmayacak olan:** test sonucunu görüp ayarı, epoch'u ya da modeli değiştirip yeniden koşmak (K36). Ek deney
yapılırsa raporda **sonradan yapılmış ek deney** olarak ayrı yazılır, ana tabloya girmez.

---

## 11. Sınırlamalar ve açık işler

- **MLP Bölüm 3'te tanımlı değil;** baz ayar ve arama alanı ekip kararıyla belirlendi (madde 9, 10).
- **Diğer modellerle karşılaştırma:** diğer modellerin Optuna sonuçları geldiğinde karşılaştırma ayrı belgede
  yapılır; farkın anlamlı olup olmadığını bootstrap (K37) gösterecek (girdi `per_user_metrics_seed*.parquet`).
- **Cold-start henüz ölçülmedi.** T3 T1'e yakın (0,00535 vs 0,00559); cold ürünlerdeki başarı **T2** ile ölçülür
  (Aşama 10).
- **%20 örneklem:** sonuçlar `hm-v1` (274.008 müşteri) içindir; tam veriye genellenmez (K52, K54). %10 paketteki
  ayar sayıları ana sonuç değildir (K45).
- **Donanım:** yerel GPU (RTX 4060). Kod ve seed aynıysa sonuçlar deterministik; süreler başka donanımlarla
  karşılaştırılamaz.

---

## 12. Yeniden üretme

1. Kod: `hm_model/mlp.py` (`bdce5919…`), şablon `hm_model/sablon.py` (`3f63a9e3…`), koşucu
   `hm_model/optuna_ayar.py` (`abe1639d…`); Kaggle için aynı kod `kaggle_pasteable/HM_MLP_kaggle.py` içinde
   gömülü (Hücre 3, `OPTUNA_ADIM`).
2. Koşular (repo kökünden, Windows'ta `PYTHONUTF8=1`):
   ```
   python -m hm_model.optuna_ayar ayar --model mlp
   python -m hm_model.optuna_ayar ana  --model mlp
   python -m hm_model.optuna_ayar test --model mlp --test-onay --sabit-epoch 20
   ```
   (`dogrula` adımı gerekmedi: eşiği aşan deneme yok.)
3. Girdiler: `hm-v1-tune`, `hm-v1` paketleri (puanlayıcı `09fc22f7…`).
4. Çıktı düzeni: `results_optuna/hm-v1-tune/mlp/val/optuna_000…019/`,
   `results_optuna/hm-v1/mlp/{cv1,cv2,val,test}/optuna_000/`, `results_optuna/tuning/mlp_optuna.csv`,
   `results_optuna/optuna/mlp.db`.

Aynı kod ve seed'le deneme 0 ve 1 birebir aynı çıktı; koşu tekrarlanırsa sonuçlar aynı gelir.

---

## Ek: bağımsız doğrulama (10 Aralık 2026)

- **K37 eşlenik bootstrap** (test, `next_distinct`, T1, NDCG@10; 3 seed ortalaması; 2000 tekrar, %95, seed 0):
  MLP − R1 +0,00031 [−0,00041, +0,00105], **anlamlı değil**; MLP − R2 −0,00928 [−0,01073, −0,00779]. val, cv1 ve
  cv2'de MLP − R1 anlamlı (+0,0013 ile +0,0015), ama bu pencereler MLP için iyimser (erken durdurma ve sabit epoch).
- Ayar tablosundaki üç parametrenin yuvarlaması `tuning/mlp_optuna.csv` ile tam uyuşmuyor (ayrıntı
  `sonuclar/dogrulama/belge_denetimi.csv`). Hesaplar ve tablolar `sonuclar/dogrulama/` altında.

