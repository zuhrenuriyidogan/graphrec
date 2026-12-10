# ALS (Optuna ile ayar): sonuçlar ve yorum

> **Not:** Optuna koşuları, eski sabit taramanın (1. bulgu, `eski_dosyalar/`) ALS, LightFM hibrit ve MLP testleri
> görüldükten sonra başladı. Bu belgedeki sayılar yalnızca Optuna koşularının dosyalarından hesaplandı; eski
> tarama sayılarıyla aynı tabloya konmaz.

Bölüm 3, model 1 (ALS, `implicit` CPU). Ayar Optuna ile yapıldı (AGENTS.md "Ekip kararları" madde 10). Aşama 7
(ayar + K33 doğrulaması), Aşama 8 (validation + çapraz doğrulama) ve Aşama 9 (nihai test) tamamlandı. Bütün koşular
ortak şablonla (`hm_model/sablon.py`), tek puanlayıcıyla (K18) ve `hm_model/optuna_ayar.py` ile **yerelde tek
makinede**, CPU'da (Intel i7-12700H dizüstü, Windows; K47) yapıldı.

Sonuç dosyaları (`results_optuna/`, `tuning/als_optuna.csv`, Optuna çalışması `optuna/als.db`, koşu günlükleri)
repoda değildir. Bu belgedeki her sayı o dosyalardan hesaplandı. Ölçüt her yerde `next_distinct`, T1, NDCG@10.

---

## 1. Kısa özet

| | Değer |
|:---|:---|
| Ayar yöntemi | Optuna, 20 deneme (`hm-v1-tune`, val, seed 42) + K33 3-seed doğrulaması (`hm-v1`, val) |
| Seçilen ayar | **deneme 10**: factors 256, reg 0,874, α 12,48, 5 iterasyon, τ 14 gün |
| K33 | deneme 10 ort. 0,02052, baz ort. 0,01853; fark **+0,00199** > eşik 0,001 → seçildi |
| Sabit epoch (K35) | yok: ALS epoch'suz, iterasyon sayısı ayar parametresi (K21) |
| **Test, `next_distinct`, T1, NDCG@10** | **0,02129 ± 0,00045** (3 seed; 0,02161 / 0,02077 / 0,02147) |
| Test, `next_distinct`, T1, Recall@10 / HitRate@10 | 0,03128 / 0,06185 |
| Referanslarla (test, NDCG@10) | R1 0,00528 < R2 0,01488 < R3 0,01593 < R4 0,01901 < **ALS 0,02129** |

**Bir cümleyle:** Optuna, bazdan belirgin biçimde iyi bir ayar buldu (daha büyük boyut, güçlü düzenlileştirme,
τ 14 gün); seçilen ayar dört pencerenin hepsinde, 12 koşunun 12'sinde en güçlü referans R4'ün üstünde (testte
+0,0023). En etkili ayar zaman ağırlığı τ: τ kaldırılınca NDCG@10 0,0104–0,0114'e düşüyor (baz 0,0163, en iyi
deneme 0,0185).

---

## 2. Model

- **Girdi:** kesimden önceki tekil (müşteri, ürün) çiftleri (`veri.train`, date < cut).
- **Güven:** `c = 1 + α·w`, `w = exp(−yaş_gün / τ)`; τ yoksa `w = 1` (Bölüm 3). `yaş_gün` = çiftin eğitimdeki en
  son alışverişinden kesime gün (`day_idx`'in en küçüğü; ekip kararı madde 3).
- **Epoch yok:** model her koşuda bir kez fit edilir; `best_epoch` her koşuda 1, `stopped_by = single_fit`.
- **Cold ürünler:** eğitimde hiç alınmamış ürünler −1e9 alır (K42); S2 Aşama 10'da.
- **İş parçacığı:** `num_threads = 0` (bütün çekirdekler), kod değiştirilmeden.

**Arama alanı** (`hm_model/als.py` `ARAMA_ALANI`, ilk denemeden önce commit edildi, değişmedi; Bölüm 3'teki baz ve
4 varyant alanın içinde):

| Parametre | Alan | Baz |
|:---|:---|:---|
| factors | {64, 128, 256} | 128 |
| reg | [0,01, 1,0] log | 0,1 |
| α | [1, 100] log | 10 |
| iterations | {3, 5, 10} | 3 |
| τ (gün) | {7, 14, 28, 56, yok} | 28 |

---

## 3. Yapılan koşular

| Adım | Aşama | Paket | Pencere | Ayar | Seed | Koşu | Saf eğitim süresi (koşu başına) | Zaman (2026) |
|:---|:---|:---|:---|:---|:---|---:|:---|:---|
| `ayar` | 7 | `hm-v1-tune` (%10) | val | 20 Optuna denemesi | 42 | 20 | 7–13 sn (factors ≤ 128), 52–81 sn (256) | 3 Ara 03:39–04:06 |
| `dogrula` | 7 (K33) | `hm-v1` (%20) | val | deneme 10, deneme 0 (baz) | 42, 43, 44 | 6 | baz 20–21 sn, deneme 10 199–278 sn | 3 Ara 17:26–17:55 |
| `ana` | 8 | `hm-v1` | cv1, cv2 (val K33'ten) | deneme 10 | 42, 43, 44 | 6 | 139–259 sn | 3 Ara 17:57–18:27 |
| `test` | 9 | `hm-v1` | test | deneme 10 | 42, 43, 44 | 3 | 141–150 sn | 3 Ara 18:29–18:40 |

Toplam 35 koşu, aynı makinede; hiçbir koşu süre bütçesine (K24) takılmadı. `ana` adımı val'deki üç koşuyu K33'ten
aldı (`ATLA (var)`; aynı ayar, aynı paket, aynı seed). `dogrula` adımı iki kez yarıda durduruldu (dizüstü işlemcisi
tam yükte 100 °C'ye çıktığı için); yarıda kalan koşuların dosyası oluşmadığı için adım baştan, kod ve ayar
değiştirilmeden koşuldu. Durdurmanın sonuçlara etkisi yok.

**Her koşuda doğrulanan (şablon otomatik yapar):** kesim kontrolü ve bağımsız örnek doğrulaması (K26); puanlayıcı
sha256 `09fc22f7…` (K18); manifest alanları (K19: `rules_version` 1.3, `sample_id`, `window_id`, protokol/hedef/havuz
hash'leri); puanlayıcı alarmı hiçbir satırda yok. Her koşunun `params` dosyasında `ayar_yontemi: optuna-v1` ve
`optuna_deneme` kayıtlı. Kod sürümü bütün koşularda aynı: şablon `3f63a9e3…`, model `856bd374…`, Optuna koşucusu
`abe1639d…`. Cihaz `cpu`. Kütüphaneler: Python 3.12.10, implicit 0.7.3, polars 2.2.0, numpy 2.5.5, scipy 1.18.1,
optuna 5.1.0. K25 (epoch 0 kontrolü) epoch'suz ALS'ye uygulanmaz.

**Tekrarlanabilirlik:** deneme 0 ve 1 (aynı ayar) birebir aynı sonucu verdi. Baz ayarın `hm-v1-tune` val skoru
(0,016261) ve `hm-v1` val 3-seed ortalaması (0,01853), eski taramada Kaggle'da ölçülen değerlerle aynı; seed
bazında yalnızca beşinci ondalıkta (±1e-5) fark var (farklı makine, BLAS/iş parçacığı farkı).

---

## 4. Ayar (Aşama 7, `hm-v1-tune`, val, seed 42)

`tuning/als_optuna.csv`. Deneme 0 ve 1 baz (eşik için); 2–19 TPE (`TPESampler(seed=42 + tamamlanan deneme)`).

| Deneme | factors | reg | α | iter. | τ | NDCG@10 | Recall@10 | Bazdan fark |
|---:|---:|---:|---:|---:|:---|---:|---:|---:|
| **0 (baz)** | 128 | 0,100 | 10,00 | 3 | 28 | **0,01626** | 0,02449 | 0 |
| 1 (baz) | 128 | 0,100 | 10,00 | 3 | 28 | 0,01626 | 0,02449 | 0 |
| 2 | 64 | 0,053 | 5,23 | 3 | 28 | 0,01412 | 0,01997 | −0,00214 |
| 3 | 64 | 0,014 | 7,74 | 3 | yok | 0,01040 | 0,01496 | −0,00586 |
| 4 | 64 | 0,328 | 4,23 | 3 | 7 | 0,01121 | 0,01803 | −0,00505 |
| 5 | 128 | 0,050 | 26,01 | 3 | 7 | 0,01479 | 0,02173 | −0,00147 |
| 6 | 128 | 0,040 | 38,38 | 5 | 7 | 0,01636 | 0,02444 | +0,00010 |
| 7 | 256 | 0,607 | 23,26 | 3 | 14 | 0,01781 | 0,02569 | +0,00155 |
| 8 | 64 | 0,062 | 5,68 | 3 | 7 | 0,01226 | 0,01899 | −0,00400 |
| 9 | 64 | 0,194 | 3,70 | 3 | yok | 0,01056 | 0,01472 | −0,00570 |
| **10 (en iyi)** | 256 | 0,874 | 12,48 | 5 | 14 | **0,01853** | 0,02739 | **+0,00227** |
| 11 | 256 | 0,528 | 26,43 | 3 | 14 | 0,01765 | 0,02579 | +0,00139 |
| 12 | 256 | 0,284 | 7,69 | 5 | 14 | 0,01809 | 0,02701 | +0,00183 |
| 13 | 256 | 0,223 | 6,72 | 5 | 14 | 0,01826 | 0,02722 | +0,00200 |
| 14 | 256 | 0,577 | 1,65 | 5 | 14 | 0,01514 | 0,02070 | −0,00112 |
| 15 | 256 | 0,059 | 3,72 | 5 | 14 | 0,01712 | 0,02488 | +0,00086 |
| 16 | 256 | 0,977 | 10,80 | 5 | yok | 0,01137 | 0,01633 | −0,00489 |
| 17 | 256 | 0,041 | 1,11 | 5 | 14 | 0,01360 | 0,01863 | −0,00266 |
| 18 | 256 | 0,157 | 3,36 | 5 | 7 | 0,01416 | 0,02037 | −0,00210 |
| 19 | 256 | 0,323 | 29,48 | 5 | 56 | 0,01567 | 0,02411 | −0,00059 |

**Eşik (K32):** deneme 0 ve 1 birebir aynı, |d0 − d1| = 0; eşik alt sınır **0,001**. Beş deneme (7, 10, 11, 12,
13) eşiği aştı; en iyisi deneme 10 (+0,00227), K33'e gitti.

**Yorum:**
- **τ (zaman ağırlığı) en belirleyici ayar.** τ yokken (deneme 3, 9, 16) NDCG@10 0,0104–0,0114: alandaki en kötü
  üç deneme; aynı bölgede τ 14 ile 0,0177–0,0185. τ 7 de zayıf (0,0112–0,0164): çok kısa pencere geçmişi fazla
  siliyor; τ 56 bazın altında (0,0157). En iyi denemelerin hepsi τ 14.
- **Büyük boyut + güçlü düzenlileştirme:** eşiği aşan beş denemenin hepsi factors 256, reg 0,22–0,87, α 6,7–26;
  α çok düşükken (1,1–3,7; deneme 14, 15, 17, 18) güven ağırlığı zayıflıyor ve hiçbiri eşiği aşamıyor (üçü
  bazın altında).
- Optuna ikinci yarıda factors 256 / τ 14 / 5 iterasyon bölgesine yerleşti.
- Aynı pakette R1 = 0,00495, R2 = 0,01241, R3 = 0,01519, R4 = 0,01661: baz R3 ile R4 arasında, eşiği aşan
  denemelerin hepsi R4'ün üstünde.

---

## 5. K33 doğrulaması (`hm-v1`, val, 3 seed)

| | seed 42 | seed 43 | seed 44 | Ortalama |
|:---|---:|---:|---:|---:|
| deneme 10 | 0,02106 | 0,02018 | 0,02031 | **0,02052** |
| deneme 0 (baz) | 0,01850 | 0,01822 | 0,01887 | 0,01853 |
| fark | +0,00256 | +0,00196 | +0,00144 | **+0,00199** |

Ortalama fark (+0,00199) eşiği (0,001) aşıyor ve her seed'de pozitif: **deneme 10 seçildi**
(`tuning/als_optuna.csv`: `validated_3seed = true`, `selected = true`). Seçim test görülmeden, yalnızca val
üzerinde yapıldı.

---

## 6. Validation, çapraz doğrulama ve test (`hm-v1`, deneme 10, 3 seed)

NDCG@10; referanslar aynı pencerenin `refs/refs_{pencere}.csv`'sinden.

| Pencere | Kesim | n | seed 42 | seed 43 | seed 44 | **Ortalama** | R1 | R2 (W=14) | R3 | R4 | ALS − R4 |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cv1 | 2020-08-26 | 14.312 | 0,01911 | 0,01870 | 0,01858 | **0,01879** | 0,00652 | 0,01153 | 0,01467 | 0,01549 | +0,0033 |
| cv2 | 2020-09-02 | 13.354 | 0,02016 | 0,02032 | 0,01962 | **0,02003** | 0,00590 | 0,01218 | 0,01563 | 0,01729 | +0,0027 |
| val | 2020-09-09 | 12.548 | 0,02106 | 0,02018 | 0,02031 | **0,02052** | 0,00533 | 0,01205 | 0,01467 | 0,01611 | +0,0044 |
| test | 2020-09-16 | 11.991 | 0,02161 | 0,02077 | 0,02147 | **0,02129** | 0,00528 | 0,01488 | 0,01593 | 0,01901 | +0,0023 |

**Yorum:**
- **Tutarlı:** dört pencerede 0,0188–0,0213; seed'ler arası std ≤ 0,0005.
- **R4'ün üstünde, her pencerede ve her seed'de:** 12 koşunun en düşüğü (cv1 seed 44, 0,01858) bile kendi
  penceresinin R4'ünden +0,0031 yüksek; testte en düşük seed (0,02077) R4'ün +0,0018 üstünde. Farkın müşteri
  düzeyinde anlamlılığı bootstrap ile ölçülür (K37, Aşama 11); seed yayılması müşteri örnekleme belirsizliğini
  ölçmez.
- **Zamanla düşmüyor:** cv1 → test ALS +%13, R4 +%23, R2 +%29; R1 −%19. Son haftalarda yakın dönem trendi
  güçleniyor (R2'nin sıçraması); τ sayesinde ALS bu trendi izliyor, tüm zaman popülerliği (R1) izleyemiyor.

---

## 7. Nihai test: bütün metrikler (Aşama 9)

Eğitim: 16 Eylül 2020 öncesinin tamamı (train + val), seçilen ayar, bir kez fit. Her seed bir kez koşuldu;
testten sonra hiçbir şey değiştirilmedi (K36). ALS epoch'suz olduğu için sabit epoch (K35) gerekmez.
`summary_seed{42,43,44}.csv`'den; ortalama ± std (3 seed).

| Görev | Kapsam | n | NDCG@10 | Recall@10 | Recall@20 | HitRate@10 | MRR@10 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| next_distinct | **T1** | 11.991 | **0,02129 ± 0,00045** | 0,03128 ± 0,00066 | 0,04451 ± 0,00025 | 0,06185 ± 0,00095 | 0,02634 ± 0,00065 |
| new_item | T1 | 11.847 | 0,01794 ± 0,00043 | 0,02669 ± 0,00079 | 0,03862 ± 0,00030 | 0,05357 ± 0,00178 | 0,02203 ± 0,00065 |
| next_distinct | T3 | 12.310 | 0,02048 ± 0,00043 | 0,02992 ± 0,00064 | 0,04250 ± 0,00030 | 0,06025 ± 0,00092 | 0,02565 ± 0,00063 |
| new_item | T3 | 12.169 | 0,01720 ± 0,00039 | 0,02545 ± 0,00072 | 0,03683 ± 0,00025 | 0,05215 ± 0,00173 | 0,02145 ± 0,00064 |

**Somut anlamı:** müşterilerin ~%6,2'sinde ilk 10 öneriden en az biri o hafta gerçekten satın alındı
(HitRate@10); satın alınan ürünlerin ~%4,5'i ilk 20 öneride (Recall@20). Yeni ürün görevinde (`new_item`) de
skor yüksek (0,0179): ALS yalnızca tekrar alımları değil, müşterinin daha önce almadığı ürünleri de yakalıyor. T3
(cold ürünler dahil tam havuz) T1'den biraz düşük; ALS cold ürünü puanlayamadığı için beklenen (S2 Aşama 10'da).

---

## 8. Kırılımlar (test, `next_distinct`, T1, 3 seed ortalaması)

### 8.1 Tekrar ve yeni alım

| Hedef türü | n | NDCG@10 | Recall@10 | HitRate@10 |
|:---|---:|---:|---:|---:|
| Tekrar (müşterinin daha önce aldığı ürün) | 620 | **0,2022** | 0,2894 | 0,3065 |
| Yeni (müşterinin daha önce almadığı ürün) | 11.847 | 0,0152 | 0,0242 | 0,0483 |

Tekrar alınan ürünü ~13 kat daha iyi yakalıyor (tekrar hedeflerin ~%31'i ilk 10'da). Hedeflerin ~%95'i yeni ürün
olduğu için genel skoru ikinci satır belirliyor.

### 8.2 Geçmiş uzunluğu (eğitimdeki alışveriş günü sayısı)

| Alışveriş günü | n | NDCG@10 | Recall@10 | HitRate@10 |
|:---|---:|---:|---:|---:|
| 1 | 646 | 0,0199 | 0,0268 | 0,0578 |
| 2–4 | 1.615 | 0,0196 | 0,0305 | 0,0557 |
| 5–9 | 2.309 | 0,0210 | 0,0291 | 0,0592 |
| 10–19 | 3.359 | **0,0232** | 0,0334 | 0,0651 |
| 20+ | 4.062 | 0,0208 | 0,0318 | 0,0638 |

Kovalar arasında büyük fark yok; en çok alışveriş yapan müşteriler (20+) de ortalama düzeyde. Zaman ağırlığı uzun
geçmişin eski kısmını bastırdığı için müşterinin güncel ilgisi korunuyor. (Kova tanımı: AGENTS.md "Ekip
kararları" madde 1.)

---

## 9. Popülerlik yanlılığı (test, top-10 öneriler, 3 seed ortalaması)

| Görev / kapsam | Kapsama@10 | İlk-100 payı | Kova 1 | Kova 2 | Kova 3 | Kova 4 | Kova 5 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| next_distinct / T1 | 0,034 | 0,106 | **0,303** | 0,145 | 0,199 | 0,224 | 0,129 |
| next_distinct / T3 | 0,030 | 0,106 | 0,302 | 0,145 | 0,199 | 0,224 | 0,130 |

(Kovalar: havuz satış sayısına göre sıralanıp birikimli satış payı %20/40/60/80 sınırlarıyla bölünür; kova 1 =
satışların ilk %20'sini oluşturan en popüler ürünler.)

- Önerilerin **%30'u kova 1'den** (gerçek satışların %20'si): en popüler ürünlere yalnızca ~1,5 kat ağırlık;
  önerilerin ~%35'i satışların en az popüler %40'ından (kova 4–5).
- Önerilerin yalnızca **%11'i en çok satan 100 üründen**: öneriler popüler listeye çökmüyor, kişiselleşiyor.
- Kapsama düşük (havuzun **%3,4**'ü, ~3.200 farklı ürün): öneriler belli bir ürün kümesinde (yakın dönemde
  satılanlar) toplanıyor; τ 14'ün beklenen sonucu.

---

## 10. Sonuçlar neden böyle? (yorum)

**1. Zaman ağırlığı belirleyici.** Modada trend hızlı değişiyor; τ 14 gün ile son iki haftanın alışverişleri
öne çıkıyor. Ayar tablosunda τ'nun kaldırılması en büyük kaybı veriyor (bazdan %30–36 düşük, en iyi denemeden
~%40 düşük); eşiği aşan denemelerin hepsi τ 14.

**2. Optuna gerçekten iyileştirdi.** Seçilen ayar bazdan K33'te +0,002 (her seed'de) iyi ve bu fark testte de
R4'e karşı korunuyor (+0,0023). Kazanç büyük boyuttan (256) ve güçlü düzenlileştirmeden (reg ~0,9) geliyor:
büyük model aşırı öğrenmeden daha fazla müşteri-ürün ilişkisi taşıyor.

**3. Kişiselleştiriyor.** Öneriler popüler ürünlere çökmüyor (kova 1 %30, ilk-100 %11); yeni ürün görevinde de
güçlü. Uzun geçmişli müşterilerde düşüş yok.

**Yapılmayacak olan:** test sonucunu görüp ayarı ya da kodu değiştirip yeniden koşmak (K36).

---

## 11. Sınırlamalar ve açık işler

- **R4'e karşı farkın anlamlılığı** müşteri düzeyinde bootstrap ile gösterilecek (K37, Aşama 11); girdi
  `per_user_metrics_seed*.parquet`.
- **Diğer modellerle karşılaştırma:** diğer modellerin Optuna sonuçları geldiğinde ayrı belgede yapılır.
- **Ayar tek seed'de** (`hm-v1-tune`, seed 42); seçim K33'te `hm-v1` üzerinde 3 seed ile doğrulandı.
- **K27** bu turda ayrıca koşulmadı; K27 modelin gelecek veriye erişip erişmediğini sınar ve kodla ilgilidir.
  Model kodunda yalnızca `ARAMA_ALANI` eklendi, eğitim yolu aynı.
- **Cold-start** henüz ölçülmedi: ALS cold ürünü puanlayamaz; S2 ve T2 Aşama 10'da.
- **%20 örneklem:** sonuçlar `hm-v1` (274.008 müşteri) içindir; tam veriye genellenmez (K52, K54). %10 paketteki
  ayar sayıları ana sonuç değildir (K45).
- **Donanım:** yerel CPU (i7-12700H). Farklı makinede BLAS/iş parçacığı farkından son basamaklarda (~1e-5) oynama
  olabilir; seçim değişmez.

---

## 12. Yeniden üretme

1. Kod: `hm_model/als.py` (`856bd374…`), şablon `hm_model/sablon.py` (`3f63a9e3…`), koşucu
   `hm_model/optuna_ayar.py` (`abe1639d…`); Kaggle için aynı kod `kaggle_pasteable/HM_ALS_kaggle.py` içinde
   gömülü (Hücre 3, `OPTUNA_ADIM`).
2. Koşular (repo kökünden, Windows'ta `PYTHONUTF8=1`):
   ```
   python -m hm_model.optuna_ayar ayar    --model als
   python -m hm_model.optuna_ayar dogrula --model als
   python -m hm_model.optuna_ayar ana     --model als
   python -m hm_model.optuna_ayar test    --model als --test-onay
   ```
3. Girdiler: `hm-v1-tune`, `hm-v1` paketleri (puanlayıcı `09fc22f7…`).
4. Çıktı düzeni: `results_optuna/hm-v1-tune/als/val/optuna_000…019/`, `results_optuna/hm-v1/als/val/{optuna_000,
   optuna_010}/`, `results_optuna/hm-v1/als/{cv1,cv2,test}/optuna_010/`, `results_optuna/tuning/als_optuna.csv`,
   `results_optuna/optuna/als.db`.

---

## Ek: bağımsız doğrulama (10 Aralık 2026)

- **K37 eşlenik bootstrap** (test, `next_distinct`, T1, NDCG@10; model = müşteri başına 3 seed ortalaması; 2000
  tekrar, %95 yüzdelik, seed 0; n = 11.991): ALS − R4 +0,00227 [+0,00013, +0,00443], ALS − R3 +0,00536
  [+0,00337, +0,00729], ALS − R2 +0,00641 [+0,00427, +0,00867]. ALS − R4 aralığı sıfırı kıl payı dışlıyor; on
  karşılaştırma için Holm düzeltmesiyle anlamlı değil (p 0,11), seed 43 tek başına alındığında da aralık sıfırı
  içeriyor. Recall@10 ve HitRate@10'da ALS − R4 farkı sıfırdan ayırt edilemiyor. En savunulabilir ifade: ALS,
  NDCG@10'da R4 ile aynı düzeyde ya da biraz önde.
- **K33:** eşiği beş deneme aştı (7, 10, 11, 12, 13) ve birbirlerinden eşik içinde farklıydı (0,00088 < 0,001).
  K33 bu durumda en ucuzu seçtirir; kod yalnızca en iyiyi (deneme 10) doğruladı. Düzeltme ve karar AGENTS.md
  "Ekip kararları" madde 13; bu belgedeki sonuçlar deneme 10'a aittir.
- **Düzeltmeler:** §"tekrar hedeflerin %31'i ilk 10'da" ifadesindeki %31 HitRate@10'dur; hedeflerin payı
  (Recall@10) %28,9.
- Hesaplar `per_user_metrics_seed*.parquet` ve paketin puanlayıcısıyla yeniden hesaplanan R1-R4 üzerinden yapıldı;
  sonuç dosyaları repoda değildir.

