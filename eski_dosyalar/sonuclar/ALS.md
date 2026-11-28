# ALS: sonuçlar ve yorum

> **Eski dosya (1. bulgu, eski K31 sabit tarama: baz + 4 varyant); kullanılmaz, yalnızca kayıt.** Ayar artık Optuna
> ile baştan yapılıyor (AGENTS.md "Ekip kararları" madde 10). Bu belgedeki sayılar yeni sonuçlarla aynı tabloya
> konmaz; Optuna koşuları bu testler görüldükten sonra başladı. Bkz. `eski_dosyalar/README.md`.

Bölüm 3, model 1 (ALS, `implicit` CPU). Ayar taraması (Aşama 7), validation + çapraz doğrulama (Aşama 8) ve nihai
test (Aşama 9) tamamlandı. Bütün koşular ortak şablonla (`hm_model/sablon.py`) ve tek puanlayıcıyla (K18) Kaggle'da
CPU üzerinde yapıldı; not defteri `kaggle_pasteable/HM_ALS_kaggle.py` (şablon ve model kodu değiştirilmeden), koşu
hücreleri [`kaggle_pasteable/kosular/HM_ALS_kosulari.py`](../kaggle_pasteable/kosular/HM_ALS_kosulari.py).

Sonuç dosyaları (`results/`, `tuning/`) repoda değildir; Kaggle not defterlerinin çıktılarındadır (herkese açık):
`aysuulusoy/hm-als-tune` (ayar), `aysuulusoy/hm-als-ana` (K33 + cv1/cv2), `aysuulusoy/hm-als-test` (test).
Girişsiz indirme: `https://www.kaggle.com/api/v1/kernels/output?userName=aysuulusoy&kernelSlug=<ad>` dosya
listesini ve indirme adreslerini verir (Aşama 11 birleştirmesi buradan okur).
Ölçüt her yerde `next_distinct`, T1 (sıcak havuz), NDCG@10.

---

## 1. Kısa özet

| | Değer |
|:---|:---|
| Seçilen ayar | `baz` (factors 128, reg 0,1, α 10, 3 iterasyon, τ 28 gün) |
| Sabit epoch (K35) | yok: ALS epoch'suz, iterasyon sayısı ayar parametresi (K21) |
| **Test, `next_distinct`, T1, NDCG@10** | **0,01917** (3 seed ortalaması; 0,01873 / 0,01990 / 0,01887) |
| Test, `next_distinct`, T1, Recall@10 / HitRate@10 | 0,02816 / 0,05707 |
| Referanslarla (test, NDCG@10) | R1 0,00528 < R2 0,01488 < R3 0,01593 < R4 0,01901 ≈ **ALS 0,01917** |

**Bir cümleyle:** ALS dört pencerenin hepsinde R1-R3'ü açıkça geçiyor; R4'ü (ilk 2 sıra müşterinin geçmişi, kalanı son 14 günün popülerleri)
val ve cv1'de geçiyor; cv2'de üç seed'in üçü de R4'ün az üstünde (+0,0002-0,0003), testte ise başa baş (üç seed'in
ikisi R4'ün altında). Anlamlılık bootstrap ile (K37).

---

## 2. Model

- **Girdi:** kesimden önceki tekil (müşteri, ürün) çiftleri (`veri.train`, date < cut).
- **Güven:** `c = 1 + α·w`, `w = exp(−yaş_gün / τ)`; τ yoksa `w = 1`. `yaş_gün` = çiftin eğitimdeki en son
  alışverişinden kesime gün (ekip kararı, AGENTS.md "Ekip kararları" madde 3).
- **Epoch yok:** model her koşuda bir kez fit edilir; `best_epoch` her koşuda 1, `stopped_by = single_fit`.
- **Cold ürünler:** eğitimde hiç alınmamış ürünler −1e9 alır (K42); S2 Aşama 10'da.

| Ayar | Baz | Varyant |
|:---|:---|:---|
| factors | 128 | `f256`: 256 |
| reg | 0,1 | |
| α | 10 | `alpha40`: 40 |
| iterations | 3 | |
| τ (gün) | 28 | `tau14`: 14; `tau_yok`: yok (w = 1) |

`baz_tekrar` baz ile aynı ayardır; K32 eşiği için ikinci koşu.

---

## 3. Yapılan koşular

| Aşama | Paket | Pencere | Ayar | Seed | Koşu | Süre (koşu başına) |
|:---|:---|:---|:---|:---|---:|:---|
| 6 (duman) | `hm-v1-smoke` (%1) | val | baz | 42 | 1 | - |
| 7 (ayar) | `hm-v1-tune` (%10) | val | baz, baz_tekrar + 4 varyant | 42 | 6 | ~1,4 dk (f256: 2,0 dk) |
| 7 (K33) | `hm-v1-ana` (%20) | val | baz, f256 | 42, 43, 44 | 6 | baz 2,4-2,5 dk, f256 3,6-3,7 dk |
| 8 (CV) | `hm-v1-ana` | cv1, cv2 | baz | 42, 43, 44 | 6 | 2,5-2,9 dk |
| 9 (test) | `hm-v1-ana` | test | baz | 42, 43, 44 | 3 | 1,3-1,4 dk |

Duman testi: K26 ve K27 geçti, NDCG@10 0,01689. Her koşuda şablon puanlayıcı sha256'sını (K18) ve kesim
kontrollerini (K26: eğitimde kesimden sonra olay yok + 3.000 örneğin düz dilimlemeyle karşılaştırılması) koşudan
önce yapar; biri geçmese koşu durur. Bütün koşular hatasız bitti. Süreler kaydedilen (Save & Run All) oturumların log'larından; tahmin ve puanlama dahildir ve Kaggle oturumuna göre
değişir. `hm-als-ana` iki kez kaydedildi (Version 1 ve 2); ikisinde de bütün NDCG@10 değerleri birebir aynı, yalnızca
süreler farklı: K33 baz 2,4-2,5 / 1,5 dk, f256 3,6-3,7 / 2,4 dk, cv 2,5-2,9 / 1,6-1,8 dk (v1 / v2). Saf eğitim
süresi (`params.train_seconds`): v1'de baz ~22 sn, v2'de baz 14-17 sn ve f256 52-60 sn; test 8-10 sn. Bu belgedeki
dosya kontrolleri (bölüm 7) not defterlerinin güncel sürümünün çıktısından yapıldı: `hm-als-tune` v4,
`hm-als-ana` v2, `hm-als-test` v1.

Paket boyutları (yükleme çıktısından):

| Paket | Pencere | Eğitim olayı | Müşteri | Sıcak havuz |
|:---|:---|---:|---:|---:|
| `hm-v1-tune` | val | 2.798.173 | 136.872 | 84.649 |
| `hm-v1-ana` | val | 5.611.114 | 274.008 | 91.999 |
| `hm-v1-ana` | test | 5.656.893 | 274.008 | 92.769 |

---

## 4. Ayar taraması (Aşama 7, `hm-v1-tune`, val, seed 42) ve K33

`tuning/als_tuning.csv`:

| Varyant | NDCG@10 | Bazdan fark | Eşik | Aştı mı | 3 seed doğrulaması | Seçilen |
|:---|---:|---:|---:|:---|:---|:---|
| **baz** | 0,016261 | 0 | 0,001 | - | | **evet** |
| baz_tekrar | 0,016261 | 0 | 0,001 | hayır | | |
| tau14 | 0,016149 | −0,000112 | 0,001 | hayır | | |
| tau_yok | 0,010794 | −0,005467 | 0,001 | hayır | | |
| f256 | 0,017371 | +0,001110 | 0,001 | **evet** | geçmedi | |
| alpha40 | 0,015972 | −0,000289 | 0,001 | hayır | | |

- **Eşik (K32):** baz ve baz_tekrar birebir aynı, eşik alt sınır 0,001. Altı koşu iki ayrı oturumda birebir
  aynı sonucu verdi.
- **K33 doğrulaması** (`hm-v1-ana`, val; ölçüt AGENTS.md "Ekip kararları" madde 7):

| | seed 42 | seed 43 | seed 44 | Ortalama |
|:---|---:|---:|---:|---:|
| baz | 0,01849 | 0,01821 | 0,01888 | 0,01853 |
| f256 | 0,01943 | 0,01916 | 0,01905 | 0,01921 |
| fark | +0,00094 | +0,00095 | +0,00017 | +0,00069 |

  Ortalama fark 0,001 eşiğinin altında -> **baz seçildi**. f256 her seed'de bazdan biraz iyi, ama kazanç seed
  yayılmasıyla aynı büyüklükte; kural gereği baz.
- **τ (zaman ağırlığı) en etkili ayar:** τ kaldırılınca NDCG@10 %34 düşüyor (0,0163 -> 0,0108); τ 14 ile 28 arasında
  fark yok. Yakın dönem alışverişlerine ağırlık vermek ALS'nin başarısının ana kaynağı.

---

## 5. Validation, çapraz doğrulama ve test (`hm-v1-ana`, baz, 3 seed)

NDCG@10; referanslar aynı pencerenin `refs_{pencere}.csv`'sinden.

| Pencere | seed 42 | seed 43 | seed 44 | **Ortalama** | R1 | R2 | R3 | R4 | ALS − R4 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cv1 | 0,01618 | 0,01631 | 0,01722 | **0,01657** | 0,00652 | 0,01153 | 0,01467 | 0,01549 | +0,0011 |
| cv2 | 0,01758 | 0,01753 | 0,01747 | **0,01753** | 0,00590 | 0,01218 | 0,01563 | 0,01729 | +0,0002 |
| val | 0,01849 | 0,01821 | 0,01888 | **0,01853** | 0,00533 | 0,01205 | 0,01467 | 0,01611 | +0,0024 |
| test | 0,01873 | 0,01990 | 0,01887 | **0,01917** | 0,00528 | 0,01488 | 0,01593 | 0,01901 | +0,0002 |

**Yorum:**
- **Tutarlı:** dört pencerede 0,0166-0,0192; seed'ler arası en büyük fark 0,0001-0,0012.
- **R1-R3'ü her pencerede açıkça geçiyor.** Genel ve yakın dönem popülerliğinden (R1, R2) ve müşterinin geçmiş
  ürünlerini öne koyan kuraldan (R3) daha iyi.
- **R4 ile karşılaştırma pencereye bağlı:** val'de +0,0024, cv1'de +0,0011 (üç seed'in üçü de R4'ün üstünde).
  cv2'de ortalama fark +0,0002: seed'ler çok yakın (yayılma 0,0001) ve üçü de R4'ün az üstünde (0,01747-0,01758
  > 0,01729), ama fark çok küçük. Testte ortalama fark +0,0002 seed yayılmasının (0,0012) içinde: seed 42 ve 44
  R4'ün altında (0,01873, 0,01887 < 0,01901), yalnızca seed 43 üstünde. "ALS R4'ten iyi" demek için müşteri
  düzeyinde bootstrap gerekir (K37, Aşama 9); seed yayılması müşteri örnekleme belirsizliğini ölçmez.
- Testte R2'nin sıçraması (0,0121 -> 0,0149) son haftalarda trendin güçlendiğini gösteriyor; ALS τ sayesinde bu
  trendi kısmen yakalıyor (LightFM hibrit yakalayamıyor: `sonuclar/LIGHTFM_HIBRIT.md`).

---

## 6. Nihai test: bütün metrikler

`summary_seed{42,43,44}.csv`'den; ortalama ± std (3 seed). Puanlayıcı alarmı hiçbir satırda yok.

| Görev | Kapsam | n | NDCG@10 | Recall@10 | Recall@20 | HitRate@10 | MRR@10 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| next_distinct | **T1** | 11.991 | **0,01917 ± 0,00064** | 0,02816 ± 0,00116 | 0,03997 ± 0,00092 | 0,05707 ± 0,00169 | 0,02410 ± 0,00035 |
| new_item | T1 | 11.847 | 0,01573 ± 0,00067 | 0,02341 ± 0,00086 | 0,03493 ± 0,00104 | 0,04823 ± 0,00157 | 0,01965 ± 0,00053 |
| next_distinct | T3 | 12.310 | 0,01846 ± 0,00056 | 0,02696 ± 0,00101 | 0,03815 ± 0,00090 | 0,05559 ± 0,00165 | 0,02347 ± 0,00034 |
| new_item | T3 | 12.169 | 0,01509 ± 0,00059 | 0,02234 ± 0,00073 | 0,03321 ± 0,00102 | 0,04695 ± 0,00153 | 0,01913 ± 0,00052 |

**Somut anlamı:** müşterilerin ~%5,7'sinde ilk 10 öneriden en az biri o hafta gerçekten satın alındı
(HitRate@10; LightFM hibritte %2,2). Satın alınan ürünlerin ~%4'ü ilk 20 öneride. Yeni ürün görevinde (`new_item`)
de skor yüksek kalıyor (0,0157): ALS yalnızca tekrar alımları değil, yeni ürünleri de yakalıyor. T3 (cold ürünler
dahil tam havuz) T1'den biraz düşük; ALS cold ürünü puanlayamadığı için beklenen (S2 Aşama 10'da).

### Nihai test hakkında not

Test penceresi danışmanın isteğiyle 28 Kasım'da, 3 Aralık dondurmasından önce koşuldu (`TEST_ONAY=True`). Seçim
(baz) test görülmeden, val üzerinde yapılmıştı; testten sonra hiçbir şey değiştirilmedi (K36). ALS epoch'suz
olduğu için sabit epoch (K35) gerekmez. Her seed bir kez koşuldu.

---

## 7. Sınırlamalar ve açık işler

- **K27** yalnızca `hm-v1-smoke`'ta koşuldu. K27 modelin özelliğini sınar (gelecek veriye erişip erişmediği), paket
  boyutuna bağlı değildir; kod aynı olduğu için yeterli sayıldı.
- **K25** (epoch 0 kontrolü) epoch'suz ALS için uygulanmaz.
- **Ayar** `hm-v1-tune`'da tek seed ile; doğrulama yalnızca eşiği aşan f256 için (K31-K33).
- **Kırılımlar ve popülerlik yanlılığı** bu belgede yok (her koşunun `groups` ve `popbias` dosyalarında);
  Aşama 11'de eklenecek. Bütün test metrikleri bölüm 6'da.
- **Kod ve kayıt kontrolü (21 koşunun hepsi, Kaggle çıktılarından betikle):** her `params_seed*.json`'da `code` =
  şablon `3f63a9e3…`, model `als.py` `bf84f965…` (AGENTS.md tablosuyla aynı); `config` varyantın beklenen ayarıyla
  aynı; cihaz `cpu` (`implicit` 0.7.3, Python 3.13). Her `run_manifest`'te (warm ve full) aynı iki sha256 ve
  `rules_version` 1.3. Her `summary`'de puanlayıcı alarmı yok. Hedef müşteri sayıları: tune 6.215, cv1 14.312,
  cv2 13.354, val 12.548, test 11.991. Ayar/val/cv koşularında doğrulama örneği 5.000 müşteri, seed 22 (K22);
  test koşularında yok (K36). `tuning/als_tuning.csv` K33 sonrası `f256 validated_3seed = false`, `baz selected`.
  Bütün NDCG@10 değerleri bu belgedeki tablolarla birebir aynı.
- **Cold-start** henüz ölçülmedi: ALS cold ürünü puanlayamaz; S2 ve T2 Aşama 10'da.
- **%20 örneklem:** sonuçlar `hm-v1` içindir; tam veriye genellenmez (K52, K54).

---

## 8. Yeniden üretme

1. Not defteri: `kaggle_pasteable/HM_ALS_kaggle.py` (şablon `3f63a9e3…`, model `bf84f965…` gömülü); CPU yeterli.
2. Döngü hücreleri: `kaggle_pasteable/kosular/HM_ALS_kosulari.py`.
3. Girdiler: `hm-v1-smoke`, `hm-v1-tune`, `hm-v1-ana`.
4. Çıktı düzeni: `results/hm-v1-tune/als/val/{varyant}/`, `results/hm-v1/als/{val,cv1,cv2,test}/baz/`,
   K33 için `results/hm-v1/als/val/f256/`, `tuning/als_tuning.csv`.

Aynı makinede aynı seed'le koşu tekrarlanırsa sonuç birebir aynı gelir (iki oturumda doğrulandı). Farklı
makinede (BLAS/iş parçacığı farkı) son basamaklarda ~1e-4'e kadar oynama olabilir; seçim değişmez.
