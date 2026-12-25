# LightFM-dikkat sonuçları (v1.8, C hesabı)

Bütün LightFM-dikkat sonuçları bu klasörde. Duman ve `olcum` kayıtları `sonuclar/olcum_v1.8/` altında.
İki kip: `hibrit` (ayar, dogrula, ana) ve `id` (yalnız ana; hibritin seçtiği ayarla). İki kipin karışımı (§21) da burada.
**Sabit epoch'lar: hibrit 15, id 19. Seçim dosyaları `config/`'te (testten önce commit edildi). Birincil test (`hm-v1-2019`)
bitti (24–25 Aralık); ikincil 2020 testi (`hm-v1-ana`) de bitti (25 Aralık).**

Hepsi Kaggle, Tesla T4. Bütün koşularda şablon sha256 `e0348c38…`, model sha256 `d951d4c5…`; ikisi de repodaki
dosyalarla aynı. `alarm` hiçbir koşuda yok, `DUR` yok.

## `ayar` (tune val, seed 42, N = 8; 22 Aralık 2026)

4.515 s. Deneme 0 ve 1 `olcum` koşularıdır (baz ×2, iki koşu aynı; eşik 0,001). Model `ayar` sırasında deneme 2'den
devam etti.

| Deneme | d | lr | l2 | id_drop | tau | T1 next_distinct NDCG@10 | Baza fark | En iyi epoch | Farklı ürün (ilk 10) | En sık ürünü gören |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (baz) | 64 | 0,0020 | 1,0e-4 | 0,20 | 14 | 0,013966 | 0 | 13 | 5.414 | %18,7 |
| 1 (baz tekrar) | 64 | 0,0020 | 1,0e-4 | 0,20 | 14 | 0,013966 | 0 | 13 | 5.414 | %18,7 |
| 2 | 32 | 0,0015 | 1,2e-5 | 0,37 | 56 | 0,012504 | −0,0015 | 3 | 915 | %45,7 |
| 3 | 32 | 0,0006 | 2,2e-5 | 0,28 | 56 | 0,012349 | −0,0016 | 7 | 839 | %56,9 |
| 4 | 32 | 0,0048 | 8,7e-6 | 0,56 | 28 | 0,011531 | −0,0024 | 3 | 3.827 | %24,0 |
| 5 | 64 | 0,0014 | 1,3e-4 | 0,48 | 28 | 0,013526 | −0,0004 | 3 | 2.056 | %41,6 |
| **6** | 64 | 0,0012 | 2,4e-4 | 0,19 | 7 | **0,015635** | **+0,0017** | 13 | 4.810 | %16,0 |
| 7 | 128 | 0,0072 | 1,1e-4 | 0,34 | 56 | 0,010184 | −0,0038 | 5 | 8.193 | %10,4 |

K33 adayı yalnız deneme 6. Ürün sayıları sıcak havuz tahmin dosyalarından (next_distinct, 6.215 müşteri).

## `dogrula` (hm-v1 val, seed 42/43/44; 23 Aralık 2026)

10.865 s (3 sa 1 dk). 12.548 müşteri.

| Deneme | Seed 42 | Seed 43 | Seed 44 | Ortalama T1 next_distinct NDCG@10 | En iyi epoch |
|---|---|---|---|---|---|
| 0 (baz) | 0,016564 | 0,016116 | 0,015487 | **0,016056** | 3 / 5 / 4 |
| 6 | 0,017723 | 0,017203 | 0,017024 | **0,017316** | 16 / 15 / 17 |

**Seçim (K33): deneme 6** (`optuna_006`: d 64, lr 0,00122, l2 2,38e-4, id_drop 0,195, tau 7). Fark +0,00126 > eşik
0,001; üç seed'in üçünde de bazdan yüksek.

## `ana` (hibrit; 23 Aralık 2026)

2.443 s. val seed 42/43/44 `dogrula`dan alındı (`ATLA (var)`), yeniden koşulmadı; cv1 ve cv2 seed 42 koşuldu.

| Pencere | Seed | T1 next_distinct NDCG@10 | En iyi epoch | Farklı ürün (ilk 10) | En sık ürünü gören |
|---|---|---|---|---|---|
| val | 42 / 43 / 44 | 0,017723 / 0,017203 / 0,017024 | 16 / 15 / 17 | 7.578 / 7.434 / 7.686 | %20,8 / %24,2 / %20,7 |
| cv1 | 42 | 0,015294 (14.312 müşteri) | 1 | 1.132 | %68,2 |
| cv2 | 42 | 0,017620 (13.354 müşteri) | 4 | 4.144 | %36,3 |

**K35: e = [1, 4, 15, 16, 17] → `sabit_epoch = 15`** (hibrit). Test öncesi commit edilir.

Not: cv1'de en iyi epoch 1. Sonraki epoch'larda NDCG@10 0,0148'den 0,0126–0,0146 arasına indi ve sabır doldu. 1. epoch
modeli popülerliğe yakın (en sık ürün listelerin %68'inde). Kural değişmez; `sabit_epoch` medyanla seçilir.

## `ana` (id; 23 Aralık 2026)

9.143 s (2 sa 32 dk). `id` kipi ayar koşmaz; hibritin seçtiği `optuna_006` ile val seed 42/43/44, cv1 ve cv2 seed 42.

| Pencere | Seed | T1 next_distinct NDCG@10 | En iyi epoch | Farklı ürün (ilk 10) | En sık ürünü gören |
|---|---|---|---|---|---|
| val | 42 / 43 / 44 | 0,013750 / 0,013330 / 0,014420 (ort. 0,013836) | 19 / 13 / 25 | 5.927 / 4.734 / 6.733 | %15,4 / %13,6 / %13,9 |
| cv1 | 42 | 0,013795 | 11 | 4.643 | %14,3 |
| cv2 | 42 | 0,015384 | 54 | 8.038 | %12,8 |

**K35: e = [11, 13, 19, 25, 54] → `sabit_epoch = 19`** (id). id, hibritten düşük (val 0,0138'e karşı 0,0173):
ürün özellikleri kullanılmıyor.

## Karışım (§21; hm-v1 val'de seçildi, cv1/cv2'de sabit; 23 Aralık 2026)

Kaggle, CPU (Accelerator None). Hibrit 5.261 s, id 4.568 s. `karisim_secim_modelsiz.json` iki koşuda da `config/`'teki
ile aynı (`f6d3af6e…`).

| Kip | β | γ | h | Seçim dosyası sha256 |
|---|---|---|---|---|
| hibrit | 4 | 2 | `sayi` | `ccaa422986b5c7dcb75925582b690925d7c4f25641286df7965d1ef4db05d169` |
| id | 8 | 4 | `sayi` | `66f7676bf7aa30109714a792c7864195538ac7c73fc52b49fba2a7b8440dc8e8` |

T1 next_distinct NDCG@10 ×1000 (val 3 seed ortalaması; cv1, cv2 seed 42). Parantez: karışım − modelsiz, müşteri eşli %95 GA.

| Kip | Pencere | Ham | Karışım | Modelsiz | R4 | Karışım − modelsiz |
|---|---|---|---|---|---|---|
| hibrit | val | 17,32 | **25,10** | 18,15 | 16,11 | 6,95 [5,64; 8,28] |
| hibrit | cv1 | 15,29 | **21,03** | 17,29 | 15,49 | 3,74 [2,67; 4,83] |
| hibrit | cv2 | 17,62 | **24,12** | 18,56 | 17,29 | 5,56 [4,22; 6,92] |
| id | val | 13,84 | **21,08** | 18,15 | 16,11 | 2,93 [2,04; 3,84] |
| id | cv1 | 13,80 | **20,76** | 17,29 | 15,49 | 3,47 [2,52; 4,43] |
| id | cv2 | 15,38 | **23,00** | 18,56 | 17,29 | 4,45 [3,22; 5,69] |

Kabul (ii) hm-v1 val: iki kipte de GEÇTİ; R4 ve modelsiz ölçütleri bütün pencerelerde GEÇTİ. Bunlar keşif sonuçları
(Holm ailesine girmez); val'de seçildiği için val iyimser.

## Test (birincil, `hm-v1-2019`; 24–25 Aralık 2026)

`OPTUNA_ADIM = "test_2019"`, `optuna_006`, seed 42/43/44, 3 seed'in üçü `durma=fixed_epochs` (hibrit 15, id 19 epoch).
Kaggle, Tesla T4; hibrit 2.281 s, id ~1.740 s. Karışım testi (`HM_Karisim`, `TEST_PAKET = "hm-v1-2019"`, CPU) yalnız
`config/`'teki seçimi uyguladı: seçim sha256 hibrit `ccaa4229…`, id `66f7676b…`, modelsiz `f6d3af6e…` (üçü de
`config/`'tekiyle aynı). Karışımın ham satırları `test_2019` koşusuyla birebir aynı. `alarm` yok, `DUR` yok.

NDCG@10 ×1000 (T1: 11.329 müşteri next_distinct, 11.207 new_item; T3: 11.473 / 11.353).

| Kip | Sürüm | next_distinct T1 (s42 / s43 / s44) | Ort. | new_item T1 | next_distinct T3 | new_item T3 |
|---|---|---|---|---|---|---|
| hibrit | ham | 16,79 / 16,37 / 16,97 | **16,71** | 16,34 | 16,08 | 15,69 |
| hibrit | karışım | 22,47 / 22,87 / 22,61 | **22,65** | 17,42 | 22,17 | 17,03 |
| id | ham | 13,83 / 15,05 / 13,59 | **14,15** | 12,91 | 13,81 | 12,55 |
| id | karışım | 18,80 / 20,06 / 19,07 | **19,31** | 13,34 | 18,94 | 13,07 |
| modelsiz | karışım | 16,17 (seed'siz) | 16,17 | 9,89 | 15,85 | 9,69 |

new_item, T3 sütunları 3 seed ortalaması. Val'deki sıra testte de aynı: hibrit > id; karışım iki kipte de
~5–6 puan ekliyor ve modelsizi geçiyor. Ham id (14,15) modelsizin (16,17) altında. Karışım satırları keşiftir (Holm
ailesine girmez); seed ortalaması, eşli bootstrap ve diğer modellerle karşılaştırma `HM_Tablolar`'da yapılır.

## Test (ikincil, 2020 `test` penceresi, `hm-v1-ana`; 25 Aralık 2026)

`OPTUNA_ADIM = "test"`, `optuna_006`, seed 42/43/44, hepsi `durma=fixed_epochs` (hibrit 15, id 19). Kaggle, Tesla T4;
hibrit 3.960 s, id 2.789 s. Karışım testi `TEST_PAKET = "hm-v1-ana"` ile, aynı seçim dosyalarıyla (hibrit `ccaa4229…`, id
`66f7676b…`, modelsiz `f6d3af6e…`); karışım 1.797 s / 1.573 s (CPU). Ham satırlar test koşusuyla aynı. `alarm` yok, `DUR` yok.

NDCG@10 ×1000 (T1: 11.991 müşteri next_distinct, 11.847 new_item; T3: 12.310 / 12.169).

| Kip | Sürüm | next_distinct T1 (s42 / s43 / s44) | Ort. | new_item T1 | next_distinct T3 | new_item T3 |
|---|---|---|---|---|---|---|
| hibrit | ham | 17,25 / 18,49 / 18,17 | **17,97** | 17,46 | 17,17 | 16,67 |
| hibrit | karışım | 27,86 / 28,20 / 27,95 | **28,00** | 22,64 | 26,98 | 21,73 |
| id | ham | 14,34 / 14,12 / 15,46 | **14,64** | 12,82 | 14,09 | 12,29 |
| id | karışım | 23,48 / 23,11 / 23,74 | **23,44** | 17,17 | 22,59 | 16,44 |
| modelsiz | karışım | 20,58 (seed'siz) | 20,58 | 14,66 | 19,84 | 14,03 |

Sıra 2019 ile aynı: hibrit > id; karışım iki kipte de modelsizi geçiyor; ham hibrit ve ham id modelsizin altında
(2020'de modelsiz daha güçlü). Birincil sonuç 2019'dur; 2020 ikincildir.

## Dosyalar

- `kosu_ozetleri/`: koşu çıktıları (`summary`, `params`, `run_manifest`, `curve`, `groups`, `popbias`,
  `per_user_metrics`, `predictions_top20_*`). Dizin düzeni Kaggle `results/` ile aynı; test: 2019 `hm-v1-2019/…/test/`, 2020 `hm-v1/…/test/`.
- `tuning/`: `lightfm_dikkat_hibrit_optuna.csv` (K32–K33 tablosu), `lightfm_dikkat_hibrit.db` (Optuna),
  `olcum_lightfm_dikkat_hibrit.json`.
- `karisim/{hibrit,id}/`: `HM_Karisim` çıktısı (`config/` seçim dosyaları, `karisim_sonuc/`, `karisim_ozet.csv`,
  `karisim_tablo.csv`); test: `karisim_sonuc/hm-v1-2019/` + `karisim_ozet_test_2019.csv`, `karisim_sonuc/hm-v1/*/test/` + `karisim_ozet_test_2020.csv`.
- `loglar/`: `ayar`, `dogrula`, `ana` (hibrit, id), karışım ve test (`*_test2019_kaggle.log`, `*_test2020_kaggle.log`) Kaggle logları.

**Konmayanlar:** model ağırlıkları (`.pt`). Onlar Kaggle'daki `hm-lightfm-dikkat` notebook sürümlerinin Output'unda;
o sürümleri silmeyin.
