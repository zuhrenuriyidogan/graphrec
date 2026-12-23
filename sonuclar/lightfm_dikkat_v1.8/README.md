# LightFM-dikkat sonuçları (v1.8, C hesabı)

Bütün LightFM-dikkat sonuçları bu klasörde. Duman ve `olcum` kayıtları `sonuclar/olcum_v1.8/` altında.
Kip şimdilik yalnız `hibrit`; `id` kipinin `ana` koşusu sürüyor, bitince buraya eklenir.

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

## Dosyalar

- `kosu_ozetleri/`: koşu çıktıları (`summary`, `params`, `run_manifest`, `curve`, `groups`, `popbias`,
  `per_user_metrics`, `predictions_top20_*`). Dizin düzeni Kaggle `results/` ile aynı.
- `tuning/`: `lightfm_dikkat_hibrit_optuna.csv` (K32–K33 tablosu), `lightfm_dikkat_hibrit.db` (Optuna),
  `olcum_lightfm_dikkat_hibrit.json`.
- `loglar/`: `ayar`, `dogrula`, `ana` Kaggle logları.

**Konmayanlar:** model ağırlıkları (`.pt`). Onlar Kaggle'daki `hm-lightfm-dikkat` notebook sürümlerinin Output'unda;
o sürümleri silmeyin.
