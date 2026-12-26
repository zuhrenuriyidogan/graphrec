# MLP-dikkat sonuçları (v1.8, D hesabı; 22–23 Aralık 2026)

Kaggle, Tesla T4. Sıra: `ayar` → `ana` → `dogrula` (`ayar`da eşiği aşan deneme olmadığı için `dogrula`
koşu yapmadı; seçim sırası sonucu değiştirmez).

## Seçim (K33)

N = 8 denemenin hiçbiri bazı 0,001'den fazla geçmedi (en yüksek: deneme 3, tune val 0,011162; baz 0,010861).
**Seçilen: baz (deneme 0)** — d 64, dropout 0,2, id_drop 0,2, katmanlar 128-64, l2 0,0001, lr 0,002, τ 14.

## `ana` (`hm-v1`; T1 next_distinct)

| Pencere | Seed | NDCG@10 | Recall@10 | En iyi epoch | Farklı ürün (ilk 10, sıcak havuz) | En sık ürünü gören |
|---|---|---|---|---|---|---|
| val | 42 | 0,011035 | 0,017049 | 6 | 4679 | %31,9 |
| val | 43 | 0,011082 | 0,017989 | 3 | 3396 | %52,8 |
| val | 44 | 0,010740 | 0,018486 | 2 | 1616 | %55,1 |
| cv1 | 42 | 0,010128 | 0,016493 | 1 | 397 | %69,6 |
| cv2 | 42 | 0,011016 | 0,018171 | 1 | 430 | %83,4 |

Val ortalaması **0,010952**. **`sabit_epoch = 2`** (K35: epoch'lar 1, 1, 2, 3, 6; alt medyan). Testten önce
`main`'e girmeli.

## Sınırlamalar

- Ham model val'de modelsiz referansların bir kısmının altında (`hm-v1` val NDCG@10: R1 0,0053, R2 0,0120,
  R3 0,0147, R4 0,0161). Karışım adımı (`HM_Karisim`) MLP için henüz koşulmadı.
- cv1/cv2'de en iyi epoch 1 ve listeler dar: kullanıcıların %70–83'ü aynı ürünü ilk 10'da görüyor.

## Denetim (23 Aralık)

13 koşunun (8 tune, 5 `hm-v1`) şablon ve model sha256'ları repodaki dosyalarla aynı; özet NDCG@10 kullanıcı
başı metriklerin ortalamasına eşit; Optuna veritabanında 8 deneme de COMPLETE; test penceresi yok.

## Dosyalar

| Yer | İçerik |
|---|---|
| `tuning/` | `mlp_dikkat_optuna.csv`, `olcum_mlp_dikkat.json` |
| `kosu_ozetleri/` | params, run_manifest, summary, curve, popbias, groups |
| `../olcum_v1.8/loglar/` | `mlp_dikkat_{ayar,ana,dogrula}_kaggle.log` |

**Eklenenler (23 Aralık):** koşu klasörlerindeki `predictions_top20_{warm,full}` ve `per_user_metrics`
dosyaları ile `tuning/` altındaki Optuna veritabanı (rapor, güven aralığı ve ek analiz için; kullanıcılar
yalnız `cust_idx` ile). **Konmayanlar:** model ağırlıkları (`.pt`; büyük, bir kısmı GitHub sınırı olan 100 MB'ın
üstünde). Onlar Kaggle'daki notebook sürümünün Output'undadır; o sürümü silmeyin.

**Ağırlıklar:** GitHub Releases, `agirlik-mlp_dikkat-v1.8` (seçilen ayar, `hm-v1`: val (seed 42, 43, 44), cv1, cv2). Diğer denemelerin ağırlıkları
yalnız Kaggle Output'undadır.

## Birincil test (`test_2019`, 25 Aralık 2026)

`HM_MLP_dikkat_ayar` Version 4, GPU T4 x2, `OPTUNA_SABIT_EPOCH = 2` (K35), paket `hm-v1-2019`, seçilen ayar `optuna_000`.
Bir kez koşuldu (840,6 s); `test_2019` tekrar koşulmaz. `next_distinct`, T1, NDCG@10:

| Seed | NDCG@10 |
|---|---|
| 42 | 0,008541 |
| 43 | 0,010243 |
| 44 | 0,010604 |
| Ortalama | 0,009796 |

Dosyalar: `kosu_ozetleri/hm-v1-2019/mlp_dikkat/test/optuna_000/` (özetler, params, kullanıcı başı metrikler, tahminler).
Log: `../olcum_v1.8/loglar/mlp_dikkat_test_2019_kaggle.log`. Ağırlıklar (`.pt`) Kaggle çıktısındadır. Karışım testi aşağıda.

## Karışım testi (`HM_Karisim`, `hm-v1-2019`, 25 Aralık 2026)

Kaggle, CPU (Accelerator None), 20.960,6 s. `TEST_PAKET = "hm-v1-2019"`, `TEST_ONAY = True`. Seçim `config/`'teki dosyayla aynı:
`karisim_secim_mlp_dikkat.json` sha256 `3b51e20f…` (β = 2, γ = 2, `ikili`), modelsiz `f6d3af6e…`. Üç seed (42/43/44) ve modelsiz bir kez koşuldu.
Karışımın ham satırları `test_2019` koşusuyla birebir aynı. `alarm` yok, `DUR` yok.

NDCG@10 ×1000 (T1: 11.329 müşteri next_distinct, 11.207 new_item; seed 42 / 43 / 44):

| Sürüm | next_distinct T1 (s42 / s43 / s44) | Ort. | new_item T1 | next_distinct T3 | new_item T3 |
|---|---|---|---|---|---|
| ham | 8,54 / 10,24 / 10,60 | **9,80** | 9,47 | 9,57 | 9,26 |
| karışım | 16,62 / 16,98 / 16,67 | **16,76** | 10,79 | 16,41 | 10,54 |
| modelsiz | 16,17 (seed'siz) | 16,17 | 9,89 | 15,85 | 9,69 |

Karışım, modelsizi next_distinct'te +0,59 puan geçti (T1); fark küçük, anlamlılık hesaplanmadı (keşif, Holm ailesine girmez).
Ham MLP modelsizin altında.

Dosyalar: `karisim/karisim_sonuc/hm-v1-2019/`, `karisim/karisim_ozet_test_2019.csv`;
log: `../olcum_v1.8/loglar/mlp_dikkat_karisim_test2019_kaggle.log`.

## İkincil test (2020 `test`, `hm-v1-ana`; 26 Aralık 2026)

`HM_MLP_dikkat_ayar`, `OPTUNA_ADIM = "test"`, GPU T4 x2, `OPTUNA_SABIT_EPOCH = 2` (K35), seçilen ayar `optuna_000`, seed 42/43/44.
Bir kez koşuldu (1.245 s). Eski koşularda görülmüş 2020 haftasıdır; birincil sonuç 2019'dur. `alarm` yok, `DUR` yok.

NDCG@10 ×1000 (T1: 11.991 müşteri next_distinct, 11.847 new_item; T3: 12.310 / 12.169; seed 42 / 43 / 44):

| Görev | T1 (s42 / s43 / s44) | Ort. | T3 Ort. |
|---|---|---|---|
| next_distinct | 12,56 / 15,00 / 14,12 | **13,90** | 13,31 |
| new_item | 12,13 / 14,52 / 13,58 | 13,41 | 12,83 |

Dosyalar: `kosu_ozetleri/hm-v1/mlp_dikkat/test/optuna_000/`; log: `../olcum_v1.8/loglar/mlp_dikkat_test_2020_kaggle.log`.
Ağırlıklar (`.pt`) Kaggle çıktısındadır. Karışımın 2020 testi aşağıda.

## Karışım testi (`HM_Karisim`, `hm-v1-ana` 2020 `test`, ikincil; 26 Aralık 2026)

Kaggle, CPU (Accelerator None), 19.397,7 s. `TEST_PAKET = "hm-v1-ana"`, `TEST_ONAY = True`. Seçim dosyaları 2019 koşusuyla aynı:
`karisim_secim_mlp_dikkat.json` sha256 `3b51e20f…`, modelsiz `f6d3af6e…`. Üç seed ve modelsiz bir kez koşuldu.
Karışımın ham satırları `test` koşusuyla birebir aynı (0,012563 / 0,015005 / 0,014119). `alarm` yok, `DUR` yok. Birincil sonuç 2019'dur.

NDCG@10 ×1000 (T1: 11.991 müşteri next_distinct, 11.847 new_item; T3: 12.310 / 12.169; seed 42 / 43 / 44):

| Sürüm | next_distinct T1 (s42 / s43 / s44) | Ort. | new_item T1 | next_distinct T3 | new_item T3 |
|---|---|---|---|---|---|
| ham | 12,56 / 15,00 / 14,12 | **13,90** | 13,41 | 13,31 | 12,83 |
| karışım | 21,22 / 22,05 / 21,36 | **21,54** | 16,23 | 20,75 | 15,54 |
| modelsiz | 20,58 (seed'siz) | 20,58 | 14,66 | 19,84 | 14,03 |

Karışım, modelsizi next_distinct'te +0,96 puan geçti (T1); anlamlılık hesaplanmadı (keşif, Holm ailesine girmez). Ham MLP modelsizin altında.

Dosyalar: `karisim/karisim_sonuc/hm-v1/`, `karisim/karisim_ozet_test_2020.csv`;
log: `../olcum_v1.8/loglar/mlp_dikkat_karisim_test2020_kaggle.log`.
