# ALS sonuçları (v1.8)

Yerel bilgisayar (CPU). Ölçüt: T1 `next_distinct` NDCG@10. Test açılmadı.

## hm-v1 val (seed 42, 43, 44)

| Deneme | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| 0 | 0,01864 | 0,01877 | 0,01919 |
| 7 (seçilen) | 0,02197 | 0,02140 | 0,02117 |

## Seçilen ayar ve §21 karışımı

| Pencere | Ham | Karışım | Modelsiz | R4 | Modelsize fark [%95] | R4 ölçütü | Modelsiz ölçütü |
|---|---|---|---|---|---|---|---|
| val | 0,02151 | 0,02392 | 0,01815 | 0,01611 | 0,00578 [0,00442; 0,00718] | GEÇTİ | GEÇTİ |
| cv1 | 0,02051 | 0,02170 | 0,01729 | 0,01549 | 0,00441 [0,00312; 0,00569] | GEÇTİ | GEÇTİ |
| cv2 | 0,02099 | 0,02319 | 0,01856 | 0,01729 | 0,00463 [0,00326; 0,00600] | GEÇTİ | GEÇTİ |

Ham sonuç birincildir; karışım "keşif" olarak raporlanır (§21).

## Seçim dosyaları (sha256)

- `karisim_secim_als.json`: `0c2b2fae6443b928626a5a27ceb50117bd07f2145eaec3333a119819963b0f4b`
- `karisim_secim_modelsiz.json`: `f6d3af6e959787cb6506375a8f588bc27b57ed1b98e86a36c15fbe452bc3ec9d`

Resmî `config/` commit'i testten önce ayrıca yapılır; dosyalar açılıp yeniden kaydedilmez.

## Dosyalar

| Klasör | İçerik |
|---|---|
| `tuning/` | deneme tablosu, `olcum` raporu, Optuna veritabanı |
| `kosu_ozetleri/` | koşu dosyaları ve tahminler (kullanıcılar yalnız `cust_idx`); ağırlıksız |
| `karisim/` | seçim JSON'ları, özet ve tablo, ızgara, karışım tahminleri |
| `loglar/` | karışım ve `olcum` logları; yerel `ayar`/`dogrula`/`ana` logu saklanmadı |

**Ağırlıklar (yalnız val):** `agirlik-als-v1.8.zip` (sha256 `b0878bc09aa0e2aec55ead378c30ba0b069413b17ac41208bb3462f57841e64c`); GitHub Releases'e elle yüklenir; etiket `agirlik-als-v1.8`. İçerik: seçilen ayar, `hm-v1` val seed 42, 43, 44 ağırlıkları ve `params` dosyaları. cv1 ve cv2 ağırlıkları yüklenmez, koşuldukları makinede saklanır.

## sabit_epoch (K35)

ALS epoch tabanlı değildir; `sabit_epoch` yoktur.
