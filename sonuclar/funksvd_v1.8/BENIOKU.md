# FunkSVD sonuçları (v1.8)

Yerel bilgisayar (RTX 4060). Ölçüt: T1 `next_distinct` NDCG@10. Test açılmadı.

## hm-v1 val (seed 42, 43, 44)

| Deneme | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| 0 | 0,00908 | 0,00998 | 0,01065 |
| 7 (seçilen) | 0,01458 | 0,01418 | 0,01400 |

## Seçilen ayar ve §21 karışımı

| Pencere | Ham | Karışım | Modelsiz | R4 | Modelsize fark [%95] | R4 ölçütü | Modelsiz ölçütü |
|---|---|---|---|---|---|---|---|
| val | 0,01425 | 0,01904 | 0,01815 | 0,01611 | 0,00090 [0,00022; 0,00161] | GEÇTİ | GEÇTİ |
| cv1 | 0,01338 | 0,01925 | 0,01729 | 0,01549 | 0,00197 [0,00125; 0,00269] | GEÇTİ | GEÇTİ |
| cv2 | 0,01320 | 0,01929 | 0,01856 | 0,01729 | 0,00073 [-0,00010; 0,00157] | GEÇTİ | KALDI |

Ham sonuç birincildir; karışım "keşif" olarak raporlanır (§21).
cv2'de modelsiz kontrolden fark ayırt edilemiyor.

## Seçim dosyaları (sha256)

- `karisim_secim_funksvd.json`: `cd7455a8cdd8919948f99beed9b17cc270c9f4ad0a5f7fd9c56718fa91c0c42c`
- `karisim_secim_modelsiz.json`: `f6d3af6e959787cb6506375a8f588bc27b57ed1b98e86a36c15fbe452bc3ec9d`

Resmî `config/` commit'i testten önce ayrıca yapılır; dosyalar açılıp yeniden kaydedilmez.

## Dosyalar

| Klasör | İçerik |
|---|---|
| `tuning/` | deneme tablosu, `olcum` raporu, Optuna veritabanı |
| `kosu_ozetleri/` | koşu dosyaları ve tahminler (kullanıcılar yalnız `cust_idx`); ağırlıksız |
| `karisim/` | seçim JSON'ları, özet ve tablo, ızgara, karışım tahminleri |
| `loglar/` | karışım ve `olcum` logları; yerel `ayar`/`dogrula`/`ana` logu saklanmadı |

**Ağırlıklar:** `agirlik-funksvd-v1.8.zip` (sha256 `9862a071b4debfa3fbcb9d0fcd811a3fd130592067cafed41f73936195066e93`); GitHub Releases'e elle yüklenir; etiket `agirlik-funksvd-v1.8`. İçerik: (seçilen ayar, `hm-v1`: val seed 42, 43, 44; cv1; cv2).

## sabit_epoch (K35)

`ana` en iyi epoch: val 7 / 3 / 13, cv1 3, cv2 1. Alt medyan: **`sabit_epoch = 3`**.
