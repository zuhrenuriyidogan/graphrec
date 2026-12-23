# GraphSAGE-dikkat sonuçları (v1.8)

Ekip sunucusu (RTX 2080 Ti; §20). Ölçüt: T1 `next_distinct` NDCG@10. Test açılmadı.

## hm-v1 val (seed 42, 43, 44)

| Deneme | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| 0 (seçilen) | 0,00741 | 0,00783 | 0,00774 |

## Seçilen ayar ve §21 karışımı

| Pencere | Ham | Karışım | Modelsiz | R4 | Modelsize fark [%95] | R4 ölçütü | Modelsiz ölçütü |
|---|---|---|---|---|---|---|---|
| val | 0,00766 | 0,01860 | 0,01815 | 0,01611 | 0,00045 [-0,00018; 0,00110] | GEÇTİ | KALDI |
| cv1 | 0,00446 | 0,01872 | 0,01729 | 0,01549 | 0,00144 [0,00076; 0,00213] | GEÇTİ | GEÇTİ |
| cv2 | 0,00596 | 0,01847 | 0,01856 | 0,01729 | -0,00009 [-0,00081; 0,00063] | GEÇTİ | KALDI |

Ham sonuç birincildir; karışım "keşif" olarak raporlanır (§21).
Karışımın R4 üstündeki skoru modele yüklenemez: val ve cv2'de modelsiz kontrolden fark ayırt edilemiyor.

`sabit_epoch = 8`. `dogrula`: eşiği aşan deneme yok, baz seçildi.

## Seçim dosyaları (sha256)

- `karisim_secim_graphsage_dikkat.json`: `a809c1a8638dde758deb7db909996af7174d80f9e67c311345282f4ffde0a262`
- `karisim_secim_modelsiz.json`: `f6d3af6e959787cb6506375a8f588bc27b57ed1b98e86a36c15fbe452bc3ec9d`

Resmî `config/` commit'i testten önce ayrıca yapılır; dosyalar açılıp yeniden kaydedilmez.

## Dosyalar

| Klasör | İçerik |
|---|---|
| `tuning/` | deneme tablosu, `olcum` raporu, Optuna veritabanı |
| `kosu_ozetleri/` | koşu dosyaları ve tahminler (kullanıcılar yalnız `cust_idx`); ağırlıksız |
| `karisim/` | seçim JSON'ları, özet ve tablo, ızgara, karışım tahminleri |
| `loglar/` | sunucu logları |

**Ağırlıklar (yalnız val):** `agirlik-graphsage_dikkat-v1.8.zip` (sha256 `557b2d09287b497d2d09e499cd2eec25f08d4f0c298ee4eedb731a1a7a5440e5`); GitHub Releases'e elle yüklenir; etiket `agirlik-graphsage_dikkat-v1.8`. İçerik: seçilen ayar, `hm-v1` val seed 42, 43, 44 ağırlıkları ve `params` dosyaları. cv1 ve cv2 ağırlıkları yüklenmez, koşuldukları makinede saklanır.
