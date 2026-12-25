# MLP-dikkat karışım (§21) sonuçları

Bu klasör `HM_Karisim` (CPU, Kaggle) çıktısının küçük dosyalarını içerir (özetler, seçim ızgaraları, kayıtlar).
Tahmin ve kullanıcı başı metrik dosyaları (parquet) Kaggle çıktısında kalır.

Seçilen karışım (3 val seed): β = 2.0, γ = 2.0, biçim `ikili`, W = None, varyant optuna_000.
Seçim JSON sha256: `karisim_secim_mlp_dikkat.json` = `3b51e20f2c8655c9483231d2758700cf1e9708b773cb5216fe4aa5e439e25d90`,
`karisim_secim_modelsiz.json` = `f6d3af6e959787cb6506375a8f588bc27b57ed1b98e86a36c15fbe452bc3ec9d`
(JSON dosyalarının kendisi `config/` altında commit edilir).

NDCG@10, `next_distinct`, T1 (karışım "keşif" olarak ayrı raporlanır, ham sonuçlar değişmez):

| Pencere | Seed | Ham | Karışım |
|---|---|---|---|
| val | 42 | 0.011035 | 0.020138 |
| val | 43 | 0.011082 | 0.020076 |
| val | 44 | 0.010740 | 0.019178 |
| cv1 | 42 | 0.010128 | 0.016959 |
| cv2 | 42 | 0.011016 | 0.018304 |

Ham değerler `ana` çıktısındaki değerlerle aynıdır.

## Nasıl koşuldu

1. Tam `HM_Karisim` koşusu (val seçimi + val uygulaması + cv1 + cv2) 12 saatlik Kaggle CPU sınırına sığmadı:
   val adımları 34921. saniyede bitti, cv1 yarım kalırken 43212,6. saniyede iptal edildi. Log: `olcum_v1.8/loglar/mlp_dikkat_karisim_val_kaggle.log`.
2. Seçim JSON'ları bu koşunun çıktısından alındı (sha256 log'la aynı). cv1 ve cv2 ayrı bir not defterinde koşuldu
   (19880 s, tamamlandı): son kod hücresi, val seçimini atlayıp hazır JSON ile aynı komutu (`hm_model.karisim_kos uygula`)
   cv1 ve cv2 için çalıştıracak şekilde değiştirildi. `hm_model` dosyaları değişmedi. Log: `mlp_dikkat_karisim_cv_kaggle.log`.

Eksik: `karisim_ozet.csv`, `karisim_tablo.csv` ve modelsiz cv1/cv2 bu klasörde yok.
