# ItemKNN (v1.8, `DEGISIKLIKLER_v1.8.md` §22)

Sunucu CPU'su, 25 Aralık 2026. §22 uyarınca ALS, FunkSVD ve GraphSAGE-dikkat test sonuçları görüldükten sonra
eklendi; ayar ve seçim yalnız validation ile yapıldı.

- Seçilen ayar: `optuna_007` (k = 100, shrink = 100, τ = 7 gün), N = 8.
- `sabit_epoch`: yok (epoch'suz model).
- Karışım seçimi: β = 32, γ = 16, biçim `sayi` — `config/karisim_secim_itemknn.json`, sha256
  `3676c760d8e3c6117a9de3197a7146cc18fe0910b51903db89aa787eea33d5f5`.
- K27 karışım sızıntı testi: geçti (hm-v1-tune, 60 müşteri).

T1 next_distinct NDCG@10 (val 3 seed, cv1/cv2 seed 42):

| Pencere | Ham | Karışım | Modelsiz | R4 |
|---|---|---|---|---|
| val | 0,015322 | 0,024019 | 0,018146 | 0,016106 |
| cv1 | 0,014421 | 0,023053 | 0,017285 | 0,015487 |
| cv2 | 0,014192 | 0,023152 | 0,018557 | 0,017285 |

Karışım, üç pencerede de R4 ve modelsiz karışım ölçütlerini geçti (`karisim_tablo.csv`).
Test bu kayıt yazılırken açılmadı.
