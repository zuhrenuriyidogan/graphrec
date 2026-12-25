# LightGCN-dikkat (v1.8): 2019 birincil testi (25 Aralık 2026)

Kaggle. `test_2019` (`hm-v1-2019`, seed 42/43/44, `sabit_epoch` 12, `optuna_000`) ve karışım testi (`HM_Karisim`).
Karışım seçimi testten önce commit edildi (`config/karisim_secim_lightgcn_dikkat.json`, sha256 `58d6ac85…`;
modelsiz `f6d3af6e…`). Karışım logunda DUR yok. 2020 `test` koşulmadı.

NDCG@10, next_distinct, 3 seed ortalaması (modelsiz seed'siz):

| Sürüm | T1 | T3 |
|---|---|---|
| ham | 0,011748 | 0,011502 |
| karışım | 0,018160 | 0,017802 |
| modelsiz | 0,016171 | 0,015847 |

Anlamlılık hesaplanmadı; karışım sonuçları keşiftir.

- `kosu_ozetleri/`: `test_2019` koşu dosyaları.
- `karisim/`: `HM_Karisim` çıktısı (val/cv/test, `config/`, özet tablolar).
- `loglar/`: karışım testi Kaggle logu.

Model ağırlıkları (`.pt`) depoda yok.
