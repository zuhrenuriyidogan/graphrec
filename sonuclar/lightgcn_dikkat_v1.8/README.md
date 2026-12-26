# LightGCN-dikkat (v1.8): 2019 birincil ve 2020 ikincil testi (25–26 Aralık 2026)

Kaggle. `test_2019` (`hm-v1-2019`, seed 42/43/44, `sabit_epoch` 12, `optuna_000`) ve karışım testi (`HM_Karisim`).
Karışım seçimi testten önce commit edildi (`config/karisim_secim_lightgcn_dikkat.json`, sha256 `58d6ac85…`;
modelsiz `f6d3af6e…`). 2020 `test` (`hm-v1-ana`, aynı seed, epoch, ayar ve seçim) 26 Aralık'ta bitti.
Karışım loglarında DUR yok.

**2019 (birincil).** NDCG@10, next_distinct, 3 seed ortalaması (modelsiz seed'siz):

| Sürüm | T1 | T3 |
|---|---|---|
| ham | 0,011748 | 0,011502 |
| karışım | 0,018160 | 0,017802 |
| modelsiz | 0,016171 | 0,015847 |

**2020 (ikincil).**

| Sürüm | T1 | T3 |
|---|---|---|
| ham | 0,015945 | 0,015215 |
| karışım | 0,023503 | 0,022672 |
| modelsiz | 0,020576 | 0,019839 |

Anlamlılık hesaplanmadı; karışım sonuçları keşiftir.

- `kosu_ozetleri/`: `test_2019` (`hm-v1-2019/`) ve 2020 `test` (`hm-v1/`) koşu dosyaları.
- `karisim/`: `HM_Karisim` çıktısı (val/cv/test, `config/`, özet tablolar; 2020 özeti `karisim_ozet_test2020.csv`).
- `loglar/`: karışım testi (2019, 2020) ve 2020 test koşusu Kaggle logları.

Model ağırlıkları (`.pt`) depoda yok.

**Ağırlıklar (yalnız val):** `agirlik-lightgcn-v1.8.zip` (sha256 `93043034301a6c9db2b9987ffa5a9e5cde23842968c3d3f9c80376cfa06861f0`);
GitHub Releases, etiket `agirlik-lightgcn-v1.8`. İçerik: seçilen ayar (`optuna_000`), `hm-v1` val seed 42, 43, 44 ağırlıkları ve `params` dosyaları.
