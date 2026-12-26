# Sonuç tabloları (v1.8; 26 Aralık 2026)

`HM_Tablolar` defterinin Hücre 2'sindeki kodla yerelde üretildi (`hm_model/tablolar.py`; defter ve kod değişmedi).
Girdi yalnız 7 sonuç klasörü (ALS, FunkSVD, ItemKNN, LightFM-dikkat, LightGCN-dikkat, MLP-dikkat, GraphSAGE-dikkat)
ve paketler `hm-v1-2019`, `hm-v1` (Kaggle'daki `hm-v1-ana`'nın yerel kopyası; `protocol_hash` ve `scorer_sha256`
koşu manifestleriyle aynı). Kod tutarlılığı: 133 koşu, şablon `e0348c38…`.

- `karsilastirma_{2019,2020}.csv`: bütün çiftler, %95 aralıklar, p_boot, p_holm (yalnız onaylayıcı aile).
- `ortalamalar_*.csv`: seed ortalaması NDCG@10 (R1–R4 dahil). `kosular_*.csv`: seed, epoch, GPU.
- Recall@10 ve HitRate@10 bu tablolarda yoktur; koşu özetlerindedir (`../README.md`).
- `karisim_ga_{2019,2020}.csv`: karışımlı modeller − R4 ve − modelsiz (keşif, Holm yok; `araclar/karisim_ga.py`).
