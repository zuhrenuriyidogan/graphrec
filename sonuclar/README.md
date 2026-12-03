# Sonuçlar (Optuna ile ayar)

Optuna ile yapılan koşuların (AGENTS.md "Ekip kararları" madde 10) model başına sonuç belgeleri buraya yazılır:
ayar tablosu (`tuning/{model}_optuna.csv`: 20 deneme, eşik, K33 kararı), seçilen ayar, 9 en iyi epoch ve sabit
epoch (testten önce commit edilir), test sonuçları ve yorum. Sonuç dosyalarının kendisi repoda değildir.

Belgelerde şu not yer alır: Optuna koşuları, eski sabit taramanın (1. bulgu, `eski_dosyalar/`) ALS, LightFM hibrit
ve MLP testleri görüldükten sonra başladı.

| Model | Belge | Seçilen | Test NDCG@10 (`next_distinct`, T1) |
|:---|:---|:---|---:|
| ALS | [ALS.md](ALS.md) | deneme 10 (K33 ile doğrulandı); epoch'suz | 0,02129 ± 0,00045 |
| MLP (ek model) | [MLP.md](MLP.md) | deneme 0 (baz); sabit epoch 20 | 0,00559 ± 0,0002 |
