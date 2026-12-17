# Eski dosyalar (1. bulgu): kullanılmaz, yalnızca kayıt

Bu klasör eski ayar yönteminin (K31 sabit tarama: baz + baz_tekrar + 4 varyant, 6 koşu) bütün dosyalarını saklar.
Ayar artık Optuna ile baştan yapılıyor (AGENTS.md "Ekip kararları" madde 10, `hm_model/optuna_ayar.py`,
not defterlerinde Hücre 3). Buradaki hiçbir dosya yeni koşularda kullanılmaz; buradaki sayılar yeni sonuçlarla aynı
tabloya konmaz.

| Klasör | İçerik |
|:---|:---|
| `sonuclar/` | ALS, LightFM hibrit ve MLP'nin sonuç belgeleri (test dahil) ve üç modelin karşılaştırması |
| `kosular/` | O koşularda kullanılan Kaggle/yerel oturum hücreleri |
| `sonuclar/optuna_v1.7/` | v1.7 Optuna turunun ALS ve MLP belgeleri ve bağımsız doğrulama klasörü (`dogrulama/`). ALS ve zamansız MLP'nin model kodu v1.8'in hatalarından (negatif LOO, graf modellerinde gelecek kenarlar) etkilenmedi; ama v1.8'de bütün modeller aynı düzeltilmiş protokolle (Optuna devam korumaları, 2019 birincil test) baştan koşulduğu için bu sonuçlar geçersiz sayılır ve yeni sonuçlarla aynı tabloya konmaz. 2020 test haftası bu koşularda görüldü |

1. bulgunun test sonuçları (next_distinct T1, NDCG@10, 3 seed ortalaması): ALS 0,01917; LightFM hibrit 0,00596
(sabit epoch 5); MLP 0,00559 (sabit epoch 20). Optuna koşuları bu testler görüldükten sonra başladı.

O zamanki not defterleri, `ayar_tablosu.py` ve `calistir.py` yalnızca git geçmişindedir. Bu dosyaları aynen yeniden çalıştırmak gerekirse repo `cbcf12c` commit'ine alınır (`git checkout cbcf12c`). Bu
klasördeki Python dosyaları artık `hm_model` paketinin içinde olmadığı için olduğu yerden çalışmaz.
