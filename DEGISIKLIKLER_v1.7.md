# Kural belgesi değişikliği önerisi: v1.6 → v1.7 (onay bekliyor)

v1.7, **K56 (c), (d), (f), (g)'deki pooled readout'un ağırlıklarını öğrenilen parametre yapar**. Onaylanana kadar kural belgesi
v1.6'dır ve ana dosyaya işlenmemiştir. Veri, puanlayıcı ve paketler aynıdır (`RULES_VERSION = "1.3"`).

## Neden

v1.6'da havuz ağırlıkları `exp(−yaş/τ)` formülünden hesaplanır: readout'ta öğrenilen ağırlık sayısı 0'dır, τ bir
hiperparametredir. Danışmanın geri bildirimi: pooled readout'un ağırlıkları öğrenilmelidir.

## Değişiklik

| Konu | v1.6 | v1.7 |
|---|---|---|
| Havuz ağırlığı | `a_j ∝ exp(−yaş_j/τ)` | `a = softmax(qᵀ tanh(W v_j) + b[yaş_kovası_j])` |
| Öğrenilen readout ağırlığı | 0 | d 64: W 4096 + q 64 + b 8 = **4168**; d 128: **16520** |
| Yakınlığın etkisi | formülle verilir | `b` sıfırdan başlar, veriden öğrenilir |
| Eğitimde havuzun içeriği (çift tabanlı modeller) | bütün eğitim geçmişi, yaş kesime göre | yalnızca o alışverişten **önceki** günler, yaş o güne göre |

| Model | v1.6 | v1.7 |
|---|---|---|
| LightFM (hibrit, id), MLP | kimlik + formüllü havuz | kimlik + öğrenilen havuz |
| LightGCN | kenarlar `exp(−yaş/τ)`; katmanlar sabit 1/(K+1) | kenarlar eşit + öğrenilen havuz; katman ağırlıkları öğrenilir (K+1 parametre) |
| GraphSAGE | müşteri-ürün kenar ortalaması `exp(−yaş/τ)` | kenarlar eşit + öğrenilen havuz |
| Two-Tower | formüllü havuz + geçmiş uzunluğu (eğitimde bütün günler) | öğrenilen havuz + geçmiş uzunluğu (eğitimde yalnızca önceki günler) |
| SASRec, BERT4Rec, SR-GNN | kodlayıcı + formüllü havuz, τ aranır | kodlayıcı + öğrenilen havuz; **τ kalmaz**, aranmaz |
| ALS | readout yok | değişmez |

Yaş kovaları (gün): 1-7, 8-14, 15-28, 29-56, 57-112, 113-224, 225-364, 365+. Havuz son 50 tekil üründür; puanlanan ürün
havuzdan çıkarılır (değişmedi).

**Havuzun içeriği neden değişti?** Ağırlıklar öğrenilince eski tanım sızıntı olurdu: havuzda hedefle aynı sepette ve
sonra alınan ürünler vardı. Model "yakında alınan önemli" yerine "hedefle aynı gün alınan önemli" diye öğrenirdi; tahminde
bu bilgi yoktur. Yeni tanım dizi modellerinin K56 (g) tanımıyla aynıdır. Two-Tower'ın geçmiş uzunluğu da aynı nedenle düzeltildi.

**Değişmeyen:** τ, çift tabanlı modellerde eğitim çiftlerinin yakın dönem örneklemesinde kalır (K56 a) ve Optuna {7, 14, 28, 56}
arar. Mevsim, kayıplar, negatif örnekleme, ürün temsili ve öbür arama alanları aynıdır.

## Kod

`hm_model/readout.py` (ağırlıklar) → `dizi.py` (geçmiş) → `zaman.py` (örnekleme, mevsim, puanlama) → modeller. Formüllü
`lightfm_zaman.py`, `mlp_zaman.py`, `lightgcn_zaman.py`, `graphsage.py` silindi (git: `c182a75`). Testler
`unit_tests/test_dikkat.py`, `test_yeni_modeller.py`; Kaggle'a yüklenecek dosyalar `kaggle_notebooklari/HM_*.ipynb`.

## Geçerlilik

- Yeni modellerin ayarı, doğrulaması ve ana koşusu baştan yapılır; v1.6 ile yapılmış bir ayar taşınmaz.
- Bu sürüm danışmanın geri bildiriminden sonra tanımlandı. Aynı modelin v1.6 testi koşulmuşsa sonuç belgesinde yazılır (K46).
- Öğrenilen ağırlığın sonucu iyileştirdiği varsayılmaz; bunu Optuna koşuları gösterir.
