# Kural belgesi değişiklikleri: v1.5 → v1.6

Bölüm 12 prosedürüyle hazırlanan değişiklik özeti. v1.6 **K56'nın (f) ve (g) maddelerini değiştirir**; başka kural
değişmez. Veri, puanlayıcı ve paketler aynıdır (`RULES_VERSION = "1.3"`). Özet belgenin başına da eklendi.

## Değişiklik özeti

| # | Kural | Değişiklik | Kodda |
|---|---|---|---|
| 1 | **K56 (f)** | Dizi modelleri (SASRec, BERT4Rec, SR-GNN) alışveriş sırasına ek olarak **(c) pooled readout** kullanır: müşteri temsili = kodlayıcının çıktısı (SASRec son pozisyon, BERT4Rec MASK jetonu, SR-GNN oturum temsili) + son 50 tekil ürünün ürün gömmelerinin `exp(−yaş/τ)` ağırlıklı ortalaması. Baz τ 14, ayarda yalnızca τ {7, 14, 28, 56} (v1.5 ile aynı); mevsim yoktur. | `hm_model/dizi.py` (`havuz`, `havuz_tahmin`, `havuz_logit`), `sasrec.py`, `bert4rec.py`, `srgnn.py` |
| 2 | **K56 (g)** | Eğitim örneğinin sorgu anı: tahminde kesim (değişmez); geçmiş pozisyonda eğitilen dizi modellerinde tahmin edilen sepetin günü (SASRec ve SR-GNN'de sonraki alışveriş günü, BERT4Rec'te maskelenen sepet). Havuz yalnızca o günden önceki olaylardan kurulur, yaş o güne göre ölçülür. Puanlanan her aday (eğitimde bütün aday sütunları, tahminde her aday) havuzdan çıkarılır; ağırlıklar o ürün çıkarılarak log ölçeğinde yeniden normalize edilir. | aynı |

ALS değişmez: müşteri vektörü kapalı formülle çözülür, eklenen havuz eğitimde öğrenilemez; yakın alımlar zaten güvende
`exp(−yaş/τ)` ile ağırlıklıdır ve ALS'nin testi görülmüştür.

## Gerekçe

- **Neden dizi modellerine de?** Alışveriş sırası iki alışveriş arasında geçen gün sayısını taşımaz: dün alınan
  ürünle üç ay önce alınan ürün dizide yan yana olabilir. Readout takvim yaşını (`exp(−yaş/τ)`) ekler; böylece son
  satın alımların ağırlıklandırılması bütün eğitilen modellerde aynı tanımla bulunur.
- **Neden eğitimde önek havuzu?** Geçmiş pozisyonda kesime göre kurulan havuz, o pozisyondan sonra alınan ürünleri
  (hedef sepet dahil) içerirdi: sızıntı. Bu yüzden havuz yalnızca tahmin edilen sepetten önceki olaylardır; tahminde
  aynı tanım kesimle çalışır (`zaman.gecmis_havuzu` ile birebir aynı, testli).
- **Neden sorgu anı tahmin edilen sepetin günü?** Tahminde yaş "son alışverişten sorgu anına" geçen süredir; eğitimde
  bunun karşılığı son alışverişten tahmin edilen alışverişe geçen süredir. Pozisyonun kendi günü alınsaydı en yeni
  ürünün yaşı eğitimde hep 1 gün olurdu, tahminde ise aylarca olabilir.
- **Neden bütün aday sütunlarında çıkarma?** Softmax'ta her aday puanlanan üründür; tahminde her aday kendisi
  çıkarılmış havuzla puanlandığı için eğitimde de öyle (BPR modellerindeki pozitif çıkarmanın softmax karşılığı).

## Geçerlilik

Dizi modelleri henüz ayar denemesi koşmadı; arama alanları ilk denemeden önce sabitlenir (madde 10). Readout
kapalıyken (yalnızca birim testinde) üç model değişiklikten önceki kodla bit bit aynı çıktıyı verir.
