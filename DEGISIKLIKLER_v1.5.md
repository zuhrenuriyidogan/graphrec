# Kural belgesi değişiklikleri: v1.4 → v1.5

Bölüm 12 prosedürüyle hazırlanan değişiklik özeti. v1.5 **K56'nın (d) ve (f) maddelerini değiştirir**; başka kural
değişmez. Veri (K1-K14), puanlayıcı ve paketler aynıdır; `RULES_VERSION = "1.3"` ve paketlerdeki puanlayıcı
sha256'sı aynen kalır (K18). Özet belgenin (`HM_Donmus_Kurallar_ve_Is_Plani (1).md`) başına da eklendi.

## Değişiklik özeti

| # | Kural / bölüm | Değişiklik | Kodda |
|---|---|---|---|
| 1 | **K56 (d)** | **Baz zamanlıdır:** τ 14, mevsim ay (ürün özelliği kullanan modellerde), readout havuz. **Sonuç her zaman zamanlıdır:** ayar alanında yalnızca τ ∈ {7, 14, 28, 56} aranır (τ = yok alanda yok); mevsim ve readout her zaman açıktır. Deneme 0-1 (K32 eşiği) ve K33'ün geri dönüşü zamanlı bazdır. Zamanın katkısı için ayrı zamansız koşu yapılmaz; karşılaştırma tabanı ana modellerin mevcut zamansız sonuçlarıdır. | `hm_model/zaman.py` (`BAZ_ZAMAN`, `TAU_ALANI`), `lightfm_zaman.py`, `mlp_zaman.py`, `lightgcn_zaman.py` |
| 2 | **K56 (f)** | GraphSAGE ve Two-Tower üç bileşenin hepsini kullanır; baz ve ayar (d) ile aynıdır. Two-Tower'da readout her zaman açık olduğu için kullanıcı geçmişi K56 (c) havuzudur; Bölüm 3'ün γ ağırlığı kullanılmaz, γ ve iki γ varyantı (0,95; 0,7) ayar alanında yoktur. GraphSAGE ve Two-Tower'da zamanın katkısı raporlanmaz. | `hm_model/graphsage.py`, `two_tower.py` |
| 3 | Bölüm 3, 10 | Zaman sürümleri notu ve bitiş listesi buna göre. | – |

Dizi modelleri (SASRec, BERT4Rec, SR-GNN) değişmez: zamanı alışveriş sırasıyla, bazın içinde kullanırlar. ALS
değişmez (bazı zaten τ 28 ile zamanlıdır, koşusu bitmiştir).

## Gerekçe

- **Neden sonuç her zaman zamanlı?** Zaman, H&M'de en belirleyici sinyal: ALS'nin ayarında τ kaldırılınca NDCG@10
  %30-40 düştü ve en iyi denemelerin hepsi τ 14'tü. Seçilen modelin her durumda zamanı kullanması istendi.
- **Neden baz τ 14?** Elde kanıtı olan tek değer: ALS'nin val ayarında (hm-v1-tune) eşiği aşan denemelerin hepsi τ 14.
- **Neden mevsim ve readout her zaman açık?** Üç bileşenin birlikte kullanılması istendi. Bunun bedeli: bir bileşen
  zarar verirse ayar bunu kapatamaz ve ayrı ölçülmez.
- **Neden γ alandan çıktı?** Readout açıkken Two-Tower'ın kullanıcı kulesi son 20 olayın γ^sıra ağırlığını değil
  K56 (c) havuzunu kullanır; γ skoru etkilemez. Etkisiz parametre aranırsa bütçe boşa gider.
- **Kapalı seçenekler neden kodda kaldı?** Birim testleri bileşenler kapalıyken modelin ana modelle birebir aynı
  olduğunu doğrular (kodun yalnızca ekleme yaptığının kanıtı). Bu ayar koşulmaz ve ayar alanında değildir.

## Geçerlilik

Hiçbir zaman sürümü ve yeni model bu değişiklikten önce ayar denemesi koşmadı; arama alanları ilk denemeden önce
sabitlenir (Ekip kararları madde 10). Koşusu biten modellerin (ALS, MLP; ilk turun LightFM, MLP) sonuçları aynen
geçerlidir.
