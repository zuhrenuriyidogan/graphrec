# Kural belgesi değişiklikleri: v1.3 → v1.4

Bölüm 12 prosedürüyle hazırlanan değişiklik özeti. v1.4 **yeni kural ekler** (K55, K56); mevcut kuralların
hiçbiri değişmez. Bu tablo belgenin (`HM_Donmus_Kurallar_ve_Is_Plani (1).md`) başına da eklendi.

## Değişiklik özeti

| # | Kural / bölüm | Değişiklik | Kodda |
|---|---|---|---|
| 1 | **K55** (yeni, Bölüm 2.12) | Modellerin kullanabileceği zaman bilgisi tanımlandı: eğitim döneminin olay tarihleri (`date < cut`, `day_idx`) ve bunlardan türeyenler; sorgu anının takvim tarihi (`cut`, hedef haftasının tarihi). Hedef haftasının ve sonrasının hiçbir işlemi kullanılmaz. K14, K26, K27 aynen geçerli. | şablonun K26/K27 kontrolleri (`hm_model/sablon.py`, değişmedi) |
| 2 | **K56** (yeni, Bölüm 2.12) | **Zaman sürümleri:** LightFM-zaman (hibrit + id), MLP-zaman, LightGCN-zaman. Ana model aynen + (a) yakın dönem ağırlıklı çift örneklemesi `w = exp(−yaş_gün/τ)` (bütün sürümler) + (b) mevsim terimi `<A[ay], özellik toplamı> + Σ_k B_k[ay, özellik_k]` (yalnızca ürün özelliği kullanan LightFM hibrit ve MLP; eğitim birimi (müşteri, ürün, ay) üçlüsü, tahminde ay = `cut + 3 gün`; A ve B_k L2'de). + (c) pooled readout: müşteri temsili = kimlik + son 50 tekil ürünün `exp(−yaş/τ)` ağırlıklı ortalaması (eğitimde pozitif ürün havuzdan çıkarılır; LightGCN'de komşuluk kenarları aynı ağırlıkla). Ayar alanına τ {7, 14, 28, 56, yok}, mevsim {yok, ay} ve readout {yok, havuz}; **baz zamansız**, bu ayarda sürüm ana modelle birebir aynı. Kalan modeller zamanı baştan kullanır (f: dizi modelleri sırayla, GraphSAGE/Two-Tower en az τ ile); bütün modellerde aynı tanım (g). | `hm_model/lightfm_zaman.py`, `mlp_zaman.py`, `lightgcn_zaman.py`, `kaggle_pasteable/HM_*_zaman_kaggle.py`, `unit_tests/test_zaman_mevsim.py`, `unit_tests/test_model_sablonu.py` |
| 3 | Bölüm 3 | Model notlarına zaman sürümleri. | `*_zaman.BAZ`, `ARAMA_ALANI` |
| 4 | Bölüm 5, 7.1, 10 | Kişi 4'ün LightFM'i zaman sürümüyle koşması; bitiş listesine zaman sürümleri; sık hatalar madde 13. | – |

## Gerekçe

- **Neden zaman?** H&M'de satın almayı en çok belirleyen iki sinyal yakın dönem trendi ve mevsimdir (moda
  haftadan haftaya değişir; kışın kazak, yazın açık renkler satılır). Bölüm 3'teki LightFM, MLP ve LightGCN ikisini
  de görmüyor: iki yıllık alışverişi eşit ağırlıkla öğreniyor. İlk turda (eski sabit tarama, `eski_dosyalar/`)
  yakın dönem ağırlıklı ALS test NDCG@10 0,01917 ile R4 düzeyine çıkarken LightFM hibrit 0,00596'da kaldı; ALS'de
  ağırlık kaldırılınca skor yarıya düşüyordu.
- **Neden iki sinyal?** Yakın dönem ağırlığı "şu sıralar ne satılıyor"u öğretir ama geçen yılın aynı mevsiminden
  bilgi taşımaz; mevsim terimi "bu ay hangi ürün tipi/renk/desen satılır"ı iki yıllık veriden öğrenir (ör. Aralık ×
  örgü kazak). İkisi bağımsız ayar parametresidir; hangisinin işe yaradığı ayar tablosunda görülür.
- **Neden mevsim yalnızca özellikli modellerde?** Terim ürünün özellik gömmelerini (ürün tipi, departman, bölüm,
  renk, desen) kullanır; özelliği olmayan modelde (LightGCN, LightFM id) ay × ürün kimliği terimi 12 kat parametre
  ister ve seyrek veride öğrenilemez.
- **Neden baz zamansız ve ayrı model dosyası?** Baz ana modelle birebir aynı olduğu için zamanın katkısını ayrı bir
  ablation koşusu gerekmeden aynı 20 denemelik bütçe ve K32/K33 ölçer. Ana model dosyası değişmediği için onun
  sha256'sı ve onunla alınmış sonuçlar korunur; zaman dosyası ana dosyanın sha256'sını kontrol eder.
- **Neden K55?** Zaman özelliği en kolay sızıntı yoludur (hedef haftasının popülerliği, kesimden sonraki fiyat).
  Kural, hangi zaman bilgisinin meşru olduğunu (geçmiş tarihler ve sorgu anının takvimi) bütün modeller için
  sabitler; dizi modelleri ve Two-Tower'ın yakın geçmiş ağırlıkları da bu kurala uyar.
- **Neden örnekleme, kayıp ağırlığı değil?** Beklenen kayıp aynıdır; ama τ küçükken ağırlığı ~0 olan eski çiftler
  batch'i doldurup boşa hesaplanmaz ve batch'ler arası varyans artmaz.
- **Neden (müşteri, ürün, ay) üçlüsü?** Aynı ürünü Aralık'ta ve Ağustos'ta alan müşteri iki mevsim bilgisi taşır;
  yalnızca son alışverişin ayı alınırsa Aralık bilgisi kaybolur. Mevsim kapalıyken birim yine (müşteri, ürün)
  çiftidir, baz değişmez.
- **Neden B_k de L2'de?** Ay × özellik sapmaları özellik sapmalarının 12 katı parametredir ve seyrek veriden
  öğrenilir; düzenlileştirilmezse az satılan ay × özellik hücreleri aşırı öğrenilir.
- **Neden pooled readout (danışmanın isteği)?** Kimlik gömmesi müşterinin iki yıllık geçmişini tek, zamansız bir
  vektörde ortalar; en çok alışveriş yapan müşterilerde (20+ gün) LightFM ve MLP en kötü sonucu veriyordu. Son
  satın alımların zaman ağırlıklı havuzu müşterinin şu anki ilgisini temsil eder. Kimlik terimi korunur (SVD++
  biçimi), yeni parametre eklenmez; aynı τ kullanılır, arama alanı büyümez.
- **Neden pozitif ürün havuzdan çıkarılır?** Eğitimdeki her pozitif ürün tanım gereği müşterinin geçmişindedir;
  çıkarılmazsa model "havuzumdaki ürün = yüksek skor" ezberler. Test hedeflerinin ~%95'i yeni üründür.
- **Neden tahminde de aday havuzdan çıkarılır?** `next_distinct` yalnızca son sepeti maskeler; müşterinin daha eski
  aldığı ürünler aday kalır. Tahminde tam geçmiş kullanılsaydı geçmişteki aday kendi vektörünü havuzda görür ve
  eğitimde hiç görülmemiş bir öz-benzerlik bonusu alırdı (eğitim ile tahmin farklı tanımlanmış olurdu). Skor
  tanımı her yerde aynıdır: (müşteri, ürün) skorunda o ürün havuzda yer almaz.
- **Neden log-ağırlık?** `exp(−yaş/τ)` float32'de τ = 7 iken yaş > ~600 günde sıfıra iner; son alışverişi eski
  müşterinin havuzu sessizce boşalırdı. Ağırlık log ölçeğinde tutulur, normalize ederken satır maksimumu çıkarılır
  (ortalama ölçekten bağımsızdır; sonuç matematiksel olarak aynıdır).
- **Neden kalan modeller de (K56 f)?** Zamanı kullanan model (ALS) zamansızlardan belirgin iyi çıktı; kalan modeller
  zamansız yazılırsa aynı karşılaştırma sorunu tekrarlanır ve sonradan zaman sürümü eklemek ayar turunu ikiler.
  Dizi modelleri alışveriş sırasını zaten kullanır; çift tabanlı modeller en az τ ağırlığını kullanır.
- **Neden tek tanım (K56 g)?** Her model yaşı, τ kümesini ya da havuz boyunu farklı tanımlarsa modeller arasındaki
  fark modelden mi zaman tanımından mı geliyor ayırt edilemez. Tanım bir kez yapılır, modele özgü olan yalnızca
  bileşenin skora giriş biçimidir.
- **Neden hedef haftasının ortası?** Hedef haftası `[cut, cut+6]`; ay sınırına denk gelen haftalarda haftanın
  çoğunluğunun ayı alınır. Bu bilgi sorgu anında bilinir, hedef haftasının işlemlerinden gelmez (K27 bozulmaz).

## Etkisi

- **Veri ve puanlama değişmez** (K1-K19): paketler (`hm-v1-smoke`, `hm-v1-tune`, `hm-v1`) ve puanlayıcı aynı kalır,
  yeni paket sürümü gerekmez (K49). Puanlayıcının `RULES_VERSION = "1.3"` değeri değiştirilmez (değişseydi
  puanlayıcının sha256'sı paketlerde kayıtlı değerle uyuşmaz, K18); `run_manifest`'teki `rules_version` 1.3 kalır.
  v1.3 ile alınmış sonuçlar geçerlidir ve v1.4 sonuçlarıyla aynı tabloya konabilir.
- **Ayar:** zaman sürümleri diğer modellerle aynı ayar bütçesini alır (Ekip kararları madde 10: 20 Optuna denemesi).
- **Dürüstlük (K46):** zaman sürümleri ALS, LightFM ve MLP'nin ilk test sonuçları görüldükten sonra tanımlandı.
  Sonuç belgelerinde açıkça yazılır.
