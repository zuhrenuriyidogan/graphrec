# Kural belgesi değişikliği: v1.7 → v1.8 (ön kayıt, 17 Aralık 2026)

Bu belge, **hiçbir model ayarlanmadan ve hiçbir test koşulmadan önce** yazıldı ve hiçbir `ayar` başlamadan danışmana tarihli olarak gönderilir.
Gönderim: danışmana gönderildi ve 19 Aralık 2026'da onaylandı (hiçbir ayar ya da test sonucu görülmeden). Gönderimden sonra kurallar donar: danışmana sorularak
değişebilir, ama her değişiklik yeni bir sürümdür; günlüğe tarihi, nedeni ve "o sırada test
sonucu görülmüş müydü" bilgisi yazılır. 2019 testi koşulduktan sonra yapılan bir değişiklik, sonuç tablolarına yalnızca
"test sonrası" etiketiyle girer.

v1.7'nin öğrenilen pooled readout'u (K56 c, d, f, g) aynen kalır. Veri, puanlayıcı ve 2020 paketleri aynıdır
(`RULES_VERSION = "1.3"`).

## 1. Neden yeni sürüm

Kod taraması, eski koşuları geçersiz kılan hatalar buldu:
- negatif ürün müşterinin havuzundaysa havuzdan çıkarılmadan puanlanıyordu (4 yerde);
- graf modelleri eğitimde, tahmin edilen alışverişten sonraki kenarları da içeren tek bir graf kullanıyordu;
- Optuna oturumu kesilince deneme dizisi ve test koruması güvenilir değildi.

**Bu yüzden eski koşuların hepsi geçersiz sayılır.** ALS ve zamansız MLP'nin model kodu bu hatalardan etkilenmedi.
Yine de bütün modeller aynı düzeltilmiş protokolle (Optuna korumaları, 2019 birincil test) baştan koşulur. ALS dahil
her model aynı kurallarla karşılaştırılır. Eski sonuçlar `eski_dosyalar/` altındadır ve yeni sonuçlarla karıştırılmaz.

## 2. Test haftası

| | v1.7 | v1.8 |
|---|---|---|
| Birincil test | 2020-09-16 – 22 | **2019-09-18 – 24** (`hm-v1-2019` paketi), bütün modeller, bir kez |
| İkincil test | — | 2020-09-16 – 22 |
| 2019 paketinin pencereleri | — | 2020 pencereleri 364 gün (52 hafta, aynı haftanın günü) geri |

Neden: 2020 test haftası eski koşularda birkaç modelde görüldü. Bu yüzden 2020 testi ikincil sayılır ve tablolarda
"eski koşularda görüldü" notuyla verilir. 2019 test haftasına ön işlemede yalnızca aylık toplam satış payları olarak
bakıldı (`ONISLEME_RAPORU.md`); hiçbir model ya da referans skoru görülmedi. Smoke turu kod doğrulaması için smoke-2019 test penceresinde 2 epoch'luk koşular yaptı; sayılar okunmadı ve silindi.
Aynı gün ikinci bilgisayarda (Windows) koşulan turun smoke-2019 test sonuç dosyaları (13 model/kip × 3 seed) o
bilgisayarda repo dışında (`~/hm_dogrula`) açılmadan duruyor; hiçbir sayı okunmadı, log ve ekrana yazılmadı.

2019 paketinin kuralları:
- Ayar ve `ana` yalnızca 2020 paketleriyle yapılır. 2019 paketinden yalnızca test penceresi kullanılır: model, 2019-09-18
  öncesi verisiyle sıfırdan eğitilir.
- Paketin puanlayıcısı kendi kopyasıdır ve tek farkı `WINDOWS`'tur. Bu farkı AST testi sınar. K18 paketin kendi
  sha256'sına bakar.
- R1–R4 paket üretiminde hesaplanmaz. R2'nin W'su 14'tür (2020 val'in seçimi). Referans skorları sonuç tablolarında
  testle birlikte hesaplanır.
- Sızıntı denetimi 30/30, bağımsız yazılmış 2019 tarihleriyle yapılır.
- Müşteri örneklemi hash tabanlıdır (`int(customer_id[:8], 16) % 1000`) ve etkinliğe bakmaz. Bu yüzden 2019 için
  hayatta kalma yanlılığı yoktur.
- **Sınırlamalar (raporda yazılır):**
  - 2019 haftası, 2020 ayarında eğitim verisinin içindeydi, ama hiçbir zaman hedef olmadı.
  - `item_static` 2020 ürün listesini içerir; sıcak havuz (T1) bundan etkilenmez.
  - 2019'un cold ve tam havuz sonuçları raporlanmaz.
- **Sabit epoch (K35):** Kural "epoch sayısı"dır: 2020 `ana`'sının alt medyanı. 2019 modelinin eğitim geçmişi yaklaşık
  bir yıl kısa olduğu için aynı epoch sayısında daha az gradyan adımı görür. Sonuca bakılıp "adım sayısı" kuralına
  geçilmez.

## 3. Kod düzeltmeleri

| # | Düzeltme |
|---|---|
| 1 | **Negatif LOO:** BPR'daki negatif ürün (Two-Tower'da softmax adayları) müşterinin havuzundaysa havuzdan çıkarılarak puanlanır. Tahmindeki LOO ile aynı kuraldır. |
| 2 | **Zamansal graf** (LightGCN-dikkat, GraphSAGE-dikkat; `graf = "zamansal"` baz). Ayrıntı: madde 4. |
| 3 | **Optuna:**<br>• `TPESampler(seed = 42 + tamamlanan deneme sayısı)`.<br>• Hata veren deneme FAIL olarak kaydedilir ve tekrarlanmaz; 3 ardışık hatada DUR.<br>• Oturum süresi her koşudan önce denetlenir (geçen süre + koşunun bütçesi + 30 dk ≤ 11,5 sa), böylece yarım deneme kalmaz. |
| 4 | **Devam ve test koruması:**<br>• Atlanacak koşunun yapılandırması, şablon sha256'sı ve model sha256'sı istenenle aynı olmalı.<br>• Test öncesi `ana` tamamlanmış olmalı.<br>• `--sabit-epoch` hesaplanan alt medyana eşit olmalı.<br>• Aynı paket altında başka bir ayarın testi varsa DUR.<br>• Önceki oturumların çıktıları birleştirilir; aynı dosya farklı içerikle iki girdide varsa DUR. |
| 5 | `params` dosyasına epoch başına süre ve GPU adı yazılır. K33'ün "en ucuz" kuralında GPU'lar farklıysa uyarı verilir. |
| 6 | FunkSVD ve ItemKNN eklendi (madde 7). |
| 7 | Açıklama modülü eklendi (madde 8). |
| 8 | **LightGCN-dikkat'te aynı seed birebir aynı sonuç:** Seyrek çarpımın geri yayılımı paralel toplama yaptığı için aynı seed'le iki eğitim CPU'da farklıydı (skor farkı 4,5e-8). Geri yayılım, GraphSAGE-dikkat'teki gibi satır paralel CSR çarpımıyla yapılır (komşuluk simetrik) ve deterministik algoritmalar açılır. CPU'da iki graf kipinde de birebir aynı olduğu ölçüldü. GPU'da Hücre 2b farkı ölçer ve raporlar; kalan fark varsa K32'nin baz/baz tekrarı eşiği bu gürültüyü kapsar. |
| 9 | **LightFM-dikkat'te aynı seed birebir aynı sonuç:** gömme geri yayılımındaki paralel toplama yüzünden aynı seed'le iki eğitim CPU'da farklıydı (skor farkı 3,6e-7). MLP-dikkat'teki gibi deterministik algoritmalar açılır; iki kipte de birebir aynı olduğu ölçüldü. Bütün modeller (GraphSAGE, MLP, SASRec, BERT4Rec, SR-GNN, FunkSVD ve düzeltilen ikisi) CPU'da aynı seed'le birebir aynıdır. |

Optuna seçim yöntemi değişmez: hedef tam val penceresidir ve K32/K33 aynen geçerlidir. Erken durdurma 5.000 müşterilik
sabit val örneğiyle yapılır. Bu örnek Optuna hedefinin içindedir: tune val'deki hedefli müşterilerin %80,5'i, hm-v1
val'dekilerin %39,8'i. Aynı val'i hem erken durdurmada hem ayar seçiminde kullanmak recsys'te yaygındır. Ama bu seçim
yanlılığı yaratır: val skorları iyimserdir ve hangi denemenin ve epoch'un seçildiğini etkiler. Tarafsız tahmin testten
gelir. Bu durum raporda sınırlama olarak yazılır.

## 4. Zamansal graf

Eski graf modelleri eğitimde, tahmin edilen alışverişten sonra kurulan kenarları da görüyordu. Yeni kural:
- **Eğitim birimi** (müşteri, ürün, hafta) üçlüsüdür. Hafta k, `[cut − 7k − 6, cut − 7k]` günleridir.
- **H_k ve graf:** H_k o haftanın başlangıcıdır. Hafta k'nın birimleri, yalnızca ilk alım günü H_k'den önce olan
  kenarlardan kurulan grafla yayılır. Kenar tarihi, çiftin **ilk** alım günüdür.
- **Havuz ve yaşlar** H_k'ye göre kurulur.
- **Negatifler** H_k'den önce satılmış ürünlerden çekilir; yalnızca müşterinin o hafta aldıkları dışlanır.
- **Sıra:** Haftalar 8 batch'lik parçalara bölünür ve karıştırılır.
- **Tahmin:** Tahmin grafı bütün eğitim kenarlarıdır ve k = 0 grafına eşittir.
- **Karşılaştırma:** `standart` kip yalnızca karşılaştırma için tutulur. LightGCN'de baz ayar, tune val, 3 seed, iki
  kip: 6 koşu.

## 5. İstatistik kuralı

- Esas alınan değer **seed ortalamasıdır**; tek seed sonucu bulgu sayılmaz.
- Güven aralıkları (K37) birincildir, bootstrap p değerleri ikincildir. p_boot'un tabanı 2/2001 ≈ 0,001'dir.
- **Önceden yazılan onaylayıcı karşılaştırmalar.** Holm düzeltmesi yalnızca bu aile içinde yapılır; diğer bütün
  karşılaştırmalar "keşif" olarak etiketlenir.
  - her model − R4;
  - LightGCN-dikkat − ALS;
  - GraphSAGE-dikkat − ALS;
  - zamansal − standart graf (tune val).

## 6. Bütçe kuralı (GPU deneme koşusundan sonra bir kez uygulanır)

- **Ölçüm koşusu:** her model için `OPTUNA_ADIM = "olcum"`: `ayar`'ın deneme 0 ve 1'i (baz, baz tekrarı; sabit ayar,
  Optuna örneklemesi yok), `hm-v1-tune` val, seed 42. Süre = iki koşunun duvar saati ortalaması (t). Bu iki deneme
  boşa gitmez: bütçe kararından sonra `ayar` deneme 2'den sürer.
- **İhtiyaç** = t · (N + graf) + t · r · (6 `dogrula` + `ana` + 3 test 2020) + t · r₁₉ · 3 test 2019.
  r = hm-v1 / hm-v1-tune val eğitim satırı oranı (5.611.114 / 2.798.173 ≈ 2,0), r₁₉ = hm-v1-2019 test / tune val
  (≈ 1,07); oranlar paketlerin `window_stats.json`'ından okunur. graf = 6 (yalnızca LightGCN). `ana` 9 koşu (N = 8'de 5).
  Kipli modelin (LightFM id, Two-Tower feat) ikinci kipi ayar koşmaz; ana ve testleri aynı hesabın ihtiyacına eklenir.
  Rapor `tuning/olcum_{model}.json`'a yazılır.
- *Düzeltme (17 Aralık, hiçbir ayar ya da test sonucu görülmeden):* ilk metinde bütün koşular tune süresiyle
  sayılıyordu; `dogrula`, `ana` ve 2020 testi hm-v1'de koştuğu için ihtiyaç yarı yarıya eksik çıkardı.

| Koşul | N | `ana` cv1/cv2 seed'leri |
|---|---|---|
| İhtiyaç ≤ kalan kota × 0,8 | 20 | 42, 43, 44 |
| Aşıyorsa | 12 | 42, 43, 44 |
| Yine aşıyorsa | 8 | yalnızca 42 (val 3 seed kalır; sabit epoch 5 değerin alt medyanı) |

Hesabın ihtiyacı = çekirdek modeli + ek modeli (+ ikinci kip). Kota = hesabın 27 Aralık'a kadar kalan Kaggle GPU
saati. Karar en kısıtlı hesaba göre bütün modellere eşit uygulanır. `optuna_ayar.py`'deki `N_DENEME`, `CV_SEEDLER` ve `BUTCE_KARARI`'na (tarih) yazılır; `BUTCE_KARARI` boşken `ayar` tune'da DUR verir. Karar
ayar başlamadan commit edilir.

## 7. Yeni modeller: FunkSVD ve ItemKNN

Proposal ALS, FunkSVD ve LightFM'i klasik baz modeller olarak sayar. Bu iki model kurallar kitabının Bölüm 3'ünde yoktu.

### FunkSVD

- **Skor:** r̂ = μ + b_u + b_i + p_uᵀ q_i.
- **Kayıp:** noktasal karesel hata + L2. Hedef 1 = eğitim çifti; hedef 0 = müşterinin almadığı rastgele sıcak ürün, her
  pozitife `neg_oran` negatif.
- **Zaman:** Pozitifler her epoch ∝ exp(−yaş/τ) ile çekilir, diğer çift tabanlı modellerle aynı biçimde.
- **Eğitim:** epoch'lu; K25'te yalnızca eğitimsiz recall kontrolü yapılır (karesel kayıpta ln 2 referansı yoktur).
- **Sapma:** Proposal Surprise kütüphanesini anıyor. Surprise açık puan bekler (hepsi 1 olan veride anlamsızlaşır), tam
  katalog top-20 üretemez ve kurulu değildir. Bu yüzden aynı model PyTorch'ta, diğer modellerle aynı mini-batch Adam
  (batch 8192) ile eğitilir.
- **Ayar:** baz d64, lr 2e-3, L2 1e-4, neg_oran 4, τ 14. Arama alanı: d, lr, L2, neg_oran {1, 2, 4, 8},
  τ {7, 14, 28, 56, yok}.

### ItemKNN

- **Benzerlik:** ikili (müşteri, ürün) matrisinde büzmeli kosinüs. Her ürün için en benzer k komşu tutulur; eşitlikte
  küçük `item_idx` önce gelir.
- **Skor:** Σ_{j ∈ geçmiş} exp(−yaş/τ) · sim(i, j).
- **Öz-benzerlik:** standart ItemKNN gibi atılır. Bu karar önceden yazılır ve val sonucuna göre değiştirilmez; tekrar
  alımı R3/R4 ölçer.
- **Ayar:** epoch yok. Baz k 100, shrink 10, τ 14. Arama alanı: k {20, 50, 100, 200, 400}, shrink {0, 10, 50, 100},
  τ {7, 14, 28, 56, yok}.

ALS, FunkSVD ve ItemKNN CPU'da koşar. Cold ürünler bu modellerde puanlanamaz (K42).

## 8. Açıklama ve sadakat

- **Atıf** (öğrenilen readout'tan): c_j = a_j · ⟨v_j, v_i⟩. Σ c_j, readout'un skora katkısının tamamıdır. MLP-dikkat'te
  gradyan × girdi kullanılır.
- **Birincil sadakat ölçütü: graf silmesi.** LightGCN-dikkat ve GraphSAGE-dikkat'te (u, j) kenarı tahmin grafından ve j
  havuzdan birlikte kaldırılır. Yayılım baştan hesaplanır, skor düşüşü ve sıcak havuzdaki sıra değişimi ölçülür.
- **Karşılaştırma:** en yüksek c_j / en yüksek a_j / rastgele havuz ürünü, eşlenik tek yönlü Wilcoxon, val'de.
  Müşteri sayısı önceden belirlenir: hedef 1.000, en az 200.
- **Yalnızca havuzdan silme** nokta çarpımlı modellerde bağımsız bir test değildir:
  Δ_j = c_j − (a_j / (1 − a_j)) Σ_{k≠j} c_k (cebirsel özdeşlik). Bu yüzden "tutarlılık kontrolü" olarak verilir. MLP'de
  bağımsızdır.
- **Yol cümlesi** (ortak özellikler ve birlikte alan müşteri sayısı, yalnızca date < cut verisinden) gerekçe olarak
  sunulur. Sadakat iddiası yalnızca atıf için yapılır.

## 9. Kullanıcı çalışması

- **Model önceden sabittir: LightGCN-dikkat.** "En iyi model" seçimi yapılmaz. Ağırlıklar, seçilen ayarın hm-v1 val
  seed 42 koşusundan gelir.
- **Tasarım:** denek içi, 3 koşul (açıklamasız / ürün atfı / atıf + yol cümlesi). Latin kare: 3 form; N ≥ 18 ve 3'ün
  katı.
- **Maddeler:** 12–15 madde.
  - Uygunluk ölçütü: geçmişte ≥ 5 ürün, önerinin en az bir yolu var, bütün ürünlerin `detail_desc` alanı dolu.
  - Maddeler uygun val müşterilerinden sabit seed'le çekilir; elle seçilmez.
- **Ürün gösterimi:** Fotoğraf kullanılmaz. Ürünler `articles.csv`'den metin kartıyla gösterilir: ad, tip, renk,
  bölüm, giysi grubu, kısaltılmış açıklama.
- **Ölçümler:**
  - Likert 1–5: anlaşılırlık, şeffaflık, güven, kabul;
  - nesnel kavrama sorusu: "Bu öneri hangi geçmiş ürününüz yüzünden?" (doğru cevap en yüksek c_j'li ürün);
  - 1 dikkat kontrolü maddesi;
  - anonim katılım ve onam metni.
- **Analiz:** Friedman, ardından Holm düzeltmeli Wilcoxon, etki büyüklükleriyle. Sonuç "ön kanıt" olarak yazılır.
  18 katılımcıya ulaşılmazsa yalnızca betimsel tablo verilir, "pilot" etiketiyle.
- **Sınırlamalar:**
  - Katılımcılar başka bir müşterinin geçmişini değerlendiriyor.
  - Moda ürünü normalde görselle değerlendirilir.
  - Bu yüzden anket önerinin beğenilmesini değil, açıklamanın anlaşılırlığını ve güveni ölçer.
- **Etik onay:** Etik onay gelmezse anket yapılmaz; açıklama yalnızca sadakatle değerlendirilir.

## 10. Kapsam

- **Zorunlu çekirdek:**
  - ALS, FunkSVD, LightFM (hibrit + id), MLP-dikkat, LightGCN-dikkat, GraphSAGE-dikkat, ItemKNN;
  - 2019 testi;
  - graf karşılaştırması;
  - açıklama ve sadakat ölçümü;
  - kullanıcı çalışması.
- **Ek:** Two-Tower, SASRec, BERT4Rec, SR-GNN, 2020 testleri. Bütçe yetmezse sondan başlanarak bırakılır: önce SR-GNN,
  sonra BERT4Rec, SASRec, Two-Tower, en son 2020 testleri. Karar ayar başlamadan verilir.
- **Kapsam dışı (raporda yazılır):**
  - Aşama 10 cold-start: puanlayıcıda T2 yok; eklemek K18'i bozar.
  - Aşama 12: tam veri.
  - K54'ün cold-start ekseni.

## 11. Kayda alınan önceki değişiklikler

- Optuna, K31'in sabit varyant taramasının yerine geçti (Ekip kararları madde 10).
- SR-GNN'de karışık hassasiyet kullanılmaz.
- BERT4Rec'te sepet maskesi uygulanır.
- K56(b) ile K56(f) arasındaki mevsim çelişkisinde dizi modellerinde mevsim terimi yoktur.

## 12. Ek (18 Aralık 2026; hiçbir ayar ya da test sonucu görülmeden)

Kural değişikliği yoktur. Madde 1, K33'teki "eğitim süresi"nin yorumunu netleştirir; diğerleri ölçümün ve kodun
düzeltilmesidir.

| # | Değişiklik | Neden |
|---|---|---|
| 1 | K33'ün "en ucuz" kuralı `fit_seconds` ile uygulanır: yalnızca `fit_epoch` çağrılarının süresi (GPU'da çağrı öncesi ve sonrası senkronize edilerek). `train_seconds` (duvar saati, epoch arası değerlendirme dahil) `params`'ta ve ayar tablosunda kalır; oturum bütçesi hâlâ onunla hesaplanır. `fit_seconds` yoksa DUR; duvar saatine geri düşülmez. | Duvar saati erken durdurma değerlendirmesini de içerir. Bu yüzden "saf eğitim süresi" değildir ve epoch sayısı farklı denemelerde sıralamayı bozabilir. |
| 2 | SASRec, BERT4Rec, SR-GNN, Two-Tower, MLP-dikkat, LightFM-dikkat ve FunkSVD deterministik algoritmaları `warn_only=True` ile açar (LightGCN-dikkat ve GraphSAGE-dikkat zaten öyleydi). Şablon cuBLAS ayarını CUDA başlamadan yapar. | Katı kipte, deterministik sürümü olmayan bir CUDA işlemi koşuyu hata ile düşürür. CPU'da sonuç değişmez. GPU'da birebir aynılık Hücre 2b'de (duman oturumu) ölçülür: SASRec, BERT4Rec, SR-GNN, Two-Tower ve MLP-dikkat'te şarttır, farklıysa o duman oturumu durur. **Önceden yazılı devam kuralı:** fark ve nedeni (uyarıdaki işlem) raporlanır; o modelin not defterinde `AYNI_SEED_SARTI = False` yapılır (LightGCN, GraphSAGE ve LightFM gibi farkı raporlar) ve ayara devam edilir, çünkü K32'nin eşiği (baz ile baz tekrarının farkı) bu gürültüyü zaten kapsar. Model kodu değişmez. |
| 3 | Sadakat çıktısına betimsel sütunlar eklendi: `skor`, `taban`, `atif_toplam`, `atif_payi` = \|Σc_j\| / (\|taban\| + \|Σc_j\|). | Atıf yalnızca skorun havuzdan gelen kısmını açıklar; bu payın ne kadar olduğu raporda verilir. MLP'de yazılmaz (c_j gradyan × girdidir, toplamsal değildir). |
| 4 | `HM_Tablolar` tablolardan önce bütün koşuların `params`'taki kod sürümünü denetler: şablon sha256'sı bütün modellerde, model dosyası sha256'sı her modelde tek olmalı; değilse DUR ve farklı olan koşular yeniden koşulur. | Devam korumasındaki sha denetimi yalnızca atlanan koşularda çalışır; eski not defteri sürümüyle sıfırdan başlayan bir hesap orada yakalanmaz. |

## 13. Sınırlamalar ve raporda verilecek tanılar

Bunlar sonuç görülmeden yazıldı ve raporda sonuçtan bağımsız olarak verilir.

- **Tasarım geçmişi:** v1.4–v1.7 kararları (zaman terimleri, pooled readout), 2020 test haftasının bazı modellerde
  görüldüğü dönemde alındı. 2019 testinin birincil olmasının nedeni budur.
- **2019 testi geriye doğru bir testtir:** Ayar 2020 paketlerinde yapılır. Sabit epoch'un adım sayısına etkisi madde
  2'de yazılı. Ay (mevsim) terimi, 2019 eğitim geçmişinde test ayı (Eylül) için 2020'dekinden çok daha az veriyle
  öğrenilir.
- **Arama gücü:** TPE'nin ilk 10 denemesi rastgeledir (Optuna varsayılanı). N = 8 ya da 12'de arama büyük ölçüde rastgele
  aramadır; raporda böyle adlandırılır.
- **K33 doğrulaması bağımsız değildir:** tune müşterileri hm-v1 örneğinin alt kümesidir. `dogrula` 3 seed'le gürültüyü
  azaltır ama bağımsız bir örnek değildir.
- **K33 süre gürültüsü:** `fit_seconds` aynı hesapta ve aynı GPU tipinde ölçülür, ama Kaggle oturumları farklı
  makinelere düşebilir. Adayların süre farkı küçükse seçim bu gürültüden etkilenebilir. Gürültünün büyüklüğü
  `olcum`'daki iki baz koşusunun ve oturumlar arası `fit_epoch_seconds` farkıyla raporlanır.
- **Erken durdurma örneği:** 5.000 müşteri; seçilen epoch bu örneğin gürültüsünü taşır (madde 3'ün son paragrafı).
- **Metrik:** NDCG@10 (sıcak havuz, örnek müşteriler) Kaggle'ın MAP@12'siyle karşılaştırılamaz; Kaggle puanı verilmez.
- **Klasik taban çizgileri ve dikkatli modeller:** ALS, FunkSVD ve ItemKNN'in zaman ağırlığı elle yazılmış bir
  formüldür (exp(−yaş/τ), τ ayarlanır); dikkatli modellerin ağırlıkları öğrenilir. Bu modellerle graf modelleri
  arasındaki fark yalnızca graf etkisi değildir. Graf modelleri doğrulukta bir klasik taban çizgisinin altında
  kalırsa, sonuç bu farkla birlikte yorumlanır.
- **Sorgu anı:** Tahmin test haftasının başındaki kesimle yapılır. Haftanın sonraki günlerindeki alımlar 0–6 gün
  eski geçmişle tahmin edilir; bütün modellerde aynıdır.
- **Graf ile LightFM'nin kontrollü karşılaştırmaları** (LightGCN-dikkat − LightFM-dikkat id, GraphSAGE-dikkat −
  LightFM-dikkat hibrit) onaylayıcı aileye girmez; "keşif" olarak verilir. Yapılandırmalar yalnızca grafla değil,
  ayarlanan parametrelerle de ayrışır (ör. katman, lr, init_std; LightFM id'de mevsim yoktur).
- **Tanılar (Faz 5):** öğrenilen yaş kovası sapmalarının (b[kova]) eğrisi, dikkat ağırlığının yaş kovalarına dağılımı ve
  sadakat çıktısındaki atıf payı.

## 14. Ek: S2 cold desteği ve T2 ek analizi (21 Aralık 2026; ekip kararıyla birleştirildi, danışmana bildirildi)

Hiçbir ayar ya da test sonucu görülmeden yazıldı (Kaggle'da v1.8 koşusu yok). Kod `cold-s2-t2` dalında yazıldı;
21 Aralık'ta ekip kararıyla `main`'e birleştirildi (Windows'ta tam test 292/292), danışmana bildirildi. Kural değişikliği yoktur: K40'ın kendisi
uygulanır, puanlayıcı (K18) ve T1 ana tablosu değişmez. Madde 10'dan sapma, Aşama 10'un iki parçasının geri alınmasıdır.

**Neden:** ID'ye bağlı sekiz model (ALS, FunkSVD, ItemKNN, LightFM-dikkat id, LightGCN-dikkat, SASRec, BERT4Rec, SR-GNN)
eğitimde hiç satılmamış ürüne −1e9 veriyordu: yeni ürünü hiç öneremiyordu ve T3'te cold hedeflerden yapısal olarak 0
alıyordu. S1'li modeller (LightFM-dikkat hibrit, MLP-dikkat, GraphSAGE-dikkat, Two-Tower) bu ürünleri zaten
özelliklerle puanlıyor. T3 kıyası bu yüzden model kalitesinden çok cold desteğini ölçüyordu.

**S2 (K40), `hm_model/cold_s2.py`:**
- Cold ürün c: özellik uzayında en yakın k = 20 sıcak ürün, w = softmax(sim / 0,1), v_c = Σ w_j v_j, sonra ‖v_c‖ komşuların
  ortalama normuna eşitlenir. Komşu havuzu yalnızca modelin kendi `veri.train`'indeki sıcak ürünlerdir.
- Belgenin açık bıraktığı ve burada sabitlenen seçimler:
  - **Özellik uzayı:** `item_static`'in 11 kategorik `*_idx` sütununun (K12) one-hot vektörü, kosinüs benzerliği.
    0 ("bilinmiyor") eşleşme sayılmaz. Davranışsal hiçbir sütun kullanılmaz (K14).
  - **Eşitlik:** K17'nin `tie_key`'i (küçük önce). Seçim tam sayı işlemleriyle yapılır, her makinede aynıdır.
  - **"Ürün vektörü":** skora doğrusal giren ürün tarafının tamamı. Sapmalı modellerde [v_i ; b_i] birlikte doldurulur
    (FunkSVD, LightFM-dikkat id). ItemKNN'de benzerlik matrisinin i sütunu doldurulur. LightGCN-dikkat'te yayılımdan
    çıkan vektör, dizi modellerinde ürün gömmesi doldurulur.
- S2 yalnızca puanlanan ürünlerde cold varken (tam havuz T3, K27 testi) kurulur. Eğitim, erken durdurma örneği (sıcak
  havuz) ve sıcak ürünlerin skoru değişmez; T1 sayıları birebir aynıdır.
- Taban modeller (`lightfm.py`, `lightgcn.py`) koşulmaz ve değişmez; S2 onların "-dikkat" sürümlerindedir.
- `cold_support`: bu sekiz modelde "S2" (`optuna_ayar.COLD`, not defterlerinde `COLD_SUPPORT`).
- Süre: komşular pencere başına bir kez hesaplanır ve oturum içinde önbellekte tutulur (Mac CPU: hm-v1 boyutunda ≈ 23 sn,
  smoke boyutunda ≈ 57 sn). Eğitim süresine (`fit_seconds`, K33) girmez.

**T2 ek analizi (K10 alt sınır, K42), `hm_model/cold_t2.py`:**
- Puanlayıcı değişmez. Betik koşu yapmaz; koşuların yazdığı `predictions_top20_full_seed*.parquet` dosyalarını okur.
- Hedefler ve metrikler paketin kendi puanlayıcı dosyalarından gelir (`sablon.puanlayici_yukle`, sha256 denetimli).
  Tek fark ilgili kümedir: T3 ilgili kümesi yalnızca `is_cold` hedeflerle sınırlanır.
- Çıktı: K42 üçlüsü (`coverage_served`, `served_only`, `all_queries`), `n_cold_targets` ve önerilerin cold payı. Değerler
  seed ortalamasıdır.
- Yalnızca alt sınır hesaplanır. K10'un üst sınırı (sıcak havuz + pencerede satılan cold ürünler) hedef penceresinin
  bilgisini kullanan ayrı bir havuzla yeni tahmin ister.
- `n_cold_targets` < 300 ise satır `az_hedef` olarak işaretlenir. Birden çok pencere verilirse R5'teki gibi havuzlanır.
- 2019 paketinde DUR (madde 2: 2019'un cold sonuçları raporlanmaz).
- T2 ana tabloya ve onaylayıcı aileye girmez; raporda "ek analiz (keşif)" olarak verilir.

**Testler:** `unit_tests/test_cold.py` (komşu seçimi kaba kuvvetle, doldurma formülü, sekiz modelde sıcak skorların
değişmemesi ve aynı seed eşitliği, T2'nin elle hesapla karşılaştırması, 2019 DUR).

## 15. Düzeltme: zamansal grafta eğitimin görmediği son haftanın ürünleri (21 Aralık 2026)

**Ne zaman, ne görülerek:** GraphSAGE-dikkat'in Faz 2 `olcum` sonucu (hm-v1-tune **val**, baz ayar, NDCG@10 = 0,0012;
R1 = 0,0049) görüldükten sonra yazıldı. Hiçbir `ayar` koşusu yapılmadan ve hiçbir test penceresi sonucu görülmeden.
Kural değişmez; kodun kuralı uygularken bıraktığı bir boşluk kapatılır.

**Bulgu (koddan ve ölçümle):**
- `zaman.HaftalikGraf`'ta eğitim haftaları H_k, k ≥ 1'dir. Birim ancak ürün H_k'den önce satılmışsa (`i > 7·hafta`)
  eğitime girer. Negatif de ancak ilk satışı > 7h gün olan ürünlerden çekilir. Bu yüzden ilk satışı kesimden önceki
  son 7 günde olan ürün hiçbir haftada pozitif ya da negatif olamaz, kimlik gömmesi hiç güncellenmez. Tahminde ise bu
  ürünler sıcak havuzda (T1) kenarlarıyla puanlanır. Smoke val'de bu türden 422 ürünün hiçbiri eğitimde yoktur.
- GraphSAGE-dikkat tune `olcum`'unda (deneme 0) 6.420 müşterinin top-10'unun %90'ı bu ürünlerdir (çoğu yalnızca bir
  kez satılmış). Top-10'da yalnızca 28–29 farklı ürün vardır.
- Aynı ağırlıklarla, yeniden eğitmeden (5.000 müşterilik sabit val örneği):

  | | NDCG@10 | top-10 farklı ürün | son 7 günün ürünü |
  |---|---:|---:|---:|
  | olduğu gibi | 0,0012 | 28 | %90 |
  | yalnız kimlik 0 | 0,0012 | 27 | %100 |
  | cold gibi (kimlik 0, tahmin grafında kenar yok) | 0,0045 | 32 | %0 |

**Düzeltme (yalnızca `graf = "zamansal"`; `zaman.py`'ye dokunulmadı, öbür modeller değişmez):**
- `graphsage_dikkat.py`, `lightgcn_dikkat.py`: `son_hafta_urunleri(hg)` = ilk satışı ≤ 7 gün olan ürünler (yalnızca
  eğitim verisinden, K27). Eğitim birimlerinde görünürlerse DUR.
- Bu ürünler tahminde cold gibidir: müşteri kenarları tahmin grafından çıkarılır (`_ci_kur` / `_adj_kur`, aynı yöntem
  `aciklama.py` kenar silmesinde de kullanılır).
  - GraphSAGE-dikkat: kimlik 0, temsil yalnızca özellik kenarlarından (S1, cold ürünlerdeki gibi).
  - LightGCN-dikkat: vektör S2 ile doldurulur (K40). Bu ürünler S2 komşu havuzuna girmez. Müşteri geçmişinde de
    bulunabildikleri için dolgu, bu ürünler varsa bütün puanlamalarda kullanılır (T1 dahil).
- Eğitime etkisi: LightGCN-dikkat'te yok (haftalık graflarda bu ürünlerin kenarı yoktur; smoke'ta kayıplar birebir
  aynı). GraphSAGE-dikkat'te özellik düğümlerinin ortalamasına eğitilmemiş rastgele kimlik yerine 0 girer (cold
  ürünlerdeki gibi); fark çok küçüktür (smoke 1. epoch kaybı 0,676580 / 0,676577; K25 ≈ ln 2).
- Standart grafta (LightGCN `graf` karşılaştırmasının standart kolu dahil) hiçbir şey değişmez: smoke'ta kayıplar ve
  bütün skorlar birebir aynı.
- `aciklama.py`: LightGCN-dikkat temsilinde puanlamadaki dolgulu tablo kullanılır (`tahmin_tablosu`).
- Doğrulama: düzeltilmiş kod, tune ağırlıklarıyla yukarıdaki "cold gibi" satırını birebir verir (NDCG@10 0,004459,
  32 ürün, %0). Testler: `unit_tests/test_son_hafta.py` (8), `test_cold.py` S2 testi `id_egitilmedi` ile.

**Etkilenen koşular:** yalnızca LightGCN-dikkat (A hesabı) ve GraphSAGE-dikkat (B hesabı). İkisinin duman testi ve
`olcum`'u yeni not defteriyle, yeni bir oturumda tekrarlanır. Eski oturumun çıktısı Input olarak eklenmez: eski
koşuların kod sha256'sı farklıdır ve Hücre 3 DUR verir. `HM_Aciklama`
yeniden üretildi (henüz koşulmamıştı). Öbür modellerin kodu ve sha256'sı değişmedi.

**Çözülmeyen (sınırlama, §13'e eklenir):** düzeltmeden sonra da GraphSAGE-dikkat'in tune top-10'unda yalnızca 32 farklı
ürün vardır ve NDCG@10 (0,0045) R1'in altındadır. Bu ikinci sorun için kod değiştirilmez; Optuna'nın bulduğu ayarla
raporlanır. LightGCN-dikkat için düzeltme, zamansal kuralın iki modelde aynı uygulanması için yapıldı; LightGCN'in bu
sorundan zarar gördüğü gösterilmedi (smoke'ta top-10'un %0,1'i bu ürünler).

## 16. Yerel modeller: FunkSVD GPU'da, ItemKNN koşulmaz (22 Aralık 2026; hiçbir ayar ya da test sonucu görülmeden)

**Ne görülmüştü:** yalnızca ALS ve FunkSVD'nin `olcum` (baz, hm-v1-tune val) sonuçları. Kural değişmez; bunlar
koşunun nerede yapılacağına ve kapsamına dair kararlardır.

- **FunkSVD yerel GPU'da koşar** (RTX 4060 Laptop; ayrı ortam `~/hm_data/venv_gpu`: sistemin paketleri +
  torch 2.14.1+cu130). Model kodu değişmedi; `funksvd.py` zaten GPU varsa onu kullanıyordu, sistemdeki torch CPU
  derlemesiydi. Gerekçe: CPU'da bir tune koşusu 49 dk, bütün iş N = 8'de ~32 saat; GPU'da 25 dk ve 16,4 saat.
  GPU'da aynı seed iki koşu birebir aynı, K27 geçti. Bir modelin bütün adımları aynı cihazda koşar: FunkSVD'nin
  `olcum`'u GPU'da baştan yapıldı ve bütçede yalnızca o kullanılır (CPU ölçümü kayıt için
  `sonuclar/olcum_v1.8/loglar/`'da). CPU ve GPU sayıları birbirine karıştırılmaz.
- **ALS CPU'da kalır** (`implicit.cpu.als`; kurulu `implicit` CUDA'sız derlenmiş). Cihaz modeller arasında zaten
  farklıdır (Kaggle T4, yerel GPU, yerel CPU); karşılaştırmanın şartı aynı veri, puanlayıcı, N ve protokoldür.
  Süreler modeller arasında karşılaştırılmaz (K33 "en ucuz" yalnızca bir modelin kendi ayarları arasındadır).
- **ItemKNN koşulmaz:** proposal'ın altı modelinden biri değildir (v1.8 madde 7'de eklenmişti). Zaman önce
  proposal modellerine verilir. Yarım kalan `olcum` denemesi sonuç üretmeden durduruldu. Raporda "zaman nedeniyle
  koşulmadı" olarak yazılır; kod ve testleri repoda kalır.

## 17. Bütçe kararı: N = 8 (22 Aralık 2026; hiçbir ayar ya da test sonucu görülmeden)

**Ne görülmüştü:** yalnızca baz `olcum` (hm-v1-tune val, deneme 0 ve 1) sonuçları ve süreleri
(`sonuclar/OLCUM_v1.8.md`). Kural (§6, §10) değişmez; bu, kuralın uygulanmasıdır.

- **Karar:** N = 8; `ana`'da cv1/cv2 yalnızca seed 42, val 3 seed (5 koşu); sabit epoch (K35, §8) bu 5 değerin alt
  medyanı. `optuna_ayar.N_DENEME = 8`, `CV_SEEDLER = (42,)`, `BUTCE_KARARI = "2026-12-22"`.
- **Kota okuması:** §6'daki "27 Aralık'a kadar kalan Kaggle GPU saati", çekirdek modeller için 26 Aralık'taki haftalık
  kota yenilemesi sayılmadan okundu. Gerekçe: adımlar sırayla ilerler (`ayar` → `dogrula` → `ana` → test); yenileme
  sayılsaydı `ana` ve testler 26–27 Aralık'a yığılır, 28 Aralık sunumundan önce sonuçları incelemeye ve kesilen bir
  oturumu tekrarlamaya zaman kalmazdı.
- **Gerekçe sayıları (22 Aralık'ta düzeltildi):** ücretli kota kullanılmaz (K47; Colab Pro yok). Kaggle'ın ücretsiz
  kotası haftada 30 saattir, sınır en çok 30 × 0,8 = 24 saat. LightGCN-dikkat (A) N = 12'de tek başına 24,9 saat
  ister, yani kural 8 verir; 8 en alt basamaktır. B'nin kalan ücretsiz kotası ≈ 27 saat, sınır ≈ 21,6:
  GraphSAGE-dikkat N = 8'de bile (31,7 saat) Kaggle'a sığmaz (madde 20). Hesap tablosu `sonuclar/OLCUM_v1.8.md` §3'te.
- *Sonradan (22 Aralık):* C'nin LightFM-dikkat ölçümü geldi (hibrit + id, N = 8'de 17,6 saat); N değişmez.
- **Ek modeller (ekip kararı):** SR-GNN, BERT4Rec, SASRec ve Two-Tower, kendi hesaplarının çekirdek modelinin `ana`'sı
  bittikten sonra, 26 Aralık'ta yenilenen kotayla koşulabilir. "Yenileme sayılmadan" okuma yalnızca çekirdek modeller
  içindir. Ek modeller de N = 8 ile koşulur (K31). Yenilenen kota da yetmezse §10'daki sırayla bırakılır: önce SR-GNN,
  sonra BERT4Rec, SASRec, Two-Tower, en son 2020 testleri. (GraphSAGE-dikkat sunucuya
  taşındığı için (madde 20) B'nin Kaggle'ında yalnızca SR-GNN kalır: N = 8'de 16,8 saat.)
- *Sonradan (23 Aralık 2026; hiçbir test sonucu görülmeden):* **BERT4Rec bırakıldı** (C hesabının kararı). §10'daki
  sırada SR-GNN koşulmuş olduğundan sıradaki ek model BERT4Rec'tir; zinciri (`olcum` → test, ≈ 15–20 saat) 26 Aralık
  kotasıyla 28 Aralık sunumuna yetişmez ve `ayar`'ı diğer modellerin test sonuçlarından sonraya kalırdı. Karar `ayar`
  başlamadan verildi. Raporda "bütçe nedeniyle bırakıldı" yazılır. Kod değişmedi.
- **Kod:** yalnızca `optuna_ayar.py` (adım yönetimi). Şablon ve model sha256'ları değişmedi: duman testleri ve
  `olcum` geçerli. `optuna_ayar.py` koşu eşleşme kontrolüne girmez; `ayar` deneme 0 ve 1'i `olcum`'dan alır ve deneme
  2'den sürer. Not defterleri yeniden üretildi; her hesap not defterini yeniden içe aktarır.

## 18. Sunucuda GraphSAGE-dikkat ölçümü (22 Aralık 2026; hiçbir ayar ya da test sonucu görülmeden)

- **Ne:** GraphSAGE-dikkat'in `olcum`'u (deneme 0 ve 1, hm-v1-tune val, seed 42) bir kez de ekip sunucusunda
  (RTX 2080 Ti 11 GB; torch 2.11.0, polars 1.35.2, numpy 2.1.3; Python 3.12.3) koşulur. Paketler Kaggle'daki
  dataset'lerin kopyasıdır (`SHA256SUMS` ile doğrulanır); model ve şablon kodu aynıdır.
- **Neden:** N = 12'yi B hesabının Kaggle kotasında engelleyen GraphSAGE-dikkat'tir (§17). Sunucuda kota yoktur.
- **Bu madde karar değiştirmez.** GraphSAGE-dikkat'in resmî koşularının sunucuya taşınması ve N'nin yeniden
  belirlenmesi, ölçülen süre görüldükten sonra ayrı bir tarihli maddeyle ve ekip kararıyla yapılır; `ayar` başlamışsa
  N değişmez. Sunucu ölçümünün NDCG değerleri N kararında kullanılmaz; yalnızca süre kullanılır.

## 19. ALS güven ağırlığı düzeltmesi (22 Aralık 2026; 2019 testi açılmadan, ALS için hiçbir `ayar` koşulmadan)

- **Hata:** `als.py`, güveni kural kitabındaki `1 + α·w` yerine `α·w` olarak kuruyordu (`implicit` 0.7.3 verilen değeri
  `alpha` ile çarpıp doğrudan güven sayar; 1 eklemez). Kapalı biçim çözümüyle sayısal olarak doğrulandı.
- **Düzeltme:** matrise `1 + α·w` yazılır, `implicit`'e `alpha = 1` verilir. Kural değişmez. Test: `test_als_guven.py`.
- **Etkisi:** yalnızca ALS. Önceki ALS `olcum` koşusu geçersizdir (saklanır) ve yeniden koşulur.

## 20. GraphSAGE-dikkat ve LightGCN-dikkat sunucuda koşar (22 Aralık 2026; hiçbir ayar ya da test sonucu görülmeden)

- **Karar (ekip):** GraphSAGE-dikkat'in bütün adımları (duman, K27, Hücre 2b, `olcum`, `ayar`, `dogrula`, `ana`,
  testler) ekip sunucusunda (RTX 2080 Ti) koşar. LightGCN-dikkat de sunucuya geçer (aşağıda). Öbür modellerin
  yeri değişmez; SR-GNN B'nin Kaggle'ında kalır.
- **Neden:** N = 8'de 31,7 saat ister; ücretsiz Kaggle kotasına sığmaz. Sunucuda 16,2 saat (ölçülen, madde 18).
- **Aynı cihaz:** modelin bütün koşuları sunucudadır. Kaggle'daki GraphSAGE `olcum` çıktısı sunucuya kopyalanmaz;
  `ayar`, sunucunun kendi `olcum` denemelerinden (deneme 2'den) sürer. Model ve şablon sha256'ları aynıdır.
- **Ön kontroller (sunucu GPU'su, smoke):** K26 ve K27 geçti; Hücre 2b `cihaz=cuda kayıplar aynı=False skor en büyük
  fark=0.0202` (Kaggle T4'te 0,00372; `AYNI_SEED_SARTI` GraphSAGE'de False'tur). `olcum`: koşu 24,8 dk, iki denemede
  en iyi epoch 8. Kayıtlar `sonuclar/olcum_sunucu/`.
- **K47 (ekip kararı):** sunucu ücretsizdir; ücretli GPU ya da servis kullanılmaz. Sunucu kullanılır.
- **LightGCN-dikkat (ekip kararı; hiçbir `ayar` ya da test sonucu görülmeden):** bütün adımları (duman, K27, Hücre
  2b, `olcum`, `ayar`, `graf`, `dogrula`, `ana`, testler) sunucuda koşar. Gerekçe: A'nın Kaggle kotasını ek modellere
  bırakmak ve açıklama/anket ağırlıklarını koşulan cihazda üretmek; N = 8 değişmez. **Sunucu duman testi, K27, Hücre
  2b ve `olcum` yapılmadan LightGCN `ayar`'ı başlamaz.** Kaggle'daki LightGCN `olcum` çıktısı sunucuya kopyalanmaz.
- **SR-GNN'in zamanı (ekip kararı, §17'deki koşulun değişmesi; SR-GNN `ayar`'ı başlamadan):** GraphSAGE-dikkat artık B'nin
  Kaggle kotasını kullanmadığı için SR-GNN, GraphSAGE `ana`'sı ve 26 Aralık yenilemesi beklenmeden, bu dal `main`'e
  birleşince B'nin Kaggle'ında başlayabilir (N = 8; ölçülen ihtiyaç 16,8 saat). §10'daki bırakma sırası değişmez.

**Ek (23 Aralık 2026; ekip kararı; hiçbir test sonucu görülmeden):** LightGCN-dikkat sunucuya geçmez, A'nın
Kaggle'ında (T4) koşar. Yukarıdaki LightGCN maddesi ve ön koşulu geçersizdir. `olcum`, `ayar` ve `graf` adımları
Kaggle'da başlatıldı (bu ek `ayar` sonuçları görüldükten sonra yazıldı); `dogrula`, `ana`, testler ve karışım da
Kaggle'da koşulur. Modelin bütün koşuları aynı cihazda kalır; anket ağırlıkları da bu cihazda üretilir. N = 8
değişmez. GraphSAGE-dikkat sunucuda kalır. A'nın kotası ek modele yetmezse §10'daki bırakma sırası uygulanır.

## 21. Geçmiş ürün ve güncellik karışımı (23 Aralık 2026; hiçbir test sonucu görülmeden)

**Ne görülmüştü:** baz `olcum`; SR-GNN ve MLP-dikkat `ayar` val sonuçları; kayıtlı listelerde geçmiş ürün tanısı
(SCIENCE_GOREV §4); ayrıca karışımın **tune val, cv1 ve cv2 üzerindeki keşif taraması** (tek seed). cv1/cv2 yalnız ALS
ve modelsiz kontrol için koşuldu. Aşağıdaki ızgara bu sonuçlar görüldükten SONRA sabitlendi. 2019 ve 2020 test
pencereleri açılmadı.

**Gerekçe:** danışman gereksinimi (23 Aralık): sistem daha önce alınan ürünleri de bir ağırlıkla önerebilmeli.

**Yöntem (eğitimsiz, skor sonrası):** `skor'(u,i) = skor(u,i)/σ + β·pop(i) + γ·h(u,i)`
- `σ`: modelin ham skorlarının std'si (eğitimdeki ilk 512 müşteri × son 14 günde satan ürünler). Hedef kullanılmaz.
- `pop(i) = log1p(n_last14) / max log1p(n_last14)` (yalnız `item_dyn`).
- `h(u,i)`: müşteri ürünü kesimden önce almadıysa 0; aldıysa `ikili`=1, `yakinlik14`=exp(−yaş/14),
  `yakinlik56`=exp(−yaş/56), `sayi`=log2(1 + alım günü sayısı).
- Izgara: β ∈ {0; 0,5; 1; 2; 4; 8; 16; 32}, γ ∈ {0; 0,5; 1; 2; 4; 8; 16; 32; 64; 128; 256; 512}, h'nin 4 biçimi.
  "Son W gün" filtresi ızgarada yok (keşifte hiçbir model seçmedi).
- Geçmiş ürünler kendi aralarında aynı toplam skorla sıralanır; ayrı bir sıralama kuralı yoktur.

**Seçim:** model başına, `hm-v1` val, seed 42/43/44 ortalaması NDCG@10 (T1, `next_distinct`); eşitlikte küçük γ, sonra
küçük β. `config/karisim_secim_{model}.json` olarak **her testten önce commit edilir**; cv1, cv2 ve testlerde sabittir (K36).

**Kapsam:** raporlanan bütün öğrenilen modellere aynı ızgara. Kontrol: **Karışım-modelsiz** (β·pop + γ·h, model skoru 0).
R1–R4 değişmez. `new_item` görevinde geçmiş çıkarıldığı için γ etkisizdir (K8 değişmez).

**Raporlama:** orijinal (ağırlıksız) sonuçlar birincil tablolarda aynen kalır. Karışım sonuçları ayrı tabloda, R4 ve
Karışım-modelsiz ile yan yana, "keşif" etiketiyle verilir; onaylayıcı Holm ailesine girmez. Model katkısı iddiası
ancak karışım hem R4'ü hem Karışım-modelsiz'i geçerse yazılır (müşteri eşli %95 güven aralığı ile).

**Kabul:** (i) tune val'de karışım − ham > K32 eşiği (≥ 0,001; GraphSAGE ≈ 0,0015) **ve** (ii) aynı fark `hm-v1` val 3
seed ortalamasında da eşiğin üstünde. (ii) sağlanmazsa o modelde karışım "gereksinimi karşılayan sezgisel katman" olarak
verilir, kazanç iddiası yapılmaz.

**Sınırlamalar:** epoch ve ayar ham skorla seçildi; β, γ val'de seçildiği için val iyimserdir; kazancın büyük kısmı
popülerlik ve geçmiş terimlerinden gelir; ilk satışı ≤ 14 gün olan ürünler (tune val hedeflerinin %18'i) çözülmedi.

**Sonradan önerilen terimler** (ürün varyantı, kategori eğilimi, 7 gün / yaş grubu popülerliği) ve kategoriye göre negatif örnekleme bu maddenin kapsamında değildir; benimsenirse yeni dosyalarla ve ayrı bir tarihli maddeyle eklenir, bu ızgara değiştirilmez.

**Onay:** ekip ve danışman, 23 Aralık 2026.


## 22. ItemKNN koşulur (25 Aralık 2026; ALS, FunkSVD ve GraphSAGE-dikkat test sonuçları görüldükten sonra)

**Ne görülmüştü:** ALS, FunkSVD, GraphSAGE-dikkat ve modelsiz karışımın 2019 ve 2020 test sonuçları; bu modellerin
val/cv sonuçları. ItemKNN için hiçbir ayar, ölçüm ya da test sonucu yoktur (22 Aralık'taki yarım `olcum` denemesi
sonuç üretmeden durdurulmuştu).

**Karar:** §16'daki "ItemKNN koşulmaz" maddesi geri alınır. **Gerekçe:** danışmanın isteğiyle bu dönemin sunumu
geleneksel modellere ağırlık verir; graf modelleri ikinci döneme kalır.

Koşudan önce yazılanlar:

- `hm_model/itemknn.py` değişmez (sha256 `85dca1a212721966a3516f861a726daa6e7737e7ce2bdb666a6b955c94c98d29`). Arama
  alanı koddaki gibidir: k {20, 50, 100, 200, 400}, shrink {0, 10, 50, 100}, τ {7, 14, 28, 56, yok}.
- Protokol öbür modellerle aynıdır: `olcum` → `ayar` (N = 8) → `dogrula` → `ana` (val 3 seed, cv1/cv2 seed 42) →
  karışım (§21). Seçim yalnız validation ile yapılır.
- Bütün adımlar sunucunun CPU'sunda koşar (§16'nın aynı cihaz kuralı).
- Sonuç ne çıkarsa çıksın raporlanır ve "test sonuçları görüldükten sonra eklendi" diye belirtilir.
- `ana` ve karışım 27 Aralık akşamına yetişmezse ya da `olcum` süresi bunu olanaksız kılarsa raporda "koşulmadı"
  yazılır. Süre için kod değiştirilmez.
- Testi ayrı bir yazılı onayla, seçim dosyası commit edildikten ve K27 karışım sızıntı testi geçtikten sonra,
  bir kez koşulur.
