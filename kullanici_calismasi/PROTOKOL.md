# Kullanıcı çalışması protokolü (v1.8 madde 9; ön kayıt, 17 Aralık 2026)

## Amaç

Öneri açıklamasının (atıf ve yol cümlesi), açıklama yokken kıyasla anlaşılırlığı, şeffaflığı, güveni ve kabulü
artırıp artırmadığını ve katılımcının önerinin nedenini doğru bulup bulamadığını ölçmek. Önerinin isabeti ölçülmez.

## Malzeme

- **Model** önceden sabittir: LightGCN-dikkat. Seçilen ayarın hm-v1 val seed 42 ağırlıkları kullanılır. "En iyi model"
  seçimi yapılmaz.
- **Maddeler:** `HM_Aciklama` not defteri (`ADIM = "anket"`) 15 madde üretir (`anket_malzemesi.json`, `form_F1..F3.md`).
- **Uygunluk ölçütü** (önceden yazılı):
  - müşterinin geçmişinde ≥ 5 tekil ürün var;
  - en yüksek atıflı geçmiş ürünle öneri arasında yol var (ortak özellik ya da birlikte alım, yalnızca kesimden önceki
    veriden);
  - gösterilen bütün ürünlerin açıklaması dolu.
- Uygun val müşterileri sabit seed'le (2026) karıştırılır; ilk 15 uygun müşteri alınır. Elle seçim yapılmaz.
- **Gösterim:** Fotoğraf yoktur. Her ürün `articles.csv`'den bir metin kartıdır: ad, tip, renk, bölüm, giysi grubu ve
  kısaltılmış açıklama. Geçmişten en son alınan 8 ürün gösterilir; en yüksek atıflı ürün bunların arasında değilse
  en eski gösterilenin yerine konur.

## Tasarım

- **Denek içi, 3 koşul:**
  - açıklamasız;
  - ürün atfı: "Bu öneri en çok şu geçmiş ürünlerden etkilendi: X (%45), Y (%30), Z (%10)";
  - atıf + yol cümlesi.
- **Latin kare:** 3 form. Form f'de madde t'nin koşulu `(t + f) mod 3`'tür; böylece her madde her koşulda bir formda
  görünür.
- **Katılımcı sayısı:** N ≥ 18 ve 3'ün katı. Katılımcılar formlara sırayla atanır.
- **Her madde için ölçümler:**
  - Likert 1–5: anlaşılırlık, şeffaflık, güven, kabul;
  - nesnel kavrama sorusu: "Bu öneri hangi geçmiş ürün yüzünden yapıldı?" (doğru cevap: en yüksek atıflı ürün);
  - forma bir dikkat kontrolü maddesi eklenir ("Bu soruda 2'yi işaretleyin").
- **Katılım** anonimdir ve kişisel veri toplanmaz.

## Analiz (`kullanici_calismasi/analiz.py`)

1. Dikkat kontrolünü geçemeyen katılımcı çıkarılır; sayısı raporlanır.
2. Her ölçüm için katılımcı başına koşul ortalaması alınır. Kavrama için ölçü, o koşuldaki doğru cevap oranıdır.
3. N ≥ 18 ise:
   - Friedman testi;
   - ardından üç koşul çifti için Wilcoxon, ölçüm başına Holm düzeltmesiyle;
   - etki büyüklüğü olarak eşlenik sıra-çift-serili korelasyon;
   - sonuç "ön kanıt" olarak yazılır.
4. N < 18 ise yalnızca betimsel tablo verilir, "pilot" etiketiyle.

## Sınırlamalar (raporda yazılır)

- Katılımcılar kendi geçmişlerini değil, başka bir müşterinin geçmişini değerlendirir.
- Moda ürünü normalde görselle değerlendirilir; metin kartı önerinin isabetini yargılamayı zorlaştırır. Bu yüzden ölçüm
  açıklamanın kendisine yöneliktir.
- Örneklem küçüktür ve kolay ulaşılan katılımcılardan oluşur.
- Atıfın sadakati ayrıca graf silmesiyle ölçülür (`HM_Aciklama`, `ADIM = "sadakat"`). Yol cümlesi için sadakat iddiası
  yapılmaz.

## Etik

Etik onay danışmana sorulur. Onay gelmezse anket yapılmaz ve açıklama yalnızca sadakatle değerlendirilir.

### Onam metni

> Bu anket COMP491 bitirme projesi kapsamında bir öneri sisteminin açıklamalarını değerlendirmek için yapılıyor.
> Size gerçek ama anonim bir H&M müşterisinin geçmişte aldığı ürünler ve sistemin önerisi metin olarak gösterilecek.
> Yaklaşık 15 dakika sürer. Adınız, e-postanız ya da başka bir kişisel bilginiz sorulmaz. Yanıtlar yalnızca toplu
> olarak raporlanır. Katılım gönüllüdür; istediğiniz an bırakabilirsiniz. Devam ederek katılmayı kabul etmiş
> olursunuz.
