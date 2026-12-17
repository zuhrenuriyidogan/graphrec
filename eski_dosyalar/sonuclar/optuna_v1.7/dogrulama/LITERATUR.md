# Literatür: güçlü referanslar, graf ve dizi modelleri, değerlendirme sorunları

Bu projenin bulgusu (yakın dönem popülerliği ve müşterinin kendi geçmişi güçlü referanslardır; zaman ağırlıklı ALS bunları az farkla geçer, zamansız sinirsel MLP geçemez) literatürde iyi bilinen bir desene uyar. Yine de H&M üzerinde, bizimkine benzer bir protokolle graf ve dizi modellerini yakın dönem referanslarına karşı koyan yayımlanmış bir karşılaştırma az. Aşağıdaki sayılar farklı veri, bölme ve ölçütlerle elde edildi; bizim NDCG@10 değerlerimizle doğrudan karşılaştırılmamalı.

## Popülerlik ve yakın dönem referansları

### Zaman boyutu popülerliği güçlendirir

Popülerlik referansı çoğu çalışmada bütün eğitim verisi üzerinden sayılıyor ve zaman yok sayılıyor. [Ji 2020](https://doi.org/10.1145/3397271.3401233) 12 makale ve 6 araç setinde bu tanımı inceledi; MovieLens-20M'de yalnızca son bir ayın popülerliğini kullanan RecentPop, tüm zaman popülerliğine göre NDCG@10'u 0,0248'den 0,0440'a çıkardı (yaklaşık %77). Bizim R1 → R2 farkımız aynı yöndedir. O çalışma kişiselleştirilmiş modellerle karşılaştırma yapmadı ve bölmesi küresel zaman çizgisine değil kişi başına son etkileşime dayanıyordu.

### H&M'de yakın dönem popülerliği

H&M verisinde doğrudan kanıt iki ön baskıdan geliyor. [De Pauw 2025](https://doi.org/10.48550/arXiv.2508.04221) (ön baskı) küresel zaman bölmesiyle H&M'de kişiselleştirilmemiş "Trending" (yakın dönemde en çok satanlar) referansının zaman bilgisi kullanmayan bütün modelleri (WMF, EASE) geçtiğini bildiriyor; en iyi sonucu popülerlik ölçeklemesi eklenmiş EASE veriyor. Sayısal H&M sonuçları yalnızca şekilde verildiği için burada sayı aktarılmıyor; ölçütleri de (NDCG@50, Recall@20) bizimkinden farklı. Bu, bizim "zamansız MLP R2'ye erişemiyor, zaman ağırlıklı ALS geçiyor" bulgumuzla aynı yönde. [Kvist 2026](https://doi.org/10.48550/arXiv.2611.13069) (ön baskı, çalıştay) H&M'de tam katalog NDCG@10 ile SASRec'in, kullanıcının kendi geçmişiyle karıştırılmış bir popülerlik referansının yaklaşık iki katına ulaştığını (3,4'e karşı 1,7; ×100 ölçeğinde) ama zaman kesiminden sonra skorunun %59'unu koruduğunu, "son ürünü tekrar et" referansının ise %71'ini koruduğunu bildiriyor. Bu çalışmanın kesimi 2020-07 ve ufku 83 gün; bizim bir haftalık hedef penceremizden çok farklı.

### Tekrar alım baskın bir sinyal

Sepet tabanlı alışverişte doğruluğun büyük kısmı müşterinin daha önce aldığı ürünlerden geliyor. [Li 2023](https://doi.org/10.1145/3587153), market verilerinde (TaFeng, Dunnhumby, Instacart) kişisel sıklık + küresel popülerlik referansının (GP-TopFreq) yeni sinirsel sonraki sepet modellerinin çoğunu geçtiğini ve son yöntemlerin kazancının büyük kısmının tekrar ürünlere yönelmekten geldiğini gösterdi; tekrar ürünleri önermek yeni ürünleri önermekten çok daha kolay. Bu, bizim R4 − R2 farkımızın her metrikte anlamlı olmasıyla ve ALS'in tekrar hedeflerinde yeni hedeflere göre yaklaşık 13 kat daha iyi olmasıyla tutarlı. Bizim ayrışımımız (ALS'in R4'e üstünlüğü, basit kuralların hiçbir şey bulamadığı müşterilerden geliyor; geçmiş slotlarının işe yaradığı müşterilerde ALS geride) bu literatürün repeat/explore ayrımına denk düşüyor.

## Graf ve dizi modelleri referanslara karşı

### Klasik yöntemler sıkça yetişiyor

Sinirsel yöntemlerin iyi ayarlanmış basit yöntemlere karşı kazancı tekrarlanabilir karşılaştırmalarda çoğu zaman kayboluyor. [Ferrari Dacrema 2019](https://doi.org/10.1145/3298689.3347058), 2015–2018'de dört büyük konferansta yayımlanan 18 sinirsel top-n yönteminden yalnızca 7'sini yeniden üretebildi; bunların 6'sı ayarlanmış komşuluk ya da graf tabanlı basit yöntemlerce sıkça geçildi, bazı veri setlerinde TopPopular en iyi yöntemdi. Graf tabanlı işbirlikçi filtreleme için de durum karışık: [Anelli 2023](https://doi.org/10.1145/3604915.3609489) LightGCN, NGCF, UltraGCN ve diğerlerini yeniden üretti; BookCrossing'de RP3β, EASE ve UserkNN bütün graf modellerini geçti, Allrecipes'te ise UltraGCN ve LightGCN önde kaldı ve MostPop güçlü bir popülerlik yanlılığı gösterdi. Oturum tabanlı öneride [Ludewig 2019](https://doi.org/10.1145/3298689.3347041) (not read in full) sinirsel yaklaşımların basit sinirsel olmayan yöntemlerle yarışmakta zorlandığını bildirdi; BERT4Rec'in SASRec'e üstünlüğü de tutarlı biçimde tekrarlanamadı ([Petrov 2022](https://doi.org/10.1145/3523227.3548487), not read in full).

### MLP skor fonksiyonu nokta çarpımın gerisinde

Bizim MLP'miz NCF'nin MLP koluna dayanıyor ([He 2017](https://doi.org/10.1145/3038912.3052569), not read in full). [Rendle 2020](https://doi.org/10.1145/3383313.3412488), NCF'nin kendi kurulumunda (MovieLens-1M, Pinterest) iyi ayarlanmış nokta çarpımlı matris ayrıştırmanın MLP'yi ve NeuMF'yi bütün boyutlarda geçtiğini, MLP'nin nokta çarpımı öğrenmesinin boyutla hızla zorlaştığını gösterdi. Bu, bizim MLP'nin ayar alanının tamamında dar bir aralıkta kalmasına ve zaman ağırlıklı nokta çarpımlı ALS'in çok gerisinde olmasına uygun bir açıklama sunuyor, ama o çalışma zaman ve popülerlik etkisini ayırmadı.

### Kurala göre sırada olan modeller

Projenin henüz koşmadığı modellerin özgün makaleleri: ALS'in örtük geri bildirim biçimi [Hu 2008](https://doi.org/10.1109/ICDM.2008.22) (not read in full), [LightGCN](https://doi.org/10.1145/3397271.3401063) (He 2020, not read in full), GraphSAGE ([Hamilton 2017](https://arxiv.org/abs/1706.02216), not read in full), PinSage ([Ying 2018](https://doi.org/10.1145/3219819.3219890), not read in full), SASRec ([Kang 2018](https://doi.org/10.1109/ICDM.2018.00035), not read in full) ve BERT4Rec ([Sun 2019](https://doi.org/10.1145/3357384.3357895), not read in full). Bu modellerin H&M'de, küresel zaman bölmesi ve tam havuz sıralamasıyla yakın dönem popülerliğine karşı yayımlanmış sonucunu bulamadık; Kaggle yarışmasının MAP@12 sonuçları farklı bir görev (bir haftalık 12 ürün) ve aday üretme + sıralama hattıdır, doğrudan karşılaştırılamaz.

## Değerlendirme sorunları

### Zaman sızıntısı ve örneklenmiş metrikler

İki yaygın değerlendirme hatası bu projenin protokolünde yok, ve bu karşılaştırmaların güvenilirliğini artırıyor. [Ji 2023](https://doi.org/10.1145/3569930), rastgele ve kişi başına son etkileşim bölmelerinin gelecekteki etkileşimleri eğitime sızdırdığını, bunun BPR, NeuMF, SASRec ve LightGCN'in sıralamasını öngörülemez biçimde değiştirdiğini gösterdi ve küresel zaman çizgisini önerdi; bizim kesim tabanlı pencerelerimiz (K6, K7) bu öneriyle aynı. Örneklenmiş negatiflerle hesaplanan metriklerin tam sıralamayla tutarsız olabildiğini ve model sıralamasını çevirebildiğini [Krichene 2020](https://doi.org/10.1145/3394486.3403226) (not read in full) gösterdi; bizim tam havuz sıralamamız (K15) bu sorundan uzak.

### Bu çalışmaya düşen pay

Literatürün genel uyarısı burada da geçerli: ALS'in R4'e üstünlüğü testte küçük (+0,00227), K37 aralığının alt sınırı sıfıra çok yakın ve Holm sonrası anlamlı değil; Recall@10 ve HitRate@10'da sıfırdan ayırt edilemiyor. Literatürün güçlü referanslar konusundaki bulgularıyla birlikte okunduğunda, "ALS yakın dönem kurallarını geçiyor" yerine "zaman ağırlıklı ALS, en güçlü kuralla NDCG@10'da aynı düzeyde ya da biraz önde; zamansız sinirsel model ise açıkça geride" demek daha savunulabilir.

Coverage: Yukarıdaki makaleler bir indirme aracının tam metin özetinden okundu, makalenin kendisinden değil; bir sayıyı yeniden kullanmadan önce makaleyle karşılaştırın. H&M üzerinde graf modellerini yakın dönem referanslarına karşı koyan yayımlanmış sonuç bulamadık; son birkaç haftanın arXiv ön baskıları eksik olabilir.
