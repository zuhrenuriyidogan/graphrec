# Ön işleme raporu: öncesi ve sonrası (%20 paketi, `v1`)

Bu dosya `python -m hm_pipeline.onisleme_raporu` ile üretilir; bütün sayılar veri dosyalarından okunur.

## 1. Öncesi: ham veri (tam veri, %100)

| Büyüklük | Ham veri | Belgedeki referans |
|---|---|---|
| İşlem satırı | 31,788,324 | 31,788,324 |
| Müşteri (customers.csv) | 1,371,980 | 1,371,980 |
| İşlemi olan müşteri | 1,362,281 | 1,362,281 |
| Ürün (articles.csv) | 105,542 | 105,542 |
| Satılmış ürün | 104,547 | 104,547 |
| Tarih aralığı | 2018-09-20 → 2020-09-22 | 2018-09-20 → 2020-09-22 |

## 2. Ön işleme adımları

1. **Ham veri** sabit revizyondan indirilir, sha256 ile doğrulanır, sayılar referansla birebir karşılaştırılır (K1).
2. **Örneklem (K2):** `bucket = int(customer_id[:8], 16) % 1000`; müşteri bazında, kimliğe göre, etkinlikten bağımsız. %1 ⊂ %10 ⊂ %20 iç içe.
3. **Aynı gün birleştirme (K3):** aynı müşteri + aynı gün + aynı ürün tek olay olur (sahte tekrar alımı önler).
4. **Gün içi sıra (K4):** `ord_key` (dosyadaki satır sırası), `article_id` sırası kullanılmaz.
5. **Ürün tabloları (K12-K14):** `item_static` yalnızca articles.csv'den (fiyat/popülerlik yok); `item_dyn` her pencerede yalnızca o pencerenin eğitim döneminden.
6. **Pencereler (K7):** cv1, cv2, val, test; her biri bir haftalık hedef, eğitim yalnızca kesimden önce.
7. **Hedefler:** pencere içindeki ilk alışveriş günü; geçmişi olmayan (yeni) müşteri ana kapsamdan çıkar.

## 3. Sonrası: örneklem ve olay tablosu (%20)

| Büyüklük | Değer |
|---|---|
| Örneklem müşterisi | 274,008 (tam verinin %19.97'si) |
| İşlemi olan örneklem müşterisi | 272,109 |
| Ham işlem satırı (örneklem) | 6,344,658 |
| Birleştirmeden sonra olay | 5,699,733 |
| Birleştirmeyle azalan satır oranı | %10.16 |
| Olayı olan ürün | 93,384 |
| Tekil (müşteri, ürün) çifti | 5,447,227 |
| Tekrar alınan çift oranı | %4.18 |
| Müşteri başına olay (medyan) | 9 |
| Tarih aralığı | 2018-09-20 → 2020-09-22 |

## 4. Örneklem tam veriyle dengeli mi?

Ham işlem satırları üzerinden, tam veri ile örneklemin karşılaştırması.

**Müşteri özellikleri:**

| population | n | age_mean | age_median | age_missing_rate |
|---|---|---|---|---|
| full | 1,371,980 | 36.3870 | 32.0000 | 0.0116 |
| v1 | 274,008 | 36.4037 | 32.0000 | 0.0117 |

| club_member_status | n_full | n_v1 |
|---|---|---|
| None | 6,062 | 1,221 |
| ACTIVE | 1,272,491 | 254,176 |
| LEFT CLUB | 467 | 91 |
| PRE-CREATE | 92,960 | 18,520 |

**Müşteri başına işlem sayısı:**

| küme | işlemli müşteri | işlem | ort. | %25 | medyan | %75 | %95 |
|---|---|---|---|---|---|---|---|
| tam veri | 1,362,281 | 31,788,324 | 23.33 | 3.00 | 9.00 | 27.00 | 91.00 |
| örneklem | 272,109 | 6,344,658 | 23.32 | 3.00 | 9.00 | 27.00 | 91.00 |

**Ürün grubuna göre satış payı:**

| index_group_name | tam veri payı | örneklem payı | mutlak fark |
|---|---|---|---|
| Baby/Children | 0.0383 | 0.0380 | 0.0003 |
| Divided | 0.2246 | 0.2257 | 0.0011 |
| Ladieswear | 0.6422 | 0.6415 | 0.0007 |
| Menswear | 0.0557 | 0.0555 | 0.0002 |
| Sport | 0.0392 | 0.0393 | 0.0001 |

**Satış kanalına göre pay:**

| sales_channel_id | tam veri payı | örneklem payı | mutlak fark |
|---|---|---|---|
| 1 | 0.2960 | 0.2943 | 0.0017 |
| 2 | 0.7040 | 0.7057 | 0.0017 |

**Aylara göre satış payı:**

| ay | tam veri payı | örneklem payı | mutlak fark |
|---|---|---|---|
| 2018-09 | 0.0187 | 0.0186 | 0.0001 |
| 2018-10 | 0.0439 | 0.0441 | 0.0002 |
| 2018-11 | 0.0400 | 0.0401 | 0.0001 |
| 2018-12 | 0.0361 | 0.0361 | 0.0000 |
| 2019-01 | 0.0397 | 0.0399 | 0.0002 |
| 2019-02 | 0.0363 | 0.0360 | 0.0002 |
| 2019-03 | 0.0405 | 0.0403 | 0.0002 |
| 2019-04 | 0.0464 | 0.0468 | 0.0004 |
| 2019-05 | 0.0491 | 0.0495 | 0.0004 |
| 2019-06 | 0.0600 | 0.0594 | 0.0006 |
| 2019-07 | 0.0569 | 0.0569 | 0.0001 |
| 2019-08 | 0.0394 | 0.0394 | 0.0000 |
| 2019-09 | 0.0386 | 0.0387 | 0.0001 |
| 2019-10 | 0.0361 | 0.0361 | 0.0000 |
| 2019-11 | 0.0377 | 0.0379 | 0.0002 |
| 2019-12 | 0.0352 | 0.0353 | 0.0001 |
| 2020-01 | 0.0339 | 0.0339 | 0.0000 |
| 2020-02 | 0.0315 | 0.0315 | 0.0000 |
| 2020-03 | 0.0330 | 0.0331 | 0.0001 |
| 2020-04 | 0.0422 | 0.0422 | 0.0000 |
| 2020-05 | 0.0428 | 0.0427 | 0.0001 |
| 2020-06 | 0.0555 | 0.0554 | 0.0002 |
| 2020-07 | 0.0425 | 0.0423 | 0.0002 |
| 2020-08 | 0.0389 | 0.0389 | 0.0000 |
| 2020-09 | 0.0251 | 0.0249 | 0.0002 |

## 5. Pencereler

| pencere | kesim | bitiş | eğitim olayı | hedef müşteri | yeni müşteri (çıkarıldı) | hedef satırı | tekrar oranı | cold hedef | sıcak havuz |
|---|---|---|---|---|---|---|---|---|---|
| cv1 | 2020-08-26 | 2020-09-01 | 5,511,894 | 14,850 | 1,206 | 43,376 | 0.0398 | 1,937 | 90,346 |
| cv2 | 2020-09-02 | 2020-09-08 | 5,563,363 | 13,930 | 1,162 | 39,986 | 0.0405 | 2,680 | 91,126 |
| val | 2020-09-09 | 2020-09-15 | 5,611,114 | 13,129 | 1,102 | 38,237 | 0.0415 | 2,671 | 91,999 |
| test | 2020-09-16 | 2020-09-22 | 5,656,893 | 12,575 | 1,079 | 36,151 | 0.0416 | 2,025 | 92,769 |

## 6. Sızıntı denetimi (Aşama 4)

- SONUÇ: 30 geçti, 0 başarısız, 0 beklemede -> paket yayınlanabilir
- Enjeksiyon testi: 21 kasıtlı hata eklendi, 21 tanesi hedef kontrolünce yakalandı.
- Model tarafında ek olarak: her koşuda kesim kontrolü (K26: `date < cut` assert + 3.000 örneğin bağımsız doğrulanması) ve her model ailesi için sorgu anı değişmezliği testi (K27).
- Not: ikinci uygulamanın hash'leri verilmedi (--peer-hashes); 17/21'in o kısmı bu çalıştırmada doğrulanmadı.
