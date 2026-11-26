# Kural belgesi değişiklikleri: v1.2 → v1.3

Bölüm 12 prosedürüyle hazırlanan değişiklik özeti. Bu maddeler kural **değiştirmez**; v1.2'nin açık
bıraktığı noktaları netleştirir. Kod (`hm_pipeline/`, `score_predictions_hm.py` içindeki
`RULES_VERSION = "1.3"`) ve yayın paketleri (`hm-v1-smoke`, `hm-v1-tune`, `hm-v1`) bu maddelere göre
üretilmiştir. Belgenin kendisi (`HM_Donmus_Kurallar_ve_Is_Plani (1).md`) bu tablo eklenerek v1.3 olarak
yayınlanır.

## Değişiklik özeti

| # | Kural | v1.2'deki açık nokta | v1.3 kararı | Kodda |
|---|---|---|---|---|
| 1 | **K12** | "0 = bilinmiyor" deniyor, ama `articles.csv`'de kategorik sütunlarda null yok; bilinmeyenler kodla yazılmış (−1/Unknown, `garment_group` 1001/Unknown, algılanan renk 6/Undefined ve 14/undefined). | `*_idx` **kod** sütunu üzerinden atanır. Null, kod −1 ve etiketi (büyük-küçük harf duyarsız) "Unknown" ya da "Undefined" olan değerler **0**; kalan kodlar artan sırayla 1, 2, … | `config.UNKNOWN_CODES`, `UNKNOWN_LABELS`; `item_tables._categorical_idx` |
| 2 | **K13** | "Ürün tipi", tip ortalamasının ağırlığı, "son N gün" sınırı ve boş değerler tanımlı değil. | Ürün tipi = `product_type_no` (132 kod; `product_type_name` 131 değer). Tip ortalaması = tipin eğitim olay fiyatlarının ortalaması (**satış ağırlıklı**); tipte hiç satış yoksa tüm eğitim olaylarının ortalaması. Hiç satılmamış ürünün `price_mean`'i = tip ortalaması; `rel_price = price_mean / tip ortalaması`. `price_last28` boşsa `price_mean`. `first_seen` ve `age_days` satılmamış üründe boş kalır. `n_train` = eğitimdeki **olay** sayısı (K3 sonrası). Son N gün = `day_idx ≤ N`, `day_idx = cut − date` (≥ 1); yani son 7 gün = cut−7 … cut−1. | `config.ITEM_TYPE_COL`, `LAST_N_DAYS`; `windows.build_item_dyn` |
| 3 | **K13 kapsamı** | `item_dyn`'in tüm müşterilerden mi, paketin örnekleminden mi hesaplanacağı yazmıyor. | `item_dyn` ve sıcak havuz **paketin kendi örnekleminden** hesaplanır (Bölüm 9 sınırlamalar: "havuz ve popülerlik tam veriye göre farklı"; K48; K53). Sonuç: v1 sıcak havuzu ≈ 90–93 bin; Bölüm 7.2'deki "≈ 100 bin" tahmini tam veriye göredir (%20 örneklemde tüm zamanda satılmış ürün sayısı 93.384). | `run_stage2`, `windows` |
| 4 | **K19 / Aşama 4 madde 2** | Hash'lerin nasıl hesaplanacağı (sıralama, sütun, sayı biçimi) tanımlı değil. | İçerik hash'i = sabit anahtara göre sıralanmış, sabit sütun sıralı tablonun `polars.write_csv()` (varsayılan ayarlar, null = boş hücre) çıktısının sha256'sı. `cust_idx` yerine `customer_id` kullanılır (atanma sırası pinli değil). Float sütunlar 4 ondalığa yuvarlanıp Float64 yazılır. `protocol_hash` ve `pool_policy_hash` `score_predictions_hm.PROTOCOL` tarifiyle; parmak izi = sha256'nın ilk 12 karakteri. | `fingerprint.content_hash`, `run_stage2.stage2_hashes`, `score_predictions_hm` |
| 5 | **K38** | R3'te "kendi içinde popülerliğe göre" ifadesinin hangi popülerlik olduğu yazmıyor. | R3 ve R4'te müşterinin geçmiş ürünleri **R2 popülerliğine** (seçilen W) göre sıralanır, eşitlikte `tie_key` (K17). Maske (K8) uygulandıktan sonra R4 ilk 2 slotu alır. R2'nin W'si `val`'de next_distinct / T1 NDCG@10'a göre seçilir, eşitlikte küçük W (seçilen: W = 14). | `hm_pipeline/refs.py` |

## Ek: Bölüm 7.2 sapma notu

v1 test penceresi sıcak havuzu 92.769, beklenen "≈ 100 bin"den −%7,2 sapar (eşik %5). Sebep
madde 3'te: tahmin tam veriye göre yazılmıştır. Bu yüzden v1 Aşama 2 `--accept-deviation` ile çalışır;
sapma `config_hm_v1.json` → `expected_check` alanında kayıtlıdır. Diğer büyüklükler %2'nin içindedir.

## Etkisi

- Veriyi etkileyen maddeler (1-3) paket sürümünü belirler: yayınlanan `hm-v1*` paketleri zaten bu
  kararlarla üretildi; v1.2'ye göre üretilmiş başka bir paket kullanılmaz (K49).
- Sızıntı denetimi (Aşama 4) bu tanımları bağımsız olarak yeniden hesaplar; üç paket de 30/30 geçmiştir.
