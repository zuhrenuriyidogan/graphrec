# 2019 testi (25 Aralık 2026)

Yazılı onay (25 Aralık): ALS ve FunkSVD bu bilgisayarda, GraphSAGE-dikkat sunucuda, birer kez + karışım test adımı.
LightGCN-dikkat onaya dahil değil (karışım ve commit bekliyor).

Ön koşullar: seçim JSON'ları `origin/main:config/` ile aynı sha256; `sabit_epoch` FunkSVD 3, GraphSAGE 8, ALS yok;
K27 karışım testi (`hm-v1-tune`) GEÇTİ; `hm_model/` 281d9db'den beri değişmedi, sha256'lar `ana` kayıtlarıyla aynı.

Yerel komutlar: `~/hm_data/test2019_logs/yerel_test.sh` (log: `yerel.log`, aynı klasör). Her model için
`optuna_ayar test ... --paket-test hm-v1-2019 --test-onay [--sabit-epoch N]`, sonra
`karisim_defter ... --test-paket hm-v1-2019 --test-onay --secim-sha256 A --modelsiz-sha256 f6d3af6e…`.
Not: `modelsiz` 2019 sonucu her modelin çıktı klasöründe ayrıca hesaplanır (aynı, belirlenimci).

Sunucu (GraphSAGE): `~/graphrec/test_graphsage.sh`, `tmux` oturumu `test2019`, log `run/loglar/test2019-graphsage.log`;
paket `kaggle_paketleri/hm-v1-2019` (laptop kopyasıyla aynı SHA256SUMS). Üç test 25 Aralık'ta başlatıldı.

Sonuç (2019, T1 next_distinct NDCG@10, 3 seed ort.; ham / karışım): ALS 0,022553 / 0,022836; FunkSVD 0,012831 / 0,017696;
GraphSAGE-dikkat 0,007022 / 0,016672; modelsiz 0,016171. Üçü de 25 Aralık'ta bitti; tekrar koşulmaz.

2020 ikincil test (25 Aralık, T1 next_distinct NDCG@10, 3 seed ort.; ham / karışım): ALS 0,022223 / 0,025945;
FunkSVD 0,015164 / 0,021449; modelsiz 0,020576. GraphSAGE-dikkat (sunucu, 04:02 UTC'de bitti) 0,005437 / 0,020376; karışımlı sonuç 2020'de
modelsizin 0,0002 altında (2019'da 0,0005 üstünde). Anlamlılık hesaplanmadı.

ItemKNN (`DEGISIKLIKLER_v1.8.md` §22, sonradan eklendi; yazılı onay 25 Aralık, sunucu, birer kez; ham / karışım):
2019 0,016038 / 0,023007; 2020 0,015237 / 0,026317.

LightGCN-dikkat (Kaggle, 25 Aralık; 2019, 3 seed ort.; ham / karışım): 0,011748 / 0,018160 (T3 0,011502 / 0,017802).
Karışım seçim sha256 58d6ac85… ve modelsiz f6d3af6e… (`origin/main:config/` ile aynı); logda DUR yok.
2020 ikincil testi 26 Aralık'ta bitti (3 seed ort.; ham / karışım): 0,015945 / 0,023503 (T3 0,015215 / 0,022672);
modelsiz 0,020576. Aynı seçim sha256'ları; logda DUR yok.

---

# Durum (22 Aralık 2026, 17:30)

## 1. Genel
**Yolunda, ama süre dar.** 26 Aralık sonuna ≈ 4 gün, 29 Aralık'a ≈ 7 gün. Asıl koşular (`ayar`) henüz başlamadı.

## 2. Senden beklenen
- **Ekibe yaz: N kararı netleşene kadar kimse `ayar` başlatmasın** ve `butce-karari-n8` birleştirilmesin.
  `server-run` o daldan ayrıldı; `server-run` birleştirilirse N = 8 kararı da birleşir.
- Tunay'dan LightFM ve BERT4Rec `olcum` çıktıları (N kararı için). Son saat: 23 Aralık 10:00; gelmezse N = 8.
- Sunucu parolasını güçlendir (ortak makine).

## 3. Yapılanlar (kanıt)
- ALS güveni `1+α·w` olarak düzeltildi (§19, `unit_tests/test_als_guven.py`); `olcum` yeniden: 1,6 dk/koşu
  (`~/hm_data/results_v18/tuning/olcum_als.json`). Eski çıktı `results_v18_als_eski`.
- Sunucuda paketler yeniden üretildi; events/blocks_train Kaggle ile eşit, refs farkı ≤ 2e-17.
  Dört Kaggle paketi sunucuda sha256 ile doğrulandı (2019 açılmadı).

## 4. Koşan
- **GraphSAGE `olcum` sunucuda bitti** (18:25): koşu 24,8 dk; N = 8 / 12 / 20 için 16,2 / 21,2 / 24,5 saat
  (`sonuclar/olcum_sunucu/`). Model sha256 Kaggle ile aynı.
- Sunucu `tmux olcum`: şimdi birim testleri, ardından tüm smoke turu (CPU).

## 5. Sorunlar ve açık riskler
- GraphSAGE GPU'da aynı seed'le birebir değil (bilinen, `sonuclar/OLCUM_v1.8.md`); K32 eşiği ≈ NDCG'nin %21'i:
  N'yi büyütmek bu modelde az şey kazandırır.
- Tek GPU, ortak makine: başkası kullanırsa ölçülen süre şişer.
- N bütün modellerde eşit olmalı; sunucu yalnız GraphSAGE'i rahatlatır, diğer hesapların kotası ayrıca tutmalı.
- Anket (ön kayıtlı tasarım, değiştirilmedi): açıklamalı koşullarda anlama sorusunun yanıtı açıklamada okunuyor;
  atıfta adı geçen 2. ve 3. ürün gösterilen 8 ürün arasında olmayabiliyor (form_F1 madde 2). Ekip kararı gerekir.
- "En son ürün" sadakat tabanı yok.
- `tablolar.py` artık eksik seed'de duruyor (`test_eksik_seed_dur`).
- ALS düzeltmesinden sonra tam birim testi ve smoke henüz koşmadı (sunucu zincirinde sırada).
