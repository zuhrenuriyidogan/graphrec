# Durum (22 Aralık 2026, 17:30)

## 1. Genel
**Yolunda, ama süre dar.** 26 Aralık sonuna ≈ 4 gün, 29 Aralık'a ≈ 7 gün. Asıl koşular (`ayar`) henüz başlamadı.

## 2. Senden beklenen
- **Ekibe yaz: N kararı netleşene kadar kimse `ayar` başlatmasın** ve `butce-karari-n8` birleştirilmesin.
  `server-run` o daldan ayrıldı; `server-run` birleştirilirse N = 8 kararı da birleşir.
- Tunay'dan LightFM ve BERT4Rec `olcum` çıktıları (N kararı için). Son saat: 23 Aralık 10:00; gelmezse N = 8.
- Hocaya §18 (sunucu ölçümü) ve §19 (ALS düzeltmesi) bilgisi.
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
  atıfta adı geçen 2. ve 3. ürün gösterilen 8 ürün arasında olmayabiliyor (form_F1 madde 2). Ekip/hoca kararı gerekir.
- "En son ürün" sadakat tabanı yok.
- `tablolar.py` artık eksik seed'de duruyor (`test_eksik_seed_dur`).
- ALS düzeltmesinden sonra tam birim testi ve smoke henüz koşmadı (sunucu zincirinde sırada).
