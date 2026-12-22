# Durum (22 Aralık 2026, 17:00)

## 1. Genel durum: **riskli**
26 Aralık sonuna ~103 saat, 29 Aralık'a ~175 saat.

## 2. Senden beklenenler
1. **Sunucu parolasını değiştir ve SSH anahtarı ekle.** Sunucu geçici parolanın süresinin dolduğunu söylüyor
   (komutlar sohbette). Bitince "hazır" yaz.
2. **`butce-karari-n8` PR'ını birleştir.** Denetimde Kaggle'da koşan modellerde sonucu geçersiz kılan hata yok;
   ekip `ayar`'a başlayabilir. https://github.com/tunaycakicit/graphrec/pull/new/butce-karari-n8

## 3. Son güncellemeden beri
- Faz 0: envanter ve plan (`reports/PLAN.md`), kararlar (`reports/DECISIONS.md`).

## 4. Şu an koşanlar
- Proje sanal ortamı kurulumu (yerel).

## 5. Sorunlar
- Denetim bitti. İki bulgu düzeltme istiyor: (a) ALS güven ağırlığı kural belgesindeki `1+α·w` yerine `α·w`
  (yalnızca ALS; ALS `ayar`'ından önce karar verilecek); (b) anket formu anlama sorusunun cevabını basıyor (form
  dağıtılmadan önce). Kalanı rapor ifadesi ya da küçük düzeltme.
- Ham işlem verisi bu makinede yok; ön işlemeyi yeniden koşmak için indirilecek (~3,7 GB).
