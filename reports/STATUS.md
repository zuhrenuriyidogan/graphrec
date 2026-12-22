# Durum (22 Aralık 2026, 17:05 TR / 14:05 UTC)

## 1. Genel durum: **yolunda** (sunucuya geçildi)
26 Aralık sonuna ~103 saat, 29 Aralık'a ~175 saat.

## 2. Senden beklenenler
1. **`butce-karari-n8` PR'ını birleştir.** Denetimde Kaggle'da koşan modellerde sonucu geçersiz kılan hata yok.
   https://github.com/tunaycakicit/graphrec/pull/new/butce-karari-n8
2. **Sunucu parolasını güçlendir ve (isteğe bağlı) SSH anahtarı ekle.** Parola sohbette yazıldı ve çok kısa.
   Değiştirirsen yenisi bana gerekir ya da anahtar eklemelisin (komutlar sohbette).

## 3. Son güncellemeden beri
- Sunucu envanteri: `ws-mef-0002`, Ubuntu 24.04, RTX 2080 Ti 11 GB, 20 çekirdek, 62 GB RAM, 290 GB boş, GPU boşta.
  Makine paylaşımlı (`talha` oturumları açık).
- Depo sunucuya kopyalandı (`~/graphrec/graphrec`, dal `server-run`, GitHub'a push edilmedi).
- Yerel ortam ve `requirements-lock.txt`.

## 4. Şu an koşanlar
- Sunucu, `tmux` oturumu `graphrec`: kurulum → ham veri + ön işleme + denetim + paket → birim testleri → smoke turu.
  Log: `~/graphrec/run/zincir.log`. Tahmin: veri aşaması 1–2 saat, testler 1–2 saat, smoke turu birkaç saat
  (bu donanımda ölçülmedi).
- Dizüstünde: birim testleri.

## 5. Sorunlar
- Denetim bitti. İki bulgu düzeltme istiyor: (a) ALS güven ağırlığı kural belgesindeki `1+α·w` yerine `α·w`
  (yalnızca ALS; ALS `ayar`'ından önce karar verilecek); (b) anket formu anlama sorusunun cevabını basıyor (form
  dağıtılmadan önce). Kalanı rapor ifadesi ya da küçük düzeltme.
