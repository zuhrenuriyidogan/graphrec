# Faz 0: envanter ve plan (22 Aralık 2026, 16:46'da başladı)

## Envanter (komut çıktılarından)

| Ne | Değer |
|---|---|
| Makine | **Uzak sunucu değil**: Acer Nitro AN515-58 dizüstü (`LAPTOP-4FOEH44U`), Windows 11 |
| GPU | RTX 4060 Laptop, 8188 MiB, sürücü 617.14, CUDA 13.4; boşta, başka süreç yok |
| CPU / RAM | i7-12700H; 15,7 GB (ölçüm anında 2,4 GB boş: tarayıcı ve sistem) |
| Disk | C: 953 GB, 405 GB boş |
| Python | 3.14.3 (sistem); proje ortamı `~/graphrec/venv` (torch 2.14.1+cu130) |
| Başka kullanıcı | yok (kişisel bilgisayar) |
| Uyku | prizde ve pilde "hiç uyuma"; pil %100, prizde |
| tmux | yok; uzun işler arka plan süreciyle, kaldığı yerden sürer betiklerle |
| Ham veri | yalnızca `articles.csv`; `transactions_train.csv` ve `customers.csv` yok (indirilecek) |
| Stage 1/2 çıktıları | yok (yeniden üretilecek) |
| Paketler | `~/hm_data/packages`: smoke, tune, v1, iki 2019 paketi (Kaggle'la `SHA256SUMS` aynı) |
| Sonuçlar | `~/hm_data/results_v18`: ALS ve FunkSVD `olcum` |

## Depo durumu ve inceleme notunun doğrulanması

- `main` = `52257dc`. Bütçe kararı (N = 8) `butce-karari-n8` dalında, henüz `main`'de değil. `server-run` bu dalın
  üstünden açıldı.
- "Geçerli GPU sonucu yok": **artık geçerli değil**; 22 Aralık'ta `olcum` koşuları yapıldı (`sonuclar/OLCUM_v1.8.md`).
- Açıklama iddiası, sadakat testi, istatistik gücü, kod sha'sı, ALS ≈ R4 maddeleri: faz 3 denetiminde doğrulanıyor.

## Planı belirleyen iki gerçek

1. **Bu makine resmî GPU koşularının tamamını yetiştiremez.** T4 ölçümleriyle N = 8'de çekirdek GPU işi yaklaşık
   FunkSVD 16 + LightGCN 20 + GraphSAGE 32 + MLP 8 + LightFM ~10 = **~86 saat**; 26 Aralık sonuna ~103 saat var,
   8 GB bellek hm-v1'de grafa yetmeyebilir ve FunkSVD dışındakiler 8 GB'ta hiç denenmedi. Dört Kaggle hesabı aynı işi
   paralel yapar. Bu yüzden resmî Kaggle koşuları Kaggle'da kalır (ön kayıtla aynı); burada ALS ve FunkSVD (§16),
   doğrulama, denetim, tablolar, açıklama ve rapor yapılır.
2. **`olcum` zaten koşuldu.** `hm_model` değişirse dört hesabın duman testi ve `olcum`'u geçersiz olur. Faz 4'teki
   optimizasyonlar model koduna dokunmaz; yalnızca denetim sonuçları geçersiz kılan bir hata bulursa değişiklik
   (tarihli ek belgeyle) yapılır.

## Zaman bütçesi (hedef 26 Aralık 23:59 ≈ 103 saat; teslim 29 Aralık ≈ 175 saat)

| Faz | Ne zaman | Süre | Bitiş ölçütü |
|---|---|---:|---|
| 0 Envanter, plan | 22 Ara | 1 sa | bu dosya |
| 1 Ortam, birim testleri | 22 Ara akşam | 3 sa | testler veri/paket yüzünden atlanmadan geçer |
| 3 Denetim + araştırma (öne alındı) | 22 Ara akşam, 1 ile paralel | 2 sa | bulgular ikinci ajanca sınanmış |
| 2 Smoke zinciri (ön işleme → tablolar, kes-sürdür) | 22 gece – 23 Ara | 8 sa | `run_pipeline.sh` baştan sona |
| 4 Hız/kalite (model kodu dışı) | 23 Ara | 4 sa | gerekiyorsa; deney günlüğü |
| 5 Resmî koşular | 23–26 Ara | Kaggle: ekip; yerel: ALS, FunkSVD ~17 sa | `ana` bitmiş, sabit epoch commit |
| 6 Test kapısı ve tablolar | 26 Ara | 3 sa | senin yazılı onayınla 2019 testi |
| 7 Açıklama ve rapor | 23–28 Ara (paralel) | 10 sa | Türkçe sonuç raporu, demo |

**Kritik yol:** `butce-karari-n8` birleşmesi → ekibin Kaggle'da `ayar` → `dogrula` → `ana` → sabit epoch → 2019 testi.
En uzun halka B hesabındaki GraphSAGE (31,7 sa).

## Riskler ve yedek planlar

| Risk | Yedek |
|---|---|
| GPU yok / sunucu gelmez | Resmî koşular Kaggle'da kalır (plan zaten bu) |
| Bellek yetmez (16 GB RAM, 8 GB VRAM) | Ağır işler tek tek; tarayıcı yükü varsa gece; v1 grafı yerelde denenmez |
| Disk dolar | 405 GB boş; ara çıktılar `~/graphrec/run` altında, silinebilir |
| GPU'da aynı seed farklı (GraphSAGE'de görüldü) | K32 eşiği bunu kapsar; rapora yazılır; danışmana sorulur |
| Out-of-memory | batch küçültmek yapılandırmayı değiştirir: yapılmaz; o model Kaggle'da koşar |
| Bağımlılık çakışması | sürümler `requirements-lock.txt`'te sabit |
| Oturum / bilgisayar yeniden başlar | betikler biten aşamayı atlar; durum `reports/STATUS.md` + git log |
| Kullanım sınırı | uzun işler ajanlardan bağımsız süreçlerde; rapor her fazda güncel |
| Eksik veri | HF'den sabit revizyonla indirilir, sha256 doğrulanır |
| Takvim kayar | §10 sırasıyla ek modeller bırakılır (yalnızca süreye bakarak); sonra 2020 testleri |
