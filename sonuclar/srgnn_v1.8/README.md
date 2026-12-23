# SR-GNN sonuçları (v1.8, B hesabı)

Bütün SR-GNN sonuçları bu klasörde toplanır. Duman ve `olcum` kayıtları `sonuclar/olcum_v1.8/` altında.

## `ayar` (tune val, seed 42, N = 8; 22 Aralık 2026)

Kaggle, Tesla T4, 9844,5 s. Deneme 0 ve 1 `olcum` koşularıdır (baz ×2, iki koşu aynı; eşik 0,001).

| Deneme | adim | d | lr | S | T1 next_distinct NDCG@10 | Baza fark | En iyi epoch | Farklı ürün (ilk 10) | En sık ürünü gören |
|---|---|---|---|---|---|---|---|---|---|
| 0 (baz) | 1 | 128 | 0,0010 | 20 | 0,010746 | 0 | 3 | 1680 | %28,6 |
| 1 (baz tekrar) | 1 | 128 | 0,0010 | 20 | 0,010746 | 0 | 3 | 1680 | %28,6 |
| 2 | 1 | 64 | 0,0020 | 50 | 0,011036 | +0,0003 | 3 | 1887 | %28,8 |
| 3 | 1 | 128 | 0,0015 | 50 | 0,012076 | +0,0013 | 3 | 2257 | %26,2 |
| **4** | 1 | 64 | 0,0043 | 50 | **0,013386** | **+0,0026** | 13 | 4488 | %21,1 |
| 5 | 2 | 128 | 0,0032 | 20 | 0,010885 | +0,0001 | 4 | 4562 | %15,5 |
| 6 | 2 | 128 | 0,0011 | 20 | 0,010709 | −0,0000 | 4 | 2958 | %17,2 |
| 7 | 3 | 64 | 0,0018 | 20 | 0,011078 | +0,0003 | 3 | 1432 | %25,8 |

K33 adayı yalnız deneme 4 (deneme 3 eşiği aşıyor ama deneme 4'ten eşikten fazla geride). Bu tablodaki
sayılar tek seed'liktir; seçim aşağıdaki `dogrula` ile yapıldı.

Kontrol (23 Aralık): sekiz koşuda şablon, model, puanlayıcı ve hedef sha256'ları aynı; şablon ve model repodaki
dosyalarla aynı; özet NDCG@10 kullanıcı başı metriklerin ortalamasına ve ayar tablosuna eşit; Optuna veritabanında
8 deneme de COMPLETE; yalnız val penceresi var; deneme 0 ve 1'in eğrileri `olcum` kayıtlarıyla aynı. Ürün
sayıları sıcak havuz tahmin dosyalarından (next_distinct, 6.215 müşteri) hesaplandı.

## `dogrula` (hm-v1 val, seed 42/43/44; 23 Aralık 2026)

Kaggle, Tesla T4, 29605,7 s (8 sa 13 dk), `DUR` yok.

| Deneme | Seed 42 | Seed 43 | Seed 44 | Ortalama T1 next_distinct NDCG@10 | En iyi epoch |
|---|---|---|---|---|---|
| 0 (baz) | 0,012571 | 0,012543 | 0,013074 | **0,012729** | 13 / 11 / 7 |
| 4 | 0,013508 | 0,013507 | 0,014042 | **0,013686** | 27 / 20 / 10 |

**Seçim (K33): deneme 0 (baz; adim 1, d 128, lr 0,001, S 20).** Deneme 4 üç seed'in üçünde de bazdan
yüksek, ama ortalama fark 0,000956 ve eşik 0,001; kural gereği baz kalır. Elle değiştirilmez.

Kontrol (23 Aralık): altı koşuda şablon ve model sha256'ları repodaki dosyalarla aynı; özet NDCG@10 kullanıcı
başı metriklerin ortalamasına eşit; Optuna veritabanında 8 deneme de COMPLETE; yalnız val penceresi var.

## `ana` (`hm-v1`, seçilen baz; 23 Aralık 2026)

Kaggle, Tesla T4, `DUR` yok. Val seed'leri `dogrula`'dan alındı; `cv1` ve `cv2` (seed 42) bu adımda koşuldu.

| Pencere | Seed | NDCG@10 | Recall@10 | En iyi epoch | Farklı ürün (ilk 10, sıcak havuz) | En sık ürünü gören |
|---|---|---|---|---|---|---|
| val | 42 | 0,012571 | 0,018778 | 13 | 10937 | %11,8 |
| val | 43 | 0,012543 | 0,018707 | 11 | 10100 | %9,0 |
| val | 44 | 0,013074 | 0,020284 | 7 | 7910 | %12,8 |
| cv1 | 42 | 0,012446 | 0,018850 | 5 | 6632 | %15,2 |
| cv2 | 42 | 0,012640 | 0,020302 | 8 | 9140 | %10,6 |

**`sabit_epoch = 8`** (K35: epoch'lar 5, 7, 8, 11, 13; alt medyan). Testten önce commit edilmeli.

Kontrol: 16 koşunun şablon ve model sha256'ları repodaki dosyalarla aynı; özet NDCG@10 kullanıcı başı
metriklerin ortalamasına eşit; yalnız val, cv1, cv2 pencereleri var.

Sırada: seçim JSON'larını `config/`'e commit → `test_2019`.

## Karışım (§21, `HM_Karisim`; 23 Aralık 2026)

Kaggle, CPU; yeniden eğitim yok. Seçim `hm-v1` val'de: **β = 8, γ = 4**, ikili, W yok. Modelsiz kontrol: β = 1, γ = 0,5.
T1 `next_distinct` NDCG@10.

| Pencere | Ham | Karışım | Modelsiz | R4 | Modelsize fark [%95] | R4 ölçütü | Modelsiz ölçütü |
|---|---|---|---|---|---|---|---|
| val (3 seed) | 0,01273 | **0,02143** | 0,01815 | 0,01611 | 0,00328 [0,00239; 0,00420] | GEÇTİ | GEÇTİ |
| cv1 | 0,01245 | **0,02053** | 0,01729 | 0,01549 | 0,00324 [0,00231; 0,00416] | GEÇTİ | GEÇTİ |
| cv2 | 0,01264 | **0,02207** | 0,01856 | 0,01729 | 0,00352 [0,00248; 0,00459] | GEÇTİ | GEÇTİ |

Ham sonuç birincildir; karışım "keşif" olarak raporlanır (§21). Val seçimin yapıldığı penceredir. Test açılmadı.

Seçim dosyaları: `karisim/config/`; sha256 `karisim_secim_srgnn.json`
`3c3be1823221534b9c33b776236c93827e0618d0d85ace35ac2a96b10428143a`, `karisim_secim_modelsiz.json`
`f6d3af6e959787cb6506375a8f588bc27b57ed1b98e86a36c15fbe452bc3ec9d` (ALS, FunkSVD ve GraphSAGE'ınkiyle aynı).
Resmî `config/` commit'i testten önce ayrıca yapılır.

## Dosyalar

| Klasör | İçerik |
|---|---|
| `tuning/` | `srgnn_optuna.csv` (deneme tablosu), `olcum_srgnn.json` (bütçe raporu). |
| `kosu_ozetleri/.../optuna_00N/` | params, run_manifest, summary, curve, popbias, groups (tune: seed 42; `hm-v1`: seed 42, 43, 44; cv1, cv2: seed 42). |
| `loglar/` | `srgnn_ayar_kaggle.log` (Kaggle Logs sayfasından; debugger ve nbconvert satırları çıkarıldı), `srgnn_dogrula_kaggle.log` (aynı şekilde), `srgnn_ana_kaggle.log`, `srgnn_karisim_kaggle.log`. |
| `karisim/` | seçim JSON'ları, özet ve tablo, ızgara, karışım tahminleri ve kullanıcı başı metrikler. |

**Eklenenler (23 Aralık):** koşu klasörlerindeki `predictions_top20_{warm,full}` ve `per_user_metrics`
dosyaları ile `tuning/` altındaki Optuna veritabanı (rapor, güven aralığı ve ek analiz için; kullanıcılar
yalnız `cust_idx` ile). **Konmayanlar:** model ağırlıkları (`.pt`; büyük, bir kısmı GitHub sınırı olan 100 MB'ın
üstünde). Onlar Kaggle'daki notebook sürümünün Output'undadır; o sürümü silmeyin.

**Ağırlıklar:** GitHub Releases, `agirlik-srgnn-v1.8` (seçilen ayar, `hm-v1`: val (seed 42, 43, 44); ve `ana` cv1, cv2). Diğer denemelerin ağırlıkları
yalnız Kaggle Output'undadır.
