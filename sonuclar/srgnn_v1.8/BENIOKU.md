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

K33 adayı yalnız deneme 4 (deneme 3 eşiği aşıyor ama deneme 4'ten eşikten fazla geride). Seçim henüz
yapılmadı: `dogrula` (deneme 4 ve baz, hm-v1 val, 3 seed) bekliyor. Tablodaki sayılar tek seed'liktir.

Kontrol (23 Aralık): sekiz koşuda şablon, model, puanlayıcı ve hedef sha256'ları aynı; şablon ve model repodaki
dosyalarla aynı; özet NDCG@10 kullanıcı başı metriklerin ortalamasına ve ayar tablosuna eşit; Optuna veritabanında
8 deneme de COMPLETE; yalnız val penceresi var; deneme 0 ve 1'in eğrileri `olcum` kayıtlarıyla aynı. Ürün
sayıları sıcak havuz tahmin dosyalarından (next_distinct, 6.215 müşteri) hesaplandı.

## Dosyalar

| Klasör | İçerik |
|---|---|
| `tuning/` | `srgnn_optuna.csv` (deneme tablosu), `olcum_srgnn.json` (bütçe raporu). |
| `kosu_ozetleri/.../optuna_00N/` | params, run_manifest, summary, curve, popbias, groups (seed 42). |
| `loglar/` | `srgnn_ayar_kaggle.log` (Kaggle Logs sayfasından; debugger ve nbconvert satırları çıkarıldı). |

**Konmayanlar:** model ağırlıkları, tahmin dosyaları, kullanıcı başı metrikler ve Optuna veritabanı (Kaggle'da
`srgnn ayar` sürümünün Output'unda, yerelde `~/hm_data/kaggle_ciktilari/srgnn_ayar`).
