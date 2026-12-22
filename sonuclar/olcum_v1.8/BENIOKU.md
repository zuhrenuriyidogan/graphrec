# Faz 2 ölçüm (`olcum`) çıktıları: hesaplar ve yerel modeller

`sonuclar/OLCUM_v1.8.md` belgesinin ham kaydı (21–22 Aralık 2026). Sayılar tek seed'lik baz koşularıdır.

| Klasör | İçerik |
|---|---|
| `loglar/` | `lightgcn_dikkat_duman_kaggle.log` ve `lightgcn_dikkat_olcum_kaggle.log` (Kaggle Output'undan; debugger uyarıları, nbconvert ve epoch arası readout satırları çıkarıldı), `als_olcum.log`, `funksvd_olcum_gpu.log` (bütçede kullanılan), `funksvd_olcum_cpu_21aralik.log` (CPU'daki ilk ölçüm, yalnızca kayıt), `funksvd_gpu_kontrol.log` (GPU'da aynı seed ve K27). B hesabı: `graphsage_dikkat_duman_kaggle.log`, `graphsage_dikkat_olcum_kaggle.log`, `srgnn_duman_kaggle.log`, `srgnn_olcum_kaggle.log` (aynı biçimde temizlendi; duman log'ları Kaggle sayfasından kopyalandı). C hesabı: `lightfm_dikkat_duman_kaggle.log` (Kaggle sayfasından kopyalandı) ve `lightfm_dikkat_olcum_kaggle.log` (Kaggle'dan indirildi; ilk ve son readout satırı bırakıldı). D hesabı: `mlp_dikkat_duman_kaggle.log`, `mlp_dikkat_olcum_kaggle.log`, `sasrec_duman_kaggle.log`, `sasrec_olcum_kaggle.log` (Kaggle Logs sekmesinden; eğitimin ilk ve son readout satırı bırakıldı). |
| `tuning/` | `olcum_{model}.json`: bütçe raporları (madde 6). |
| `kosu_ozetleri/<sample_id>/<model>/val/<varyant>/` | Her koşunun `params_seed42.json` (ayarlar, süreler, cihaz, kütüphane sürümleri, kod sha256), `summary_seed42.csv` ve `curve_seed42.csv`. |

**Konmayanlar:** model ağırlıkları, tahmin dosyaları, kullanıcı başı metrikler ve Optuna veritabanları (yerelde
`~/hm_data/results_v18`, Kaggle'da not defteri sürümünün Output'u). Yollardaki kullanıcı klasörü `~` ile değiştirildi.
