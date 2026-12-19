# Duman turu v1.8, Windows: çıktılar

`sonuclar/DUMAN_TURU_v1.8.md` belgesindeki Windows turunun (18 Aralık 2026) ham kaydı. Sayılar smoke örneklemi ve
en fazla 2 epoch'la üretildi; **yorumlanmaz**, yalnızca kodun çalıştığını gösterir.

| Klasör | İçerik |
|---|---|
| `loglar/` | 95 oturum logu (`<grup>_<adım>.log`, CPU modelleri `cpu_<model>_<adım>.log`). 2019 test oturumlarının ve `tablolar_2019`'un logları gizlidir: stdout yazılmadı, stderr ayıklandı. `*_deneme.log`: tablolar düzeltmesinin tur betiğine girmeden önceki denemeleri. |
| `kosu_ozetleri/<grup>/` | Her grubun son sonuç klasöründen her koşunun `params_seed*.json` (ayarlar, süreler: `fit_seconds`, `fit_epoch_seconds`, `epoch_seconds`, cihaz, kod sha256), `summary_seed*.csv` ve `curve_seed*.csv` (epoch eğrisi). Yol: `<sample_id>/<model>/<pencere>/<varyant>/`. |
| `tablolar_2020/` | HM_Tablolar'ın 2020 çıktıları: `karsilastirma_2020.csv`, `ortalamalar_2020.csv`, `kosular_2020.csv`. |
| `aciklama/` | HM_Aciklama çıktıları: `anket/`, `sadakat/`, `demo_verisi.json`. |

**Bilerek konmayanlar:**

- `hm-v1-smoke-2019` altındaki her şey (2019 test sonuçları). Smoke müşterileri hm-v1'in alt kümesi ve smoke-2019
  gerçek 2019 test haftası olduğu için bu dosyalar açılmadı ve repoya girmez; tur bilgisayarında repo dışında durur.
- Model ağırlıkları (`best.pt`, ~5,7 GB), tahmin dosyaları, kullanıcı başı metrikler, Optuna veritabanları ve ara
  oturum kopyaları: koddan yeniden üretilir.

Yollardaki kullanıcı klasörü `~` ile değiştirildi. Turu yeniden koşmak için belgenin son bölümüne bakın.
