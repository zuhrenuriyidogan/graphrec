# Faz 2 ölçüm (`olcum`) raporu: hesaplar ve yerel modeller (v1.8, 21–22 Aralık 2026)

Bu belge, bütçe kararı (`DEGISIKLIKLER_v1.8.md` madde 6) için A hesabının (Öykü) koştuğu üç modelin `olcum` kaydıdır:
LightGCN-dikkat (Kaggle T4), ALS (yerel CPU) ve FunkSVD (yerel GPU). B hesabının (Zührenur) iki modeli de eklendi:
GraphSAGE-dikkat (§15'ten sonra yeniden) ve SR-GNN (ek model), ikisi de Kaggle T4. `olcum`, `ayar`'ın deneme 0 ve 1'idir (baz ayar ve
baz tekrarı, hm-v1-tune val, seed 42; Optuna örneklemesi yok). Bütçe kararından sonra `ayar` deneme 2'den sürer.

Sayılar tek seed'lik, ayarsız baz koşularıdır; modeller arası karşılaştırma `ana`'nın seed ortalamasıyla yapılır.
Buradaki NDCG değerleri yalnızca baz ayarın durumunu ve bütçe hesabını gösterir. Hiçbir test penceresi açılmadı.

Ham kayıt: `olcum_v1.8/` (loglar, `tuning/olcum_*.json`, her koşunun `params`/`summary`/`curve` dosyaları; ağırlıklar
ve tahmin dosyaları repoda yok, yollardaki kullanıcı klasörü `~`).

## 1. Ortam ve kod

| Model | Cihaz | Kod | Paketler |
|---|---|---|---|
| LightGCN-dikkat | Kaggle Tesla T4 (A hesabı); Python 3.13.16, torch 2.11.0+cu130, polars 1.35.2, numpy 2.1.3 | `main` `eb795b2` (§15 düzeltmesiyle yeni not defteri) | Kaggle `hm-v1-smoke`, `hm-v1-tune`, `hm-v1-ana`, `hm-v1-2019-paket` |
| ALS | Yerel CPU (Windows, i7-12700H); Python 3.14.3, `implicit` 0.7.3 (CPU), polars 2.2.0, numpy 2.5.4 | `eb795b2` | `~/hm_data/packages`, Kaggle'dakilerle aynı (aşağıda) |
| FunkSVD | Yerel GPU (RTX 4060 Laptop), ayrı ortam `~/hm_data/venv_gpu`; Python 3.14.3, torch 2.14.1+cu130, polars 2.2.0, numpy 2.5.4 | `eb795b2` | aynı |
| GraphSAGE-dikkat | Kaggle Tesla T4 (B hesabı); Python 3.13.16, torch 2.11.0+cu130, polars 1.35.2, numpy 2.1.3 | `main` `eb795b2` (§15 düzeltmesiyle yeni not defteri; model sha256 `df54947c…`) | Kaggle, A ile aynı dört dataset |
| SR-GNN | Kaggle Tesla T4 (B hesabı); aynı sürümler | `faz2-s2` (`8407eae`; `srgnn.py` §15'ten etkilenmedi, sha256 `8c99f3d1…` `main` ile aynı) | aynı |

**Paketlerin Kaggle'la aynılığı (22 Aralık):** Dört Kaggle dataset'i indirildi. Zip'lerdeki her dosya kendi
`SHA256SUMS`'ıyla doğrulandı (49 + 49 + 49 dosya, uyuşmaz 0). Yerel `hm-v1-smoke`, `hm-v1-tune` ve `hm-v1`'in
`SHA256SUMS` dosyaları Kaggle'dakilerle birebir aynı, yerel dosyaların hepsi bu listeyle eşleşiyor. `hm-v1-2019`
içi açılmadan `~/hm_data/packages/hm-v1-2019`'a çıkarıldı; 57 dosyanın hepsi `SHA256SUMS`'la eşleşiyor.

## 2. Sonuçlar

hm-v1-tune val, `next_distinct`, T1 (sıcak havuz), 6.215 müşteri. Referanslar (eğitimsiz, aynı pencere):
R1 0,004949, R2 (W = 14) 0,012409, R3 0,015193, R4 0,016611.

| Model | Deneme 0 / 1 NDCG@10 | Recall@10 | HitRate@10 | En iyi epoch | Tune koşusu (duvar saati) |
|---|---|---:|---:|---|---:|
| ALS | 0,01626 / 0,01626 | 0,02449 | 0,0526 | — (tek fit) | 1,1 dk |
| FunkSVD | 0,01139 / 0,01139 | 0,01874 | 0,0391 | 84 / 84 | 25,0 dk |
| LightGCN-dikkat | 0,01091 / 0,01091 | 0,01727 | 0,0359 | 6 / 6 | 26,0 dk |
| GraphSAGE-dikkat | 0,00709 / 0,00560 | 0,01356 / 0,01153 | 0,0330 / 0,0291 | 13 / 8 | 48,5 dk (ortalama) |
| SR-GNN | 0,01075 / 0,01075 | 0,01724 | 0,0391 | 3 / 3 | 25,7 dk |

- **Aynı seed:** ALS (CPU) ve FunkSVD (GPU) iki denemede birebir aynı. LightGCN'de (T4) iki denemenin kayıpları
  ~1e-9, skorları en fazla 6,7e-6 farklı; birkaç sıra yer değiştiriyor, NDCG aynı. LightGCN'de `AYNI_SEED_SARTI`
  False'tur; bu GPU farkını K32 eşiği kapsar.
- **Duman ve K27:** LightGCN'in §15'ten sonraki duman testi Kaggle'da geçti (K26, K25 başlangıç kaybı 0,6918, K27
  GEÇTİ, Hücre 2b `cihaz=cuda kayıplar aynı=True skor en büyük fark=4.47e-08`). FunkSVD için GPU'da smoke'ta aynı seed
  iki koşu birebir aynı, K27 GEÇTİ (`loglar/funksvd_gpu_kontrol.log`). ALS'nin K27'si 18 Aralık turunda geçti, ALS
  CPU'da kaldı.
- **Aynı seed (B):** SR-GNN'in iki denemesi birebir aynı. GraphSAGE-dikkat'te (T4) iki deneme aynı başlıyor (1. epoch
  NDCG 0,00178 / 0,00175), fark epoch'larla birikiyor (13. epoch 0,00692 / 0,00580); en iyi epoch 13 / 8, T1 NDCG fark
  0,00149. K32 eşiği GraphSAGE için bu yüzden ≈ 0,0015. GraphSAGE'de `AYNI_SEED_SARTI` False'tur.
- **Duman ve K27 (B):** GraphSAGE-dikkat (§15'ten sonra) smoke'ta K26 geçti, en iyi epoch 16, T1 NDCG 0,01115, K27
  GEÇTİ, Hücre 2b `cihaz=cuda kayıplar aynı=False skor en büyük fark=0.00372`. SR-GNN smoke'ta K26 geçti, en iyi epoch
  3, T1 NDCG 0,00514, K27 GEÇTİ, Hücre 2b `cihaz=cuda kayıplar aynı=True skor en büyük fark=0`.
- **§15 düzeltmesi (GraphSAGE):** ilk satışı son 7 günde olan ürünler tune top-10'unda %0 (düzeltmeden önce %90; eski
  ölçüm 0,00116 / en iyi epoch 2).
- **§15 düzeltmesi (LightGCN):** ilk satışı kesimden önceki son 7 günde olan ürünler tune top-10'unun %0,02'si
  (havuzdaki payları %0,95). Smoke'ta düzeltme öncesi ve sonrası T1 NDCG aynı (0,00689), top-10'daki farklı ürün
  1.847 → 1.837.

## 3. Bütçe (madde 6 formülü)

İhtiyaç = t·(N + graf) + t·2,005·(6 `dogrula` + `ana` + 3 test 2020) + t·1,07·3 test 2019. Oranlar paketlerin
`window_stats.json`'ından (hm-v1/tune 2,005; hm-v1-2019 test/tune 1,07). graf = 6 yalnızca LightGCN'de.

| Model | Nerede | t (saat) | N = 20 | N = 12 | N = 8 |
|---|---|---:|---:|---:|---:|
| LightGCN-dikkat | Kaggle A | 0,4336 | 28,3 | 24,9 | 19,6 |
| ALS | yerel CPU | 0,0190 | 1,1 | 1,0 | 0,75 |
| FunkSVD | yerel GPU | 0,4169 | 24,7 | 21,4 | 16,4 |
| GraphSAGE-dikkat | Kaggle B | 0,8075 | 47,9 | 41,4 | 31,7 |
| SR-GNN | Kaggle B | 0,4277 | 25,4 | 21,9 | 16,8 |

- Kaggle kotası yalnızca LightGCN'e (ve kota kalırsa A'nın ek modeli Two-Tower'a) gider; ALS ve FunkSVD Kaggle
  kotası harcamaz. 30 saatlik kotada sınır 24 saattir: LightGCN N = 12'de bunu az farkla aşar, N = 8'de sığar.
- FunkSVD'nin GPU süresine deneme 1 sırasında aynı bilgisayarda yapılan bir analiz karıştı (epoch 13,4 → 16,7 sn);
  t biraz temkinli (yüksek) olabilir.
- B hesabının kotası Colab Pro bağlantısıyla haftalık 45 saat; ölçümlerden sonra kalan ≈ 40 saat, sınır (× 0,8)
  ≈ 32 saat. GraphSAGE-dikkat N = 12'de tek başına bunu aşar (41,4); N = 8'de 31,7. SR-GNN ile birlikte N = 8'de 48,5.

## 4. Gözlemler (yorum değil; `ana`'dan sonra yeniden bakılır)

Tune val top-10 (`next_distinct`), deneme 0:

| Model | Farklı ürün | En sık ürünün göründüğü müşteri payı | İlk 10 ürünün ortalama payı | 1. sırada en sık ürünün payı | İlk satışı son 35 günde olan ürün payı |
|---|---:|---:|---:|---:|---:|
| ALS | 1.871 | %8,8 | %6,9 | %2,1 | %20,8 |
| FunkSVD | 5.353 | %17,6 | %11,1 | %6,1 | %13,6 |
| LightGCN-dikkat | 944 | %95,5 | %73,7 | %80,6 | %54,0 |
| GraphSAGE-dikkat | 109 | %73,0 | %52,6 | %31,8 | %46,5 |
| SR-GNN | 1.711 | %28,3 | %19,5 | %7,6 | %10,1 |

(Havuzda ilk satışı son 35 günde olan ürün payı %3,8.)

- **LightGCN-dikkat'in baz ayarı büyük ölçüde ortak bir "yeni ve popüler" listesi öneriyor:** en sık ürün
  müşterilerin %95'inin top-10'unda, 1. sıradaki ürün %81'inde aynı. ALS ve FunkSVD'de bu oran %2–18.
- **Erken aşırı öğrenme:** LightGCN'in kaybı 0,41'den 0,03'e iner, NDCG 6. epoch'ta tepe yapar. Katman ağırlıkları
  0. katmana kayar (0,43 → 0,89), yani tahmin büyük ölçüde yayılımsız gömmeye dayanır.
- **GraphSAGE-dikkat da dar bir liste öneriyor:** top-10'larda 109 farklı ürün (deneme 1'de 78, en sık ürün
  müşterilerin %99,7'sinde). Madde 15'teki açık sorun; son hafta ürünleri artık listede yok.
- Optuna'nın arama alanı (l2, lr, katman, τ, d) bu davranışa doğrudan dokunur. `ayar`'dan sonra aynı tablo bu
  sütunlarla yeniden çıkarılır; sürerse raporun popülerlik yanlılığı ve sınırlamalar bölümüne (madde 13) girer.
- **FunkSVD CPU ve GPU:** 21 Aralık'taki CPU ölçümü (yerel, 2019 paketi bağlı değilken) 0,01131 / en iyi epoch 42 /
  49,3 dk verdi (`loglar/funksvd_olcum_cpu_21aralik.log`). GPU'da sayı yolu farklı (rastgele üreteç ve toplama sırası)
  ama sonuç yakın: 0,01139 / epoch 84 / 25,0 dk. Bundan sonra FunkSVD'nin bütün adımları GPU'da koşar; bu yüzden
  CPU ölçümü bütçede kullanılmaz.

## 5. Bu belgede olmayanlar

- C, D hesaplarının `olcum`'u (LightFM-dikkat, MLP-dikkat) ve ek modeller (Two-Tower, BERT4Rec, SASRec). Bütçe kararı hepsi gelince verilir.
- ItemKNN: 22 Aralık'ta koşulmama kararı (`DEGISIKLIKLER_v1.8.md` §16); yarım kalan ölçüm denemesi yedekte, sonuç
  üretmedi.
