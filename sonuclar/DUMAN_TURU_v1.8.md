# Faz 1 duman (smoke) doğrulama turu (v1.8, 18 Aralık 2026)

Bu belge, Kaggle not defterlerinin bütün adımlarının yerelde, smoke paketlerinde çalıştırıldığı turun kaydıdır.
Amaç kodun uçtan uca çalıştığını görmektir; **sayılar yorumlanmaz** (MAX_EPOCHS 2, smoke örneklemi, CPU).
Betik: `araclar/dogrula_tur.py`. Her adım ayrı bir "oturum"dur ve önceki adımın çıktısı Kaggle'daki gibi Input olarak
eklenir.

**Ortam:** macOS, CPU, Python 3.13.5; torch 2.15.0, polars 2.1.0, optuna 5.1.0, implicit 0.7.3, scipy 1.18.1,
numpy 2.3.3. Kod: v1.8, 18 Aralık ekleri dahil (K33 `fit_seconds`, `warn_only`, atıf payı, kod sürümü denetimi).
Model ve şablon dosyaları bu belgenin commit'indekiyle aynıdır (`AGENTS.md` sha256 tablosu).

## Sonuç: tamamlanan gruplar

Her grupta adımlar: duman (K27 sorgu anı testi + Hücre 2b aynı seed) → ayar → oturum sınırı → ayar devamı →
(LightGCN: graf karşılaştırması) → dogrula → ana → sabit epoch → 2019 testi → 2020 testi.

| Grup | Bütün adımlar | K27 | Hücre 2b (CPU) | Sabit epoch (smoke) | Notlar |
|---|---|---|---|---|---|
| LightGCN-dikkat | geçti | geçti | kayıplar aynı, skor farkı 0 | 2 | graf adımı geçti; K33 dalı zorlandı ve geçti |
| GraphSAGE-dikkat | geçti | geçti | aynı, 0 | 1 | |
| MLP-dikkat | geçti | geçti | aynı, 0 | 2 | |
| LightFM-dikkat (hibrit + id) | geçti | geçti | aynı, 0 | 2 / 2 | ikinci kip (id): ana + 2019 testi geçti |
| SASRec | geçti | geçti | aynı, 0 | 1 | |
| BERT4Rec | geçti | geçti | aynı, 0 | 2 | |
| CPU: ALS | geçti | — | — | epoch'suz | |

**Saf eğitim süresi (`fit_seconds`):** 287 koşunun hepsinde yazıldı. Val koşularında epoch başına medyan (CPU, smoke):

| Model | `fit_epoch_seconds` | duvar saati `epoch_seconds` |
|---|---:|---:|
| LightGCN-dikkat | 13,55 | 21,57 |
| GraphSAGE-dikkat | 24,80 | 47,66 |
| MLP-dikkat | 16,53 | 25,80 |
| LightFM-dikkat | 12,40 | 13,96 |
| SASRec | 41,87 | 47,77 |
| BERT4Rec | 38,44 | 40,23 |
| ALS | 2,68 | 3,26 |

Duvar saati epoch arası değerlendirmeyi de içerdiği için büyüktür; fark K33'ün `fit_seconds`'a geçmesinin nedenidir.
Test adımında (değerlendirme yok) iki süre neredeyse aynıdır; `fit_seconds` en fazla 0,05 sn büyük çıktı. Bu
yuvarlamadır (`train_seconds` 0,1, `fit_seconds` 0,01 sn'ye yuvarlanır); hiçbir karar bu farka bağlı değildir.

## Tamamlanmayan gruplar (kod hatası değil)

*Güncelleme: bu grupların hepsi aynı gün Windows turunda tamamlandı (aşağıda "Windows turu").*

Tur, bilgisayarın diski dolduğu için yarıda kaldı (tur her oturumdan önce en az 3 GB boş yer ister). Ardından
iCloud, masaüstündeki repo dosyalarının yerel kopyalarını boşalttı ve dosyalar okunamaz oldu.

| Grup | Geçen adımlar | Durum |
|---|---|---|
| SR-GNN | duman (K27, Hücre 2b: aynı, 0), ayar, oturum sınırı, devam, dogrula | `ana`'dan önce disk korumasıyla durdu |
| Two-Tower | duman (K27, Hücre 2b: aynı, 0), ayar, oturum sınırı, devam | `dogrula` sırasında durduruldu |
| CPU: FunkSVD, ItemKNN | — | repo dosyaları okunamadı |
| olcum | — | başlamadı |
| HM_Aciklama | anket | sadakat adımı disk korumasıyla durdu |
| HM_Tablolar | — | bütün modeller bitince koşulur |

Kalan gruplar diski yeterli (en az 15 GB boş) başka bir bilgisayarda, aynı commit'ten koşulur. Talimat:
`kaggle_notebooklari/KILAVUZ.md` değil, bu belgenin son bölümü.

## Bu turdan sonra eklenen

- Hücre 2b'ye `AYNI_SEED_SARTI` bayrağı (SASRec, BERT4Rec, SR-GNN, Two-Tower, MLP-dikkat'te `True`). GPU'da fark
  çıkarsa v1.8 madde 12'nin devam kuralıyla `False` yapılır; model kodu ve sha256 değişmez. Turun geçen gruplarındaki
  davranış bayrağın varsayılanıyla aynıdır.
- 2019 test haftası gizli: smoke müşterileri hm-v1'in alt kümesi, smoke-2019 da gerçek 2019 test haftasıdır.
  Smoke turu kod doğrulaması için smoke-2019 test penceresinde 2 epoch'luk koşular yaptı; sayılar okunmadı ve silindi. Betik artık 2019 test
  oturumlarının (CPU dahil) ve `tablolar_2019`'un stdout'unu yazmaz; `tablolar_2019`'un çıktı dosyaları yalnızca var
  olduğu denetlenip açılmadan silinir. Bu düzeltmeden önce `tablolar` grubu başlatılmaz.

## Windows turu (18 Aralık 2026): bütün gruplar tamamlandı

Tur aynı koddan, baştan sona ikinci bir bilgisayarda koşuldu. Mac'te tamamlanmayan gruplar (SR-GNN, Two-Tower,
FunkSVD, ItemKNN, olcum, HM_Aciklama, HM_Tablolar) dahil **bütün gruplar geçti**. Sayılar yine yorumlanmaz.

**Ortam:** Windows 11, i7-12700H (14 çekirdek), 16 GB RAM, CPU; Python 3.14.3; torch 2.14.1+cpu, polars 2.2.0,
optuna 5.1.0, implicit 0.7.3, scipy 1.18.1, numpy 2.5.4. Kod: `3aaecab` ve aşağıdaki düzeltmeler (`4914558`,
`520618a`, `65ee935`). Üç zincir paralel koşuldu (03:13–12:24), ardından `aciklama` ve `tablolar`.

| Grup | Bütün adımlar | K27 | Hücre 2b (CPU) | Sabit epoch (smoke) | Notlar |
|---|---|---|---|---|---|
| LightGCN-dikkat | geçti | geçti | kayıplar aynı, skor farkı 0 | 2 | graf adımı ve K33 dalı geçti |
| GraphSAGE-dikkat | geçti | geçti | aynı, 0 | 1 | |
| MLP-dikkat | geçti | geçti | aynı, 0 | 2 | |
| LightFM-dikkat (hibrit + id) | geçti | geçti | aynı, 0 | 2 / 2 | ikinci kip (id): ana, 2019 ve 2020 testi |
| SASRec | geçti | geçti | aynı, 0 | 1 | |
| BERT4Rec | geçti | geçti | aynı, 0 | 2 | |
| SR-GNN | geçti | geçti | aynı, 0 | 1 | |
| Two-Tower (featid + feat) | geçti | geçti | aynı, 0 | 1 / 2 | ikinci kip (feat): ana, 2019 ve 2020 testi |
| CPU: ALS, FunkSVD, ItemKNN | geçti | — | — | epoch'suz / 11 / epoch'suz | |
| olcum | geçti | — | — | — | iki baz denemesi ve rapor; ayar deneme 2'den sürdü |
| HM_Aciklama | geçti | — | — | — | anket, sadakat, demo |
| HM_Tablolar | geçti | — | — | — | 2019 çıktıları açılmadan silindi; 2020 üç dosya |

**Saf eğitim süresi (`fit_seconds`):** son sonuç klasörlerindeki 240 koşunun hepsinde yazıldı (cihaz: cpu). Val
koşularında epoch başına medyan (CPU, smoke; üç zincir aynı anda koştuğu için süreler tek başına koşudan büyüktür,
Mac sütunuyla doğrudan karşılaştırılmaz):

| Model | `fit_epoch_seconds` | duvar saati `epoch_seconds` |
|---|---:|---:|
| LightGCN-dikkat | 24,48 | 42,36 |
| GraphSAGE-dikkat | 41,71 | 79,18 |
| MLP-dikkat | 50,90 | 69,96 |
| LightFM-dikkat (hibrit) | 40,94 | 44,05 |
| SASRec | 118,31 | 120,90 |
| BERT4Rec | 118,71 | 122,05 |
| SR-GNN | 142,61 | 145,64 |
| Two-Tower (featid) | 645,72 | 652,32 |
| ALS | 1,60 | 3,12 |
| FunkSVD | 5,77 | 7,31 |
| ItemKNN | 6,61 | 8,66 |

Two-Tower diğerlerinden kat kat yavaştır (her adımda ürün kulesi 4096 negatif için yeniden hesaplanır); GPU bütçesini
en çok o kullanır. Kesin GPU süreleri Faz 2'deki `olcum`'dan gelir.

**Bulunan hatalar ve düzeltmeler** (hepsi tablolar adımında ya da tur betiğinde; model kodu ve `hm_model` sha256'ları
değişmedi):

1. *Tur betiği, Windows (`4914558`):* yol not defterine ters eğik çizgiyle yazılıyordu (`SyntaxError`), sembolik
   bağlantı izni yoktu, varsayılan kodlama UTF-8 değildi. Düzeltme: düz eğik çizgi, dizin junction'ı, UTF-8 ve LF satır
   sonu (gömülü kod dosyalarının sha256'ları Mac/Kaggle'dakiyle aynı kalır; LightGCN'de doğrulandı).
2. *Tur betiği (`520618a`):* iki satıra yayılan `MODELLER` listesinin yalnızca ilk satırı değiştiriliyordu
   (`IndentationError`, hiçbir satır koşmadı). Artık liste bütün değişir; koşmadan önce defter `ast.parse` ile
   ayrıştırılır ve her ayar satırının tam bir kez değiştiği denetlenir. Başka defterde çok satırlı ayar yok.
3. *Tur betiği (`520618a`):* tur şablonu grup başına değiştirdiği (`kg_<grup>/` yolu, `MAX_EPOCHS = 2`) için
   `T.kod_tutarliligi` beş şablon sha'sı görüp DUR verdi. Artık her koşu, depodaki koddan hesaplanan kendi grubunun
   izinli sha'sıyla (şablon ve model dosyası) koşu başına eşleşmeli; ancak o zaman bu satır yalnızca turun çalışma
   kopyasında atlanır. Depodaki defter değişmez; Kaggle'da denetim aynen çalışır.
4. *HM_Tablolar (`65ee935`, gerçek hata):* `kosular_*.csv` yazılırken liste sütunları (`seedler`, `epoch`, `gpu`)
   metne çevrilemiyordu; Faz 5'te de çökerdi. Listeler `"42,43,44"` metnine çevrilir (polars sürümünden bağımsız).
5. *Tur betiği (`520618a`):* ikinci kipin 2020 testi koşulmuyordu (2020 tablosu onu ister); eklendi. Gizli (2019)
   oturum hata verirse çıktısı diskte kalıyordu: artık hata, DUR ya da Ctrl-C'de açılmadan silinir, yarıda kalanlar
   tur başında temizlenir, stderr'de skor satırı varsa DUR. Bu düzeltmeden önceki bir hatada kalan iki 2019 CSV'si
   açılmadan elle silindi.

**Gizlilik:** 2019 test oturumlarının ve `tablolar_2019`'un çıktısı okunmadı; bütün loglarda `ndcg`/`recall` sayımı 0.
Mac turunun 2019 sayıları okunmadan silindi (yukarıda). Bu turun smoke-2019 test sonuç dosyaları (13 model/kip × 3
seed) ise bu bilgisayarda repo dışında (`~/hm_dogrula`) açılmadan duruyor; `tablolar_2019`'un iki ara çıktısı ve üç
son çıktısı açılmadan silindi.

**Yapılanlar ve yapılmayanlar (bu tur):**

- Yapıldı: bütün grupların bütün adımları; K27 ve Hücre 2b (CPU) her modelde; olcum; HM_Aciklama'nın üç adımı;
  HM_Tablolar 2019 (gizli) ve 2020; 259 birim testi.
- İki ikinci kip 2020 testi (LightFM id, Two-Tower feat) tur betiğine eklenmeden önce koşuldu; aynı oturum tanımıyla,
  turun `oturum()` fonksiyonu çağrılarak ayrı bir betikle çalıştırıldı. Düzeltilmiş betik bunları kendisi koşar.
- 2020 tablosunun çıktısı ekrana yazıldı ve görüldü (smoke, 2 epoch; yorumlanmaz).
- Yapılmadı: GPU'da hiçbir koşu (Hücre 2b'nin GPU eşitliği Kaggle'da Faz 2'de ölçülür); `olcum`'un GPU süreleri;
  `HM_Tablolar`'ı sentetik veriyle baştan sona koşan bir birim testi (önerildi, GPU smoke'tan sonraya kaldı); Kaggle'ın
  polars sürümüyle deneme (`tablolar.py`'nin polars çağrıları Faz 5'te Kaggle'da ilk kez görülecek).

**Birim testleri:** 259 test geçti (Windows, 1 sa 10 dk).

**Kaggle notu:** Kaggle'da bu gizleme yoktur. GPU smoke'ta model defterlerinin `test_2019` adımı ve `HM_Tablolar`
smoke-2019 paketinde koşturulmaz; tablolar yalnızca 2020 penceresinde. Gerçek `hm-v1-2019` testi Faz 4'e aittir.

## Turu başka bilgisayarda sürdürmek

Gerekenler: Python 3.12+ ve `pip install -r requirements-stage1.txt -r requirements-model.txt`; en az 15 GB boş disk;
repo iCloud ya da OneDrive gibi eşitlenen bir klasörde olmamalı.

1. Repo: `git clone https://github.com/tunaycakicit/graphrec.git && cd graphrec && git checkout main`.
2. Paketler: `hm-v1-smoke` ve `hm-v1-smoke-2019` `~/hm_data/packages/` altına (ekipten gelen
   `hm-smoke-paketleri.zip`). Her paketin `SHA256SUMS`'u doğrulanır: paket klasöründe `shasum -a 256 -c SHA256SUMS`.
3. `articles.csv`: `~/hm_data/raw/data/raw/articles.csv` (HF `einrafh/hnm-fashion-recommendations-data`,
   revision `acde210b0090be673abdba5f989c48925c856f78`, dosya `data/raw/articles.csv`).
4. Testler: `python3 -m pytest unit_tests/` (hepsi geçmeli).
5. Gruplar (repo kökünden; üç terminalde paralel olabilir):
   - `python3 araclar/dogrula_tur.py lightgcn` → `graphsage` → `mlp`
   - `python3 araclar/dogrula_tur.py lightfm` → `twotower` → `olcum`
   - `python3 araclar/dogrula_tur.py SASRec` → `BERT4Rec` → `SRGNN` → `cpu`
   - bunlar bitince `aciklama`, en son `tablolar`.
   Her grup sonunda `[Grup] TAMAM` yazar; her oturumun logu `~/hm_dogrula/<oturum>.log`.
   Windows'ta (Git Bash): `PYTHONUTF8=1 py araclar/dogrula_tur.py <grup>`; Geliştirici Modu gerekmez.
6. Sonuçlar bu belgeye aynı tablo biçiminde eklenir.
