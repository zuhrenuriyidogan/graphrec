# Faz 1 duman (smoke) doğrulama turu (v1.8, 18 Aralık 2026)

Bu belge, Kaggle not defterlerinin bütün adımlarının yerelde, smoke paketlerinde çalıştırıldığı turun kaydıdır.
Amaç kodun uçtan uca çalıştığını görmektir; **sayılar yorumlanmaz** (MAX_EPOCHS 2, smoke örneklemi, CPU).
Betik: `araclar/dogrula_tur.py`. Her adım ayrı bir "oturum"dur ve önceki adımın çıktısı Kaggle'daki gibi Input olarak
eklenir.

Tur aynı gün iki ortamda koşuldu:

1. **Mac turu:** disk dolduğu için yarıda kaldı (§1).
2. **Windows turu:** başka bir bilgisayarda, yalnızca yarım kalan gruplar değil, **bütün gruplar baştan** koşuldu ve
   hepsi geçti (§2). Turun bulduğu hatalar bu turda düzeltildi (§4).

## Özet: iki ortamda grupların durumu

Her grupta adımlar: duman (K27 sorgu anı testi + Hücre 2b aynı seed) → ayar → oturum sınırı → ayar devamı →
(LightGCN: graf karşılaştırması) → dogrula → ana → sabit epoch → 2019 testi → 2020 testi.

| Grup | Mac turu | Windows turu |
|---|---|---|
| LightGCN-dikkat | geçti | geçti |
| GraphSAGE-dikkat | geçti | geçti |
| MLP-dikkat | geçti | geçti |
| LightFM-dikkat (hibrit + id) | geçti (id: ana + 2019 testi) | geçti (id: ana, 2019 ve 2020 testi) |
| SASRec | geçti | geçti |
| BERT4Rec | geçti | geçti |
| SR-GNN | `dogrula`'ya kadar geçti, disk doldu | geçti |
| Two-Tower (featid + feat) | ayar devamına kadar geçti, disk doldu | geçti (feat: ana, 2019 ve 2020 testi) |
| CPU: ALS | geçti | geçti |
| CPU: FunkSVD, ItemKNN | başlamadı (repo dosyaları okunamadı) | geçti |
| olcum | başlamadı | geçti |
| HM_Aciklama | anket geçti, sadakat disk korumasıyla durdu | geçti (anket, sadakat, demo) |
| HM_Tablolar | başlamadı | geçti (2019 gizli, 2020) |
| Birim testleri | — | son kodda 265 testten 264'ü geçti (`a7949d4`, 1 sa 13 dk); kalan ItemKNN testinin kendi hatası düzeltildi, dosyası 15/15 (§4 madde 6) |

## 1. Mac turu

**Ortam:** macOS, CPU, Python 3.13.5; torch 2.15.0, polars 2.1.0, optuna 5.1.0, implicit 0.7.3, scipy 1.18.1,
numpy 2.3.3. Kod: v1.8, 18 Aralık ekleri dahil (K33 `fit_seconds`, `warn_only`, atıf payı, kod sürümü denetimi).
Model ve şablon dosyaları `1a315e2` commit'indekiyle aynıdır (`AGENTS.md` sha256 tablosu).

### Tamamlanan gruplar

| Grup | Bütün adımlar | K27 | Hücre 2b (CPU) | Sabit epoch (smoke) | Notlar |
|---|---|---|---|---|---|
| LightGCN-dikkat | geçti | geçti | kayıplar aynı, skor farkı 0 | 2 | graf adımı geçti; K33 dalı zorlandı ve geçti |
| GraphSAGE-dikkat | geçti | geçti | aynı, 0 | 1 | |
| MLP-dikkat | geçti | geçti | aynı, 0 | 2 | |
| LightFM-dikkat (hibrit + id) | geçti | geçti | aynı, 0 | 2 / 2 | ikinci kip (id): ana + 2019 testi geçti |
| SASRec | geçti | geçti | aynı, 0 | 1 | |
| BERT4Rec | geçti | geçti | aynı, 0 | 2 | |
| CPU: ALS | geçti | — | — | epoch'suz | |

`fit_seconds` 287 koşunun hepsinde yazıldı. Test adımında (değerlendirme yok) duvar saatiyle neredeyse aynıdır;
`fit_seconds` en fazla 0,05 sn büyük çıktı. Bu yuvarlamadır (`train_seconds` 0,1, `fit_seconds` 0,01 sn'ye
yuvarlanır); hiçbir karar bu farka bağlı değildir. Süreler §3'te.

### Yarım kalan gruplar (kod hatası değil)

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

**2019 test haftası:** Mac turu kod doğrulaması için smoke-2019 test penceresinde 2 epoch'luk koşular yaptı; sayılar
okunmadı ve silindi.

## 2. Windows turu (bütün gruplar baştan)

**Ortam:** Windows 11, i7-12700H (14 çekirdek), 16 GB RAM, CPU; Python 3.14.3; torch 2.14.1+cpu, polars 2.2.0,
optuna 5.1.0, implicit 0.7.3, scipy 1.18.1, numpy 2.5.4. Kod: `3aaecab` ve §4'teki düzeltmeler (`4914558`,
`520618a`, `65ee935`); model ve şablon dosyaları Mac turundakiyle aynı. Üç zincir paralel koşuldu (03:13–12:24),
ardından `aciklama` ve `tablolar`.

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

`fit_seconds` son sonuç klasörlerindeki 240 koşunun hepsinde yazıldı (cihaz: cpu).
Loglar, koşu özetleri, 2020 tabloları ve açıklama çıktıları: `sonuclar/duman_turu_v1.8_windows/` (2019 test
sonuçları ve model ağırlıkları hariç; içerik `BENIOKU.md`'de).

**Yapılanlar ve yapılmayanlar:**

- Yapıldı: bütün grupların bütün adımları; K27 ve Hücre 2b (CPU) her modelde; olcum; HM_Aciklama'nın üç adımı;
  HM_Tablolar 2019 (gizli) ve 2020; birim testleri (§4 madde 6).
- İki ikinci kip 2020 testi (LightFM id, Two-Tower feat) tur betiğine eklenmeden önce koşuldu; aynı oturum tanımıyla,
  turun `oturum()` fonksiyonu çağrılarak ayrı bir betikle çalıştırıldı. Düzeltilmiş betik bunları kendisi koşar.
- 2020 tablosunun çıktısı ekrana yazıldı ve görüldü (smoke, 2 epoch; yorumlanmaz).
- Yapılmadı: GPU'da hiçbir koşu (Hücre 2b'nin GPU eşitliği Kaggle'da Faz 2'de ölçülür); `olcum`'un GPU süreleri;
  `HM_Tablolar`'ı sentetik veriyle baştan sona koşan bir birim testi (önerildi, GPU smoke'tan sonraya kaldı); Kaggle'ın
  polars sürümüyle deneme (`tablolar.py`'nin polars çağrıları Faz 5'te Kaggle'da ilk kez görülecek).

**2019 test haftası:** 2019 test oturumlarının ve `tablolar_2019`'un çıktısı okunmadı; bu oturumların loglarında
metrik adı sayımı (`ndcg`, `recall`, `mrr`, `hitrate`, `coverage`) 0 (val, ana ve 2020 loglarında elbette sıfırdan büyük). Bu turun smoke-2019 test sonuç dosyaları (13 model/kip × 3 seed) bu bilgisayarda repo dışında
(`~/hm_dogrula`) açılmadan duruyor; `tablolar_2019`'un iki ara çıktısı ve üç son çıktısı açılmadan silindi.

## 3. Süreler: iki ortam doğrudan karşılaştırılmaz

Val koşularında epoch başına medyan saf eğitim süresi (`fit_epoch_seconds`, sn; CPU, smoke). Parantez içinde duvar
saati (`epoch_seconds`); duvar saati epoch arası değerlendirmeyi de içerdiği için büyüktür, bu fark K33'ün
`fit_seconds`'a geçmesinin nedenidir.

| Model | Mac | Windows |
|---|---:|---:|
| LightGCN-dikkat | 13,55 (21,57) | 24,48 (42,36) |
| GraphSAGE-dikkat | 24,80 (47,66) | 41,71 (79,18) |
| MLP-dikkat | 16,53 (25,80) | 50,90 (69,96) |
| LightFM-dikkat (hibrit) | 12,40 (13,96) | 40,94 (44,05) |
| SASRec | 41,87 (47,77) | 118,31 (120,90) |
| BERT4Rec | 38,44 (40,23) | 118,71 (122,05) |
| SR-GNN | — | 142,61 (145,64) |
| Two-Tower (featid) | — | 645,72 (652,32) |
| ALS | 2,68 (3,26) | 1,60 (3,12) |
| FunkSVD | — | 5,77 (7,31) |
| ItemKNN | — | 6,61 (8,66) |

**Bu iki sütun makine hızını karşılaştırmak için kullanılmaz.** İşlemci, işletim sistemi, Python ve kütüphane
sürümleri farklıdır; Windows'ta üç zincir aynı anda koştuğu için modeller işlemciyi paylaştı ve süreler tek başına
koşudan uzun çıktı. Tablo yalnızca modellerin aynı ortamda birbirine göre ne kadar sürdüğünü gösterir: Two-Tower
ötekilerden kat kat yavaştır (her adımda ürün kulesi 4096 negatif için yeniden hesaplanır) ve GPU bütçesini en çok o
kullanır. Bütçe kararı bu sürelere değil, Faz 2'de Kaggle GPU'sunda ölçülen `olcum` sürelerine dayanır.

## 4. Turun bulduğu hatalar ve düzeltmeler

Hepsi Windows turunda bulundu ve düzeltildi; Mac turu bu adımlara ulaşmamıştı. Madde 4 gerçek kod hatası, madde 6
bir birim testinin kendi hatası, diğerleri tur betiğinde; model kodu ve model sha256'ları değişmedi.

1. *Tur betiği, Windows uyumu (`4914558`):* yol not defterine ters eğik çizgiyle yazılıyordu (`SyntaxError`),
   sembolik bağlantı izni yoktu, varsayılan kodlama UTF-8 değildi. Düzeltme: düz eğik çizgi, dizin junction'ı, UTF-8 ve
   LF satır sonu (gömülü kod dosyalarının sha256'ları Mac/Kaggle'dakiyle aynı kalır; LightGCN'de doğrulandı).
2. *Tur betiği (`520618a`):* iki satıra yayılan `MODELLER` listesinin yalnızca ilk satırı değiştiriliyordu
   (`IndentationError`, hiçbir satır koşmadı). Artık liste bütün değişir; koşmadan önce defter `ast.parse` ile
   ayrıştırılır ve her ayar satırının tam bir kez değiştiği denetlenir. Başka defterde çok satırlı ayar yok.
3. *Tur betiği (`520618a`):* tur şablonu grup başına değiştirdiği (`kg_<grup>/` yolu, `MAX_EPOCHS = 2`) için
   `T.kod_tutarliligi` beş şablon sha'sı görüp DUR verdi. Artık her koşu, depodaki koddan hesaplanan kendi grubunun
   izinli sha'sıyla (şablon ve model dosyası) koşu başına eşleşmeli; ancak o zaman bu satır yalnızca turun çalışma
   kopyasında atlanır. Depodaki defter değişmez; Kaggle'da denetim aynen çalışır.
4. *HM_Tablolar (`65ee935`, gerçek kod hatası):* `kosular_*.csv` yazılırken liste sütunları (`seedler`, `epoch`,
   `gpu`) metne çevrilemiyordu; Faz 5'te Kaggle'da da çökerdi. Listeler `"42,43,44"` metnine çevrilir (polars
   sürümünden bağımsız). Defterler yeniden üretildi.
5. *Tur betiği (`520618a`):* ikinci kipin 2020 testi koşulmuyordu (2020 tablosu onu ister); eklendi. Gizli (2019)
   oturum hata verirse çıktısı diskte kalıyordu: artık hata, DUR ya da Ctrl-C'de açılmadan silinir, yarıda kalanlar
   tur başında temizlenir. Gizli oturumun stderr'i loga ham yazılmaz: beyaz liste (bilinen zararsız uyarılar)
   dışındaki her satır DUR ve çıktının silinmesi demektir; logda yalnızca dosya/satır ve istisna türü kalır. Bu düzeltmeden önceki bir hatada kalan iki 2019 CSV'si
   açılmadan elle silindi.
6. *Birim testi (`3e24c20`):* `test_itemknn_skor_gecmis_agirlikli_toplam` beklenen skoru hesaplarken ItemKNN'in
   105.542 × 105.542'lik seyrek benzerlik matrisini bütünüyle yoğunlaştırıyordu (41,5 GiB); bellek yetmeyince
   `MemoryError` verdi (ilk turda geçmişti, makinenin o anki belleğine bağlı). Artık yalnızca seçilen 500 sütun
   yoğunlaştırılır; karşılaştırılan sayılar aynıdır. Model kodu (`itemknn.py`) matrisi yoğunlaştırmaz.
   Son kod (`a7949d4`) üzerinde tam test turu: 265 testten 264'ü geçti, yalnızca bu test kaldı; düzeltmeden sonra
   `test_klasik_modeller.py` 15/15 geçti. Tek bir turda 265/265 koşulmadı.

## 5. Turdan sonra eklenen

- `tablolar.kod_tutarliligi` (`a7949d4`) artık şunlarda da DUR verir: hiç koşu yoksa, koşusu olmayan model varsa,
  bir koşuda `code`, `template_sha256` ya da `model_sha256` alanı eksikse. HM_Tablolar bu kodla yeniden koşuldu:
  tur kod denetimi 150 koşuda geçti; `tablolar_2019` hatasız, üç çıktısı açılmadan silindi (logda metrik adı
  sayımı 0); `tablolar_2020` üç dosya.
- `.gitattributes` (`c1b2a2c`): `*.py`, `*.ipynb`, `*.md`, `*.json` LF; CPU turunun Windows'ta CRLF yazdığı 45
  params JSON'u LF'ye çevrildi (yalnızca satır sonu).
- Bu durum `faz2-baslangic` etiketiyle işaretlendi (`3e24c20`, GitHub'da). 21 Aralık: S2 birleştikten sonraki kod
  `faz2-s2` (`8407eae`); Kaggle not defterleri bu etiketten alınır.
- Hücre 2b'ye `AYNI_SEED_SARTI` bayrağı (SASRec, BERT4Rec, SR-GNN, Two-Tower, MLP-dikkat'te `True`). GPU'da fark
  çıkarsa v1.8 madde 12'nin devam kuralıyla `False` yapılır; model kodu ve sha256 değişmez. Turun geçen gruplarındaki
  davranış bayrağın varsayılanıyla aynıdır.
- 2019 test haftası gizli: smoke müşterileri hm-v1'in alt kümesi, smoke-2019 da gerçek 2019 test haftasıdır. Betik
  2019 test oturumlarının (CPU dahil) ve `tablolar_2019`'un stdout'unu yazmaz; `tablolar_2019`'un çıktı dosyaları
  yalnızca var olduğu denetlenip açılmadan silinir.
- **Kaggle notu:** Kaggle'da bu gizleme yoktur. GPU smoke'ta model defterlerinin `test_2019` adımı ve `HM_Tablolar`
  smoke-2019 paketinde koşturulmaz; tablolar yalnızca 2020 penceresinde. Gerçek `hm-v1-2019` testi Faz 4'e aittir
  (`kaggle_notebooklari/KILAVUZ.md`).

## 6. Turu başka bilgisayarda koşmak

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
6. Sonuçlar bu belgeye yeni bir ortam bölümü olarak eklenir.
