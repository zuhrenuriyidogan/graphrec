# Kaggle kılavuzu (kural belgesi v1.8)

Bu klasördeki `.ipynb` dosyaları Kaggle'a yüklenecek not defterleridir. Başka hiçbir dosya Kaggle'a yapıştırılmaz.
Not defterleri `kaggle_pasteable/uret_model_defterleri.py` ile üretilir; elle değiştirilmez.

**21 Aralık (S2, `main`'e birleştirildi):** LightFM-dikkat (id kipi), LightGCN-dikkat, SASRec, BERT4Rec ve SR-GNN
yeni ürünleri (cold) S2 ile puanlıyor. Bütün not defterleri yeniden içe aktarılır ve duman testi yeniden koşulur. Ayar
satırları ve adımlar değişmedi.

> **26 Aralık 2026:** testler tamam; hiçbir test yeniden koşulmaz. Aşağısı koşuların nasıl yapıldığının kaydıdır. Güncel sonuçlar: `sonuclar/README.md`.

## Şimdi ne yapılacak (23 Aralık)

`git pull` yaptıktan sonra önce bu bölümü oku.

**Herkes aynı sırayla gider:** `olcum` → `ayar` → (`graf`, yalnız LightGCN) → `dogrula` → `ana` →
**karışım (`HM_Karisim`, yeni)** → seçim dosyalarını gönder ve commit edilmesini bekle → testler (planlanan 26 Aralık; hazır olan model 24 Aralık'tan itibaren).

Süren koşular geçerli: karışım eğitim kodunu ve model not defterlerini değiştirmedi.

| Kim | Model | Nerede | Sırada |
|---|---|---|---|
| Öykü | GraphSAGE-dikkat | ekip sunucusu (§20) | `ana` + karışım tamam, seçim `config/`'te; kalan: test |
| Öykü | LightGCN-dikkat | Kaggle A (§20 eki) | `graf` → `dogrula` → `ana` → `HM_Karisim` |
| Öykü | Two-Tower (ek; `featid`, sonra `feat`) | Kaggle A | LightGCN'den sonra; `ana` → `HM_Karisim` (`feat` için `KIP = "feat"`) |
| Öykü | ALS, FunkSVD | yerel | `ana` + karışım tamam, seçimler `config/`'te; kalan: test |
| Zührenur | SR-GNN | Kaggle | `ana` + karışım tamam (`sabit_epoch = 8`), seçim `config/`'te; kalan: test |
| Tunay | LightFM-dikkat (`hibrit`, sonra `id`), ek: BERT4Rec | Kaggle | LightFM hibrit ve id: `ana`, karışım, `test_2019`, 2020 `test` ve karışım testleri tamam (25 Aralık; `sabit_epoch` 15 / 19). LightFM bitti. BERT4Rec bırakıldı (§17, 23 Aralık) |
| Aysu | MLP-dikkat, ek: SASRec | Kaggle | MLP `ana` tamam (`sabit_epoch = 2`): `HM_Karisim` koşuyor |

Bir modelin `sabit_epoch` sayısı ve karışım seçim dosyaları git'e girmeden o modelin testi açılmaz.
Bunlar git'e girdiyse model, diğer modelleri beklemeden 24 Aralık'tan itibaren test edilebilir (24 Aralık kararı).
`HM_Karisim`'i Kaggle'da ilk Aysu (MLP-dikkat) koşar; sonucu haber verene kadar not defteri sınanmamış sayılır.

### Karışım nedir

Eğitimden sonra model skoruna iki bilgi eklenir: son 14 günün satışı ve müşterinin daha önce aldığı ürünler
(`DEGISIKLIKLER_v1.8.md` §21). Yeniden eğitim yoktur, GPU gerekmez. Orijinal sonuçlar raporda aynen kalır; karışım
ayrı tabloda "keşif" olarak verilir.

### 1. Val adımı (`ana` bittikten sonra, model başına bir kez)

1. Kaggle → yeni not defteri → **File → Import Notebook** → `kaggle_notebooklari/HM_Karisim.ipynb` (`main`).
2. **Add Input:** `hm-v1-ana` paketi ve modelin `ana` not defterinin son çıktısı. Not defteri `tuning/{model}_optuna.csv`
   bulamazsa `ayar`/`dogrula` çıktısını da ekle.
3. Yalnız `MODEL` satırını yaz: `als`, `funksvd`, `mlp_dikkat`, `lightfm_dikkat`, `lightgcn_dikkat`,
   `graphsage_dikkat`, `two_tower`, `sasrec`, `bert4rec`, `srgnn`. LightFM'in `id` kipi için ayrıca `KIP = "id"`.
4. **Accelerator: None** → **Save Version → Save & Run All**.
5. Output'tan şunları gönder: `config/karisim_secim_{model}.json`, `config/karisim_secim_modelsiz.json`,
   `karisim_ozet.csv`, `karisim_tablo.csv` ve logdaki `sha256` satırları.

`DUR` çıkarsa kodu değiştirme; ekran görüntüsünü gönder. Bu not defteri Kaggle'da henüz koşulmadı; ilk koşan ekibe
sonucu haber versin.

Sunucu ve yerel modeller için aynı adım (repo kökünden; `--girdi` o modelin sonuç klasörü):

```bash
python3 -m hm_model.karisim_defter --model <m> --girdi <sonuc_klasoru> --paket hm-v1 \
    --paketler ~/hm_data/packages --cikti ~/hm_data/karisim_<m>
```

### 2. Seçim dosyalarını commit etmek (testten ÖNCE)

İki JSON'u `sabit_epoch` gibi Talha'ya gönder; `config/` altına commit edilir ve sha256 değerleri not edilir.
Dosyayı açıp kaydetme ya da yeniden biçimlendirme: sha256 değişir. `karisim_secim_modelsiz.json` herkeste aynı
çıkmalı; farklı çıkarsa durup ekibe haber ver. Testten sonra bu dosyalar değiştirilmez.

### 3. Test günü (planlanan 26 Aralık; hazır olan model 24 Aralık'tan itibaren)

1. Önce model not defterinde `OPTUNA_ADIM = "test_2019"` (aşağıda madde 7), her zamanki gibi.
2. Sonra `HM_Karisim`'de: `TEST_PAKET = "hm-v1-2019"`, `TEST_ONAY = True`, `SECIM_SHA256` ve `MODELSIZ_SHA256` = commit
   edilen dosyaların sha256'sı. **Add Input:** `hm-v1-2019-paket`, modelin test çıktısı ve 1. adımın `HM_Karisim`
   çıktısı (seçim dosyaları oradan okunur).
3. Test bir kez koşulur. 2020 testi yapılırsa aynı işlem `TEST_PAKET = "hm-v1-ana"` ile.

**Sunucu ve yerel modeller (GraphSAGE, ALS, FunkSVD):** önce model testi (`optuna_ayar test`), sonra repo
kökünden:

```bash
python3 -m hm_model.karisim_defter --model <m> --girdi <sonuc_klasoru> --paket hm-v1 \
    --paketler ~/hm_data/packages --cikti ~/hm_data/karisim_<m> \
    --test-paket hm-v1-2019 --test-onay --secim-sha256 <A> --modelsiz-sha256 <B>
```

- `<A>` = `karisim_secim_{model}.json`, `<B>` = `karisim_secim_modelsiz.json` sha256'sı (commit edilenler).
- `--cikti` val koşusuyla **aynı** klasör olmalı. "Test bir kez" kilidi önceki test sonucunu yalnız `--cikti` ve `--girdi`
  altında arar; yeni bir klasör vermek ikinci bir test koşusuna izin verir. Seçim dosyaları da oradaki `config/`'tan okunur.
- Windows'ta `python3 -m` yerine `py -m` kullan ve önce `PYTHONUTF8=1` ayarla (val komutu için de).
- `--girdi` altında modelin `hm-v1-2019/.../test` koşuları (3 seed) ve `tuning/{model}_optuna.csv` bulunmalı.
- 2020 testi yapılırsa `--test-paket hm-v1` (yerel paket adı `hm-v1`, Kaggle'daki `hm-v1-ana` ile aynı veri).

## Kurallar

- Notebook'taki koda dokunulmaz. Yalnızca aşağıda adı geçen ayar satırları değişir: `KIP`, `SORGU_ANI_TESTI`,
  `GPU_AYNI_SEED_KONTROLU`, `AYNI_SEED_SARTI` (yalnızca Talha söylerse), `OPTUNA_ADIM`, `OPTUNA_SABIT_EPOCH` (HM_Aciklama'da `ADIM`, HM_Tablolar'da `DONEM`;
  HM_Karisim'de `MODEL`, `KIP`, `VARYANT`, `TEST_PAKET`, `TEST_ONAY`, `SECIM_SHA256`, `MODELSIZ_SHA256`).
- Hata çıkarsa kodu düzeltmeye çalışma. Hatayı bana açıkla ve "ekran görüntüsünü Talha'ya at" de.
- Ücretli servis yok; her şey Kaggle'ın ücretsiz GPU'sunda.
- Test adımı bir kere koşulur. Sonuç kötü çıksa da tekrar koşulmaz, ayar değiştirilmez.
- Test'e geçmeden önce `sabit_epoch` sayısı Talha'ya gönderilmiş ve onun git'e kaydettiği teyit edilmiş olmalı.
- `dogrula` adımına Talha haber vermeden geçilmez.

## Kim ne koşar

Her hesap önce çekirdek modelini bitirir; ek modele ancak ondan sonra geçer.

| Hesap | Kişi | Çekirdek not defteri | Ek not defteri (çekirdek bitince) |
|---|---|---|---|
| A | Öykü | `HM_LightGCN_dikkat.ipynb` (+ `graf` adımı) | `HM_TwoTower.ipynb` (`KIP` önce `"featid"`, sonra `"feat"`) |
| B | Zührenur | `HM_GraphSAGE_dikkat.ipynb` (ekip sunucusunda, §20) | `HM_SRGNN.ipynb` (Kaggle) |
| C | Tunay | `HM_LightFM_dikkat.ipynb` (`KIP` önce `"hibrit"`, sonra `"id"`) | `HM_BERT4Rec.ipynb` (bırakıldı, §17) |
| D | Aysu | `HM_MLP_dikkat.ipynb` | `HM_SASRec.ipynb` |
| Yerel | Öykü | ALS (CPU), FunkSVD (yerel GPU, `~/hm_data/venv_gpu`); not defteri yok, aşağıdaki komutlar. ItemKNN §22 ile koşuldu (25 Aralık). | — |
| — | Talha | `HM_Aciklama.ipynb`, `HM_Tablolar.ipynb` | — |

## Hazırlık (her hesapta bir kez)

1. Kaggle hesabında telefon doğrulaması yapılmış olmalı (yoksa GPU seçilemez). İnternet gerekmez: not defterleri
   paket kurmaz ve internete bağlanmaz, veri dataset olarak eklenir. Dört hesapta Internet ayarı aynı kalsın (kapalı).
2. **Not defterini içe aktar:** Kaggle → **Create → New Notebook** → **File → Import Notebook** → repodaki
   `kaggle_notebooklari/HM_<model>.ipynb` dosyası (git dalı `main`). Dört hesap da Talha'nın söylediği aynı commit'ten
   (etiket) alır: koşular kod sürümünü kaydeder ve HM_Tablolar farklı sürümden gelen koşuda DUR der.
3. Sağdaki **Settings** panelinde: **Accelerator = GPU**. Dört hesap da aynı GPU tipini seçer ve sonra değiştirmez
   (her koşu GPU adını kaydeder; farklı GPU'lar tabloda uyarı olarak görünür).
4. **Paketleri ekle:** sağdaki **Input → Add Input → Datasets**, arama kutusuna `zhrenurydoan` yaz ve dördünü de ekle.
   Not defteri paketi adıyla bulur; dördü de her zaman ekli kalabilir, hangisinin kullanılacağını adım seçer.
   2019 paketinin dataset adı `hm-v1-2019-paket`, içindeki paket klasörü `hm-v1-2019`: not defteri ve komutlar
   paketi bu klasör adıyla (`hm-v1-2019`) arar.

| Dataset | Ne için |
|---|---|
| [hm-v1-smoke](https://www.kaggle.com/datasets/zhrenurydoan/hm-v1-smoke) | duman testi |
| [hm-v1-tune](https://www.kaggle.com/datasets/zhrenurydoan/hm-v1-tune) | `olcum`, `ayar`, `graf` |
| [hm-v1-ana](https://www.kaggle.com/datasets/zhrenurydoan/hm-v1-ana) | `olcum`, `dogrula`, `ana`, 2020 `test` |
| [hm-v1-2019-paket](https://www.kaggle.com/datasets/zhrenurydoan/hm-v1-2019-paket) | `olcum`, `test_2019` (birincil test) |

> **2019 test haftası uyarısı.** Smoke-2019 paketi (`hm-v1-smoke-2019`, ekipte zip olarak dolaşır) gerçek 2019 test
> haftasını içerir: smoke müşterileri hm-v1'in alt kümesidir. Yerel smoke turu bu paketteki çıktıları gizler; **Kaggle'da
> gizleme yoktur.** Bu yüzden smoke-2019 Kaggle'a yüklenmez ve hiçbir not defterinin `test_2019` adımı ya da
> `HM_Tablolar` (`DONEM = "2019"`) o pakette koşturulmaz; HM_Tablolar skorları kendisi basar. Gerçek `hm-v1-2019` ile
> test Faz 4'e aittir ve yalnızca v1.8'de ön kayıtlı sırayla (sabit epoch commit edildikten sonra) yapılır.

## Ortak şartlar (dört hesap da aynı)

Modeller farklı hesaplarda Kaggle'ın sunucularında koşar. İstisnalar: GraphSAGE-dikkat ekip sunucusunda (RTX 2080 Ti,
`DEGISIKLIKLER_v1.8.md` §20; LightGCN-dikkat §20 ekiyle Kaggle'da), ALS yerel CPU'da, FunkSVD yerel GPU'da (§16) koşar. Bir modelin bütün adımları aynı
cihazdadır; başka cihazın `olcum` çıktısı Input olarak eklenmez. **GraphSAGE-dikkat Kaggle'da `ayar` edilmez.**
Aynı kod, aynı GPU tipi ve aynı ortamla aynı seed aynı sonucu verir. Bunun için:

| # | Şart | Nasıl |
|---|---|---|
| 1 | Aynı kod | Not defteri `faz2-s2` etiketinden (`main`, `8407eae`) alınır; eski `faz2-baslangic` artık kullanılmaz (S2'siz kod). `faz2-baslangic`'ten alınmış not defteriyle yapılan duman testi `faz2-s2` not defteriyle tekrarlanır. **İstisna (§15, 21 Aralık):** LightGCN-dikkat (A) ve GraphSAGE-dikkat (B) not defterleri §15 düzeltmesi `main`'e birleştikten sonraki sürümden alınır; bu iki modelin duman testi ve `olcum`'u yeni oturumda, eski çıktı Input olarak eklenmeden tekrarlanır. Öbür not defterleri değişmedi. Sonraki sürümü yalnızca Talha söyleyince al. HM_Tablolar farklı kod sürümünden gelen koşuda DUR der. |
| 2 | Aynı GPU tipi | Settings → Accelerator'da dört hesap da **GPU T4 x2** seçer ve proje boyunca değiştirmez (kod tek GPU kullanır). Her koşu GPU adını kaydeder. |
| 3 | Aynı Kaggle ortamı | Not defterleri aynı gün oluşturulur ve Settings → Environment'ta ortam sabitlenir ("pin to original environment"). Not defterleri pip ile hiçbir şey kurmaz: torch, optuna, polars, numpy, scipy Kaggle'ın hazır ortamından gelir, ortam sabitlenince hepsi sabitlenir. Kaggle ortamı günceller; torch sürümü değişirse sayılar değişebilir. Her koşu kütüphane sürümlerini kaydeder; `olcum` sonrası dört hesap karşılaştırılır. |
| 4 | Aynı veri | Dört dataset (aşağıda) Add Input ile eklenir; not defteri puanlayıcının sha256'sını denetler (K18). |
| 5 | Aynı deneme sayısı ve seed | Kodda sabit; elle değiştirilmez. |
| 6 | Bir model, bir hesap | Bir modelin bütün adımları aynı hesapta, aynı not defterinde koşulur. Aynı not defterinin iki oturumu aynı anda açılmaz. |
| 7 | Paylaşım | Not defteri Talha ile paylaşılır (Share → Add collaborators). |

**GPU bütçesi:** Her hesabın Kaggle'da haftalık ücretsiz GPU kotası vardır (Kaggle hesap ayarlarında görünür). Her
hesap iki model koşar; bir modelin işi ≈ N deneme + 6 `dogrula` + `ana` (9 koşu) + testler. `olcum` bir koşunun
süresini ölçer; deneme sayısı N (20, 12 ya da 8) en kısıtlı hesaba göre, bütün modellere eşit seçilir (v1.8 madde 6).

## Her adım nasıl koşulur

1. Hücre 1'in en üstündeki `OPTUNA_ADIM` (ve gerekiyorsa `KIP`, `OPTUNA_SABIT_EPOCH`) satırını değiştir.
2. **Önceki çıktıyı ekle** (ilk adım hariç): **Add Input → Your Work → Notebooks** → bu not defterinin kendisi.
   Yalnızca en son sürümün çıktısı yeter. Not defteri onu `/kaggle/working/results` altına kopyalar ve kaldığı yerden
   sürer.
3. Sağ üstte **Save Version → Save & Run All (Commit)**. Oturum 12 saate kadar sürer; tarayıcıyı kapatabilirsin.
4. Bitince sürümün **Output** sekmesindeki son satırların ekran görüntüsünü Talha'ya at.

## Adımlar (sırayla, her biri ayrı Save & Run All)

1. **Duman testi:** `OPTUNA_ADIM = None`.
   - İlk sefer `SORGU_ANI_TESTI = True`.
   - GPU açıkken bir kez `GPU_AYNI_SEED_KONTROLU = True` (varsayılanı `False`; açılmazsa bu kontrol hiç koşmaz): çıktıdaki "kayıplar aynı=..." ve "skor en büyük fark=..."
     satırını Talha'ya at. Aynı satırda `cihaz=cuda` yazmalı; `cihaz=cpu` ise GPU atanmamıştır: durdur ve Accelerator'ı
     kontrol et. Hücre 2b "DUR: aynı seed GPU koşuları farklı" derse ekran görüntüsünü Talha'ya at; o model için
     `AYNI_SEED_SARTI = False` yapılması gerekip gerekmediğini Talha söyler (v1.8 madde 12).
   - Bitince ikisini `False`'a geri al.
2. **`OPTUNA_ADIM = "olcum"`** (Faz 2): baz ayarla iki koşu ve GPU saati raporu ("FAZ 2 ÖLÇÜM ..." satırı).
   Raporu Talha'ya at. Bütçe kararı (deneme sayısı N) bütün hesaplardan sonra verilir ve git'e kaydedilir. Talha
   yeni not defteri sürümünü verir; **o "ayar başlayabilir" demeden 3. adıma geçilmez.**
   **Karar verildi (22 Aralık 2026; `DEGISIKLIKLER_v1.8.md` §17): N = 8**, cv1/cv2 yalnızca seed 42 (`ana` 5 koşu). Ek
   modeller kendi hesabının çekirdek `ana`'sından sonra, 26 Aralık'ta yenilenen kotayla koşulur. Not defterini bu karardan
   sonraki `main`'den yeniden içe aktar; model kodu değişmedi, duman testi ve `olcum` tekrarlanmaz.
3. **`OPTUNA_ADIM = "ayar"`**: Optuna denemeleri. `olcum` çıktısı Input olarak ekli; deneme 2'den sürer.
   - "OTURUM SINIRI" yazarsa aynı adımı tekrar commit et (önceki sürümün çıktısı Input'ta); kaldığı yerden sürer.
   - Hata veren deneme kaydedilir ve atlanır; 3 ardışık hatada not defteri DUR der: Talha'ya haber ver.
4. **`OPTUNA_ADIM = "graf"`**: yalnızca A hesabı, LightGCN. Zamansal ve standart graf, 6 koşu.
5. **`OPTUNA_ADIM = "dogrula"`**: Talha'ya haber vermeden geçilmez.
6. **`OPTUNA_ADIM = "ana"`**: val, cv1, cv2. Bitince çıktıda "sabit_epoch = <sayı>" yazar; bu sayıyı Talha'ya
   gönder.
**Karışım (`HM_Karisim`):** `ana` bitince, testten ÖNCE. Ayrı not defteri, GPU gerekmez; adımlar yukarıda
"Şimdi ne yapılacak" bölümünde. Seçim dosyaları commit edilmeden 7. adıma geçilmez.

7. **`OPTUNA_ADIM = "test_2019"`** (birincil test; test bitince `HM_Karisim`'in test adımı):
   - `OPTUNA_SABIT_EPOCH = <Talha'nın git'e kaydettiği sayı>`.
   - Bir kez koşulur.
8. **`OPTUNA_ADIM = "test"`** (2020, ikincil): aynı sabit epoch ile; zaman kalırsa ve Talha derse.

**Kipli modeller (LightFM: `"hibrit"` → `"id"`; Two-Tower: `"featid"` → `"feat"`):** 1–6 arası adımlar ilk kiple
koşulur. Sonra `KIP` ikinci kipe çevrilir ve yalnızca `ana`, `test_2019` (ve gerekirse `test`) koşulur. İkinci kip
ayar koşmaz, ilk kipin seçtiği ayarı kullanır. Sabit epoch her kip için ayrıdır; ikisini de Talha'ya gönder.

Not defteri kendisi şunları denetler ve tutmazsa DUR der:
- girdi olarak eklenen eski çıktı istenen koşuyla aynı mı;
- `ana` bitti mi;
- sabit epoch doğru mu;
- aynı test daha önce başka bir ayarla koşuldu mu.

DUR görünce ekran görüntüsünü Talha'ya at.

**Not defterinin sürümü:** Yeni sürümü yalnızca Talha söylerse al (yeniden Import Notebook ile ya da hücreleri
değiştirerek; aynı not defterinde kalırsa önceki çıktılar Input olarak eklenebilir). Her koşu şablonun (`sablon.py`)
ve modelin sha256'sını kaydeder (model dosyası bağımlı dosyaların sha256'sını içerir). Yeni sürümde bunlardan biri
değiştiyse önceki çıktılar "şablon sha256" ya da "... sha256" DUR'u verir: bu bir hata değil, o modelin eski koşuları
geçersizdir ve Talha ne yapılacağını söyler. Yalnızca adım yönetimi (`optuna_ayar.py`, ör. bütçe kararı) değiştiyse
DUR çıkmaz, eski çıktılarla sürülür.

## Yerel: ALS (CPU), FunkSVD (yerel GPU)

Repo kökünden, paketler `~/hm_data/packages` altında (`hm-v1-tune`, `hm-v1`, `hm-v1-2019`; dördü de Kaggle
dataset'leriyle aynı, `sonuclar/OLCUM_v1.8.md`). Adım sırası ve kurallar GPU modelleriyle aynı; `ayar` de bütçe kararı
git'e kaydedilmeden başlamaz (aynı N bütün modellere uygulanır).

- **Python:** ALS sistemin Python'uyla (`py`, torch CPU). FunkSVD **yalnızca** `~/hm_data/venv_gpu/Scripts/python.exe`
  ile (torch 2.14.1+cu130, RTX 4060): bir modelin bütün adımları aynı cihazda koşar (`DEGISIKLIKLER_v1.8.md` §16).
- **Sonuç klasörü:** `--sonuclar ~/hm_data/results_v18` (eski `results_optuna` v1.7 koşularıdır, kullanılmaz).
- Windows'ta `PYTHONUTF8=1`. Koşu sürerken aynı bilgisayarda ağır iş yapılmaz (süreler bütçeye ve K33'e girer).
- ItemKNN §16'da çıkarılmıştı, §22 ile geri alındı ve koşuldu.

Her model için (`<m>` = `als`, `funksvd`) sırayla:

```bash
python3 -m hm_model.optuna_ayar ayar    --model <m>
python3 -m hm_model.optuna_ayar dogrula --model <m>      # Talha'ya haber vermeden koşulmaz
python3 -m hm_model.optuna_ayar ana     --model <m>      # funksvd: çıktıdaki sabit_epoch'u Talha'ya gönder
# birincil test, bir kez (FunkSVD epoch'lu: --sabit-epoch <Talha'nın kaydettiği sayı>; ALS ve ItemKNN istemez)
python3 -m hm_model.optuna_ayar test    --model <m> --test-onay --paket-test hm-v1-2019 [--sabit-epoch N]
```

Sonuçlar `~/hm_data/results_v18` altında. Bitince bu klasörü Kaggle'a Dataset olarak yükle (HM_Tablolar onu Input
olarak alır).

## Açıklama ve tablolar (Talha)

- **HM_Aciklama:** Input olarak `hm-v1-ana`, LightGCN (ve GraphSAGE) not defterlerinin son çıktısı ve H&M yarışma
  verisi (`articles.csv`; **Add Input → Competitions → H&M Personalized Fashion Recommendations**) eklenir. `ADIM`
  sırayla `"anket"`, `"sadakat"`, `"demo"` yapılır.
  - Anket malzemesi LightGCN'in `dogrula` (ya da `ana`'nın ilk) koşusu bitince üretilebilir.
- **HM_Tablolar:** bütün modellerin test çıktıları (her not defterinin son çıktısı ve CPU sonuç dataset'i) ve test
  paketi eklenir. Önce `DONEM = "2019"`, sonra `"2020"`.

Her oturumun sonunda çıktı not defterinin kendi sürümünde kalır. Not defterini Talha ile paylaş
(**Share → Add collaborators**), böylece çıktısını kendi not defterine Input olarak ekleyebilir.
