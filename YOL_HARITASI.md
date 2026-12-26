# Yol haritası (v1.8): Faz 1-5

Kaynak: donmuş belge v1.8 (`DEGISIKLIKLER_v1.8.md`) (Bölüm 4 aşamaları, Bölüm 5 iş bölümü, Bölüm 6 takvim). Bu dosya belgeyi
değiştirmez; her aşamada **ne yapılır, hangi kodla, ne zaman bitti sayılır** ve **ortak aracın durumu** yazar.
Kural çelişirse belge geçerlidir.

**23 Aralık:** sıra `ana` → karışım (`HM_Karisim`, §21) → seçim dosyaları commit → testler (planlanan 26 Aralık; hazır olan model 24 Aralık'tan itibaren). Kimin ne yapacağı ve adım adım anlatım: `kaggle_notebooklari/KILAVUZ.md`, "Şimdi ne yapılacak". MLP-dikkat `ana` bitti (`sabit_epoch = 2`); SR-GNN `ayar` bitti. `HM_Karisim` Kaggle'da henüz koşulmadı.

**25 Aralık (C hesabı):** LightFM-dikkat hibrit ve id birincil testi (`test_2019`, `hm-v1-2019`) ve iki kipin karışım testi bitti; sonuçlar `sonuclar/lightfm_dikkat_v1.8/` (T1 next_distinct NDCG@10, 3 seed ortalaması: hibrit 0,01671, karışımlı 0,02265; id 0,01415, karışımlı 0,01931; modelsiz 0,01617). İkincil 2020 `test` de bitti: hibrit 0,01797 (karışımlı 0,02800), id 0,01464 (karışımlı 0,02344), modelsiz 0,02058.

**23 Aralık (öğleden sonra):** sonuç dalları `main`'de (`sonuclar/{model}_v1.8/`). ALS, FunkSVD, GraphSAGE-dikkat: `ana` + karışım (val/cv) tamam; SR-GNN: `ana` + karışım tamam (`sabit_epoch = 8`); MLP-dikkat: `ana` tamam (`sabit_epoch = 2`), karışım koşuyor; LightFM-dikkat hibrit: `ana` tamam (`sabit_epoch = 15`), `id` kipinin `ana`'sı sürüyor. LightGCN, SASRec, BERT4Rec, Two-Tower için depoda yeni sonuç yok. ALS, FunkSVD, GraphSAGE-dikkat, SR-GNN ve modelsiz seçim dosyaları `config/`'te (MLP ve LightFM bekliyor); sabit epoch'lar testten önce commit edilecek. Test açılmadı.

**Değişmeyen ilke:** herkes aynı şablonla eğitir (`hm_model/sablon.py`, Kaggle'da `HM_*_kaggle.py`). Şablon
veriyi yükler, kesimi kontrol eder (K26), epoch 0 kontrolünü yapar (K25), erken durdurur (K21, K22), top-20
dosyalarını yazar (K16), tek puanlayıcıdan geçirir (K18), kayıtları tutar (K28), K27 testini çalıştırır. Model
sahibi yalnızca `ModelArayuzu`'nu yazar (`epoch_based`, `loss_type`, `initial_loss`, `n_softmax_classes`,
`fit_epoch`, `score_batch`, `get_state`, `set_state`) ve `VARYANTLAR`'ı Bölüm 3'ten alır.


## Optuna ile baştan (danışmanın isteği, AGENTS.md "Ekip kararları" madde 10)

Aşama 7'nin sabit taraması (baz + 4 varyant) yerine Optuna; Aşama 8-12 aynen. Her model için sırayla:

| Adım | Komut (`python -m hm_model.optuna_ayar ... --model <m>`; Kaggle'da Hücre 3 `OPTUNA_ADIM`) | Çıktı |
|:---|:---|:---|
| 1. Ayar | `ayar` (N deneme (bütçe kuralı: 20/12/8), `hm-v1-tune`, val, seed 42; yarıda kalırsa aynı komut kaldığı yerden sürer) | `tuning/{model}_optuna.csv` |
| 1b. Graf | `graf` (yalnızca LightGCN: zamansal/standart, baz, tune val, 3 seed) | `graf_*` koşuları |
| 2. K33 | `dogrula` (en iyi deneme eşiği aşarsa onu ve bazı `hm-v1` val'de 3 seed) | `selected` sütunu |
| 3. Aşama 8 | `ana` (seçilen ayar, val/cv1/cv2 × 42/43/44; 9 en iyi epoch ve alt medyan yazdırılır) | sabit epoch |
| 4. Kayıt | sabit epoch ve 9 değer test öncesi commit edilir (madde 8) | commit |
| 4b. Karışım (§21) | `HM_Karisim` / `python -m hm_model.karisim_defter` (`ana` sonrası, testten önce; model başına bir kez) | `config/karisim_secim_{model}.json` (testten önce commit) |
| 5. Aşama 9 | `test --test-onay --sabit-epoch N --paket-test hm-v1-2019` (birincil; Kaggle `test_2019`), sonra 2020 (`test`, ikincil); her seed bir kez | test sonuçları |
| 6. Açıklama | `HM_Aciklama`: `anket` (LightGCN val seed 42 biter bitmez), `sadakat`, `demo` | anket/, sadakat/, demo_verisi.json |
| 7. Tablolar | `HM_Tablolar`: `DONEM` 2019, 2020 | karşılaştırma ve ortalama tabloları |

**v1.8: bütün eski koşular geçersiz, hepsi baştan** (v1.7 Optuna belgeleri `eski_dosyalar/sonuclar/optuna_v1.7/`, 1. bulgu `eski_dosyalar/sonuclar/`).

**Sıra (önkoşullara göre):**
1. Faz 1: kod ve smoke doğrulama turu.
2. Faz 2: dört hesapta GPU deneme koşusu; bütçe kararı (`N_DENEME`, `CV_SEEDLER`, `BUTCE_KARARI`) commit edilir; karar yokken `ayar` DUR verir.
3. Faz 3: `ayar` → `dogrula` → `ana` → karışım, hesap düzeni `kaggle_notebooklari/KILAVUZ.md`'de:
   - A: LightGCN + graf, sonra Two-Tower;
   - B: GraphSAGE, sonra SR-GNN;
   - C: LightFM hibrit + id (BERT4Rec bırakıldı, §17 eki);
   - D: MLP-dikkat, sonra SASRec;
   - yerel: ALS (CPU), FunkSVD (GPU); ItemKNN §16'da çıkarılmıştı, §22 ile koşuldu.
4. Faz 4: sabit epoch ve karışım seçimleri commit; 2019 testi, sonra 2020 (planlanan 26 Aralık; hazır olan model 24 Aralık'tan itibaren).
5. Faz 5: tablolar, anket analizi, rapor.

Bütçe yetmezse ekler şu sırayla bırakılır: SR-GNN, BERT4Rec, SASRec, Two-Tower, 2020 testleri. Sunum: 28 Aralık 2026 (Pazartesi); en geç yükleme: 29 Aralık 2026 (Salı).

## Model durumu

**26 Aralık:** 2019 ve 2020 testleri ile karışım testleri ALS, FunkSVD, ItemKNN, LightFM-dikkat (iki kip), MLP-dikkat,
LightGCN-dikkat ve GraphSAGE-dikkat için tamam (`sonuclar/README.md`). SR-GNN testi koşulmadı; SASRec, Two-Tower yok;
BERT4Rec bırakıldı. Graf modelleri, açıklanabilirlik ve kullanıcı çalışması gelecek dönemin konusu.

**Karışım katmanı (§21, 23 Aralık; ekip ve danışman onayladı):** eğitimden sonra skor/σ + β·pop + γ·geçmiş (hm_model/gecmis_karisim.py, karisim_kos.py; yeniden eğitim yok, mevcut dosyalar değişmedi). β, γ hm-v1 val'de seçilir ve testlerden ÖNCE config/karisim_secim_{model}.json olarak commit edilir. Tune val, tek seed: LightFM 0,01397 → 0,02450, modelsiz kontrol 0,01881 (gerçek pakette doğrulandı; 6 test ve K27 geçti). Orijinal sonuçlar aynen raporlanır. Kaggle not defteri HM_Karisim (kaggle_pasteable/uret_karisim_defteri.py ile üretilir) ve test kilidi eklendi; gerçek Kaggle ortamında henüz koşulmadı.

| # | Model | Sahip | Koşan hesap | Kod | Kaggle not defteri | Cold desteği | Durum |
|:---|:---|:---|:---|:---|:---|:---|:---|
| 1 | ALS | Kişi 4 | yerel CPU | `hm_model/als.py` | yerel CPU (`optuna_ayar`) | S2 | `ana`, karışım, 2019 ve 2020 testleri tamam (25–26 Aralık) |
| 1b | FunkSVD (v1.8) | — | yerel GPU (§16) | `hm_model/funksvd.py` | yerel, `~/hm_data/venv_gpu` | S2 | `ana`, karışım, 2019 ve 2020 testleri tamam |
| 1c | ItemKNN (v1.8) | — | sunucu CPU (§22) | `hm_model/itemknn.py` | — | S2 | §22 ile koşuldu; `ana`, karışım, 2019 ve 2020 testleri tamam (test sonuçları görüldükten sonra eklendi) |
| 2a | LightFM-dikkat hibrit | Kişi 4 | C | `hm_model/lightfm_dikkat.py` (`kip="hibrit"`) | `kaggle_notebooklari/HM_LightFM_dikkat.ipynb` | S1 | `ayar`, `dogrula`, `ana` + karışım tamam (23 Aralık, `sabit_epoch` = 15); `test_2019`, 2020 `test` ve iki karışım testi tamam (24–25 Aralık) |
| 2b | LightFM-dikkat id | Kişi 4 | C | `hm_model/lightfm_dikkat.py` (`kip="id"`) | aynı dosya, `KIP = "id"` | S2 | `ana` + karışım tamam (23 Aralık, `sabit_epoch` = 19); `test_2019`, 2020 `test` ve iki karışım testi tamam (25 Aralık) |
| 3 | SASRec | Kişi 3 | D (ek) | `hm_model/sasrec.py` | `kaggle_notebooklari/HM_SASRec.ipynb` | S2 | yalnız duman + `olcum`; test yok (gelecek dönem) |
| 4 | BERT4Rec | Kişi 3 | C (ek) | `hm_model/bert4rec.py` | `kaggle_notebooklari/HM_BERT4Rec.ipynb` | S2 | öğrenilen readout; v1.8 kodu (negatif LOO) hazır; **bırakıldı** (23 Aralık, §17 eki; `ayar` başlamadan) |
| 5 | SR-GNN | Kişi 4 | B (ek) | `hm_model/srgnn.py` | `kaggle_notebooklari/HM_SRGNN.ipynb` | S2 | `ana` + karışım (val/cv) tamam; test koşulmadı (gelecek dönem) |
| 6 | LightGCN-dikkat | Kişi 1 | A | `hm_model/lightgcn_dikkat.py` | `kaggle_notebooklari/HM_LightGCN_dikkat.ipynb` | S2 | 2019 ve 2020 testleri ve karışım tamam; sunum/rapor dışı (gelecek dönem) |
| 7 | GraphSAGE-dikkat | Kişi 2 | ekip sunucusu (§20) | `hm_model/graphsage_dikkat.py` | `kaggle_notebooklari/HM_GraphSAGE_dikkat.ipynb` | S1 | 2019 ve 2020 testleri ve karışım tamam; sunum/rapor dışı (gelecek dönem) |
| 8 | Two-Tower | Kişi 2 | A (ek) | `hm_model/two_tower.py` (`KIP` featid / feat) | `kaggle_notebooklari/HM_TwoTower.ipynb` | S1 | test yok |
| ek | MLP zamansız (kayıt) | ek görev | — | `hm_model/mlp.py` | yok (MLP-dikkat'in taban sınıfı) | S1 | yeni koşu yok; eski sonuç geçersiz (`eski_dosyalar/sonuclar/optuna_v1.7/MLP.md`) |
| ek-d | MLP-dikkat | ek görev | D | `hm_model/mlp_dikkat.py` | `kaggle_notebooklari/HM_MLP_dikkat.ipynb` | S1 | `ana`, karışım, 2019 ve 2020 testleri tamam (25–26 Aralık) |

*Sahip:* kural belgesindeki kod sahibi. *Koşan hesap:* `kaggle_notebooklari/KILAVUZ.md`'deki Kaggle hesabı (A Öykü, B Zührenur, C Tunay, D Aysu) ya da
yerel CPU (Öykü).

Ortak kod: `readout.py` (öğrenilen ağırlıklar) -> `dizi.py` (geçmiş) -> `zaman.py` (τ örneklemesi, mevsim, puanlama) -> model.
Yeni model yazan herkes bunları kullanır, yeniden yazmaz; örnek `graphsage_dikkat.py` (çift tabanlı) ve `sasrec.py` (dizi).
Madde 12'deki seçimler (K25 softmax referansı, lr/batch/L2, arama aralıkları) kesindir. Dizi
modelleri kaybı K29'a göre kurar (4096 negatif, popülerlik^0,75, logQ, yalnızca gün sonu pozisyonları; K30).

**Çıktı düzeni (şablon):** `results/{paket}/{model}/{pencere}/{varyant}/` (`paket` = hm-v1-smoke | hm-v1-tune |
hm-v1). Ayar koşuları, K33 doğrulaması ve asıl koşular birbirinin üstüne yazılmaz. Her modelin `VARYANTLAR`'ında
`baz_tekrar` vardır (K32 çifti).

---

## Danışmanın istekleri ve proposal'ın vaatleri

| İstek | Karşılığı | Durum |
|:---|:---|:---|
| Ön işleme: verinin öncesi ve sonrası | `ONISLEME_RAPORU.md` (ham → örneklem → olaylar → pencereler) | hazır |
| Dengeli, daha küçük alt küme | %20 paketi; rapor §4: müşteri başına işlem, ürün grubu, kanal ve ay payları tam veriyle aynı (fark ≤ 0,002) | hazır |
| Sızıntı yok mu? | 30/30 kontrol, 21/21 enjeksiyon (2020 ve 2019 paketleri); modellerde K26 ve K27 | hazır |
| Optuna ile ayar | madde 10, `hm_model/optuna_ayar.py`, bütün modellerde aynı deneme sayısı | kod hazır; koşular Faz 3 |
| Proposal'ın 6 modeli (ALS, FunkSVD, LightFM, MLP, LightGCN, GraphSAGE) + ItemKNN | yukarıdaki tablo | kod hazır; eski sonuçlar geçersiz, hepsi baştan |
| Zaman bilgisi, mevsim | K55-K56: τ ile yakın dönem örneklemesi, ay × ürün özelliği mevsim terimi | hazır, testli |
| Pooled readout ağırlıkları öğrenilsin | madde 14: attention havuzu, ALS dışındaki bütün modeller | hazır, testli (v1.7) |
| Yol tabanlı açıklama | `hm_model/aciklama.py`: atıf c_j, yol cümlesi; sadakat graf silmesiyle (v1.8 madde 8) | kod hazır; LightGCN koşusundan sonra |
| Kullanıcı çalışması | `kullanici_calismasi/` (protokol, onam, analiz); 3 koşul, Latin kare (v1.8 madde 9) | yapılmadı; gelecek dönem |
| Veri artırma | - | ertelendi |

Sonuçlar sunulurken: val iyimserdir (nihai sonuç yalnızca test), tek seed kanıt değildir; esas alınan değer seed
ortalamasıdır (v1.8 madde 5).

## Faz 1: kod ve smoke doğrulama turu

- **Kod:** v1.8 düzeltmeleri, yeni modeller, açıklama ve tablolar (`DEGISIKLIKLER_v1.8.md` madde 3, 7, 8).
- **Testler:** `python3 -m pytest unit_tests/`; üreteç iki kez koşulunca hiçbir dosya değişmez.
- **Smoke turu:** `araclar/dogrula_tur.py` bütün not defterlerini yerelde, smoke paketlerinde, Kaggle'daki adım
  sırasıyla koşar (her adım ayrı oturum, önceki çıktı Input olarak). Denetlenenler: K26, K27, Hücre 2b (aynı seed
  birebir aynı), oturum sınırı ve devam, graf karşılaştırması, K33 dalı (dogrula koşularının ana'da yeniden
  kullanılması), 2019 ve 2020 testleri, ikinci kip, CPU modelleri, HM_Aciklama, HM_Tablolar. Kullanım betiğin başında.
- **Bitti sayılır:** bütün gruplar ve testler geçti. Sayılar yorumlanmaz (MAX_EPOCHS 2). **Durum (18 Aralık):
  bitti.** 18 Aralık ekiyle (`fit_seconds`, `warn_only`, atıf payı; v1.8 madde 12) Windows'ta bütün gruplar geçti; son kodda 265
  testten 264'ü geçti, kalan testin kendi hatası düzeltildi (`sonuclar/DUMAN_TURU_v1.8.md`). Etiket: `faz2-baslangic`. S2 birleştikten sonraki Faz 2 kodu: `faz2-s2`
  (`8407eae`, 21 Aralık, tam test 292/292).

## Faz 2: GPU deneme koşusu ve bütçe kararı

- Her hesapta her model: duman (`OPTUNA_ADIM = None`, GPU açık, `GPU_AYNI_SEED_KONTROLU = True`: Hücre 2b'nin GPU'daki
  farkı), sonra `OPTUNA_ADIM = "olcum"`: baz ayarla iki tune koşusu (Optuna'nın deneme 0 ve 1'i) ve GPU saati raporu.
- Bütçe kuralı bir kez uygulanır (v1.8 madde 6): ihtiyaç = t·(N + graf) + t·r·(dogrula + ana + 2020 testi) +
  t·r₁₉·(2019 testi), r ≈ 2,0 (hm-v1 / tune). İhtiyaç ≤ kota × 0,8 ise N = 20, aşarsa 12, yine aşarsa 8 ve `ana`'da
  cv1/cv2 tek seed. Karar `optuna_ayar.N_DENEME` ve `CV_SEEDLER`'e yazılıp commit edilir; kapsam da aynı anda
  belirlenir. Bundan önce hiçbir `ayar` başlamaz.
- **Karar (22 Aralık 2026): N = 8**, cv1/cv2 yalnızca seed 42 (val 3 seed), `BUTCE_KARARI = "2026-12-22"`. Kota,
  26 Aralık'taki Kaggle yenilemesi sayılmadan okundu (madde 6'daki ifadenin okunuşu, kural değişikliği değil). A'da
  LightGCN-dikkat N = 12'de ücretsiz sınırı tek başına aşıyor (24,9 > 24 saat; Colab Pro kullanılmaz), kural 8 verir.
  GraphSAGE-dikkat N = 8'de de Kaggle'a sığmaz ve ekip sunucusunda koşar (§20). Ek modeller
  çekirdeklerin `ana`'sından sonra 26 Aralık'ta yenilenen kotayla koşulabilir, yetmezse `DEGISIKLIKLER_v1.8.md` §10
  sırasıyla bırakılır. Karar ve gerekçe `DEGISIKLIKLER_v1.8.md` §17'de, hesap tablosu `sonuclar/OLCUM_v1.8.md`'de. Model sha256'ları değişmedi; duman ve `olcum` geçerli.

## Faz 3: ayar → dogrula → ana → karışım

- Adımlar yukarıdaki "Optuna ile baştan" tablosunda; hesap düzeni `kaggle_notebooklari/KILAVUZ.md`'de.
- **Sabit epoch (K35):** `ana` bitince not defteri bütün en iyi epoch'ları (9, ya da cv1/cv2 tek seed ise 5) ve alt
  medyanı yazar. Bu sayı test öncesi Talha'ya gönderilir ve commit edilir. ALS ve ItemKNN epoch'suzdur.
- **Anket ağırlıkları:** LightGCN-dikkat'in seçilen ayarı, `hm-v1` val seed 42 koşusu (`dogrula`'da ya da `ana`'nın
  ilk koşusunda üretilir). Anket malzemesi bu koşu biter bitmez `HM_Aciklama` (`ADIM = "anket"`) ile üretilir.
- **Karışım (§21):** `ana`'dan sonra, testten önce, model başına `HM_Karisim` (ya da `karisim_defter`); seçim JSON'ları
  commit edilir. Adımlar `kaggle_notebooklari/KILAVUZ.md`, "Şimdi ne yapılacak".
- **Bitti sayılır:** her modelin `tuning/{model}_optuna.csv`'si (`selected`), `ana` koşuları ve karışım seçim dosyası tamam.

## Faz 4: test

**Tamam (25–26 Aralık).** Testler yeniden koşulmaz.

- Önce 2019 testi (birincil, `OPTUNA_ADIM = "test_2019"`, `hm-v1-2019` paketi), sonra 2020 (ikincil, zaman kalırsa).
- Her seed bir kez; şablon test kipinde son epoch'u puanlar (K36). Sonuca bakıp hiçbir şey değişmez; test sonrası
  yapılan bir değişiklik tablolara yalnızca "test sonrası" etiketiyle girer (v1.8 madde 1).
- **Bitti sayılır:** bütün çekirdek modellerin 3 seed test koşusu puanlandı.

## Faz 5: tablolar, açıklama, anket, rapor

**26 Aralık:** tablolar tamam (`sonuclar/tablolar_v1.8/`), rapor taslağı `reports/DONEM_RAPORU.md`. Açıklama ölçümü ve anket yapılmadı; gelecek döneme kaldı.
Teslim raporu `reports/COMP491_Final_Report_GraphRec.docx` / `.pdf` hazır; kalan: imzalar, ekip okuması, Drive klasörüne güncel kod ve sonuçlar, 29 Aralık yükleme.

- **HM_Tablolar** (`hm_model/tablolar.py`): seed ortalaması, K37 eşlenik bootstrap (2000 tekrar, seed 0), Holm
  yalnızca önceden yazılı ailede (her model − R4, LightGCN − ALS, GraphSAGE − ALS, zamansal − standart graf). R1-R4
  2019 için burada W = 14 ile hesaplanır. Girdi yalnızca Kaggle çıktıları.
- **HM_Aciklama:** sadakat ölçümü (graf silmesi; en yüksek c_j / en yüksek a_j / rastgele, eşlenik Wilcoxon) ve
  demo verisi (`demo/index.html` okur, fotoğrafsız metin kartları). Sadakat çıktısında betimsel atıf payı
  (`atif_payi`: skorun havuzdan gelen kısmı).
- **Anket analizi:** `kullanici_calismasi/analiz.py` (Friedman, Holm düzeltmeli Wilcoxon; N < 18 ise yalnızca
  betimsel, "pilot").
- **Rapor:** değişiklik günlüğü, sınırlamalar (önceden yazılı liste: `DEGISIKLIKLER_v1.8.md` madde 13), makaleden tek
  tek kontrol edilmiş atıflar. Graf ile LightFM'nin kontrollü karşılaştırmaları "keşif" olarak verilir.

## Cold-start: S2 ve T2 ek analizi (v1.8 madde 14; ekip kararıyla 21 Aralık'ta `main`'e birleştirildi, danışmana bildirildi)

- ID'ye bağlı 8 model cold ürünü S2 ile puanlar (`hm_model/cold_s2.py`, K40). Yukarıdaki tabloda "Cold desteği" S2.
  Eğitim ve T1 değişmez.
- T2 alt sınırı ek analizdir: puanlayıcı değişmez. Testler bitince yerelde koşulur:
  `python3 -m hm_model.cold_t2 --paket ~/hm_data/packages/hm-v1-ana --sonuclar <sonuçlar> --pencere test --modeller …`
  `n_cold_targets` < 300 ise `--pencere cv1 cv2 val test` ile pencereler havuzlanır (R5). 2019 paketinde DUR.

## Zamansal graf düzeltmesi (v1.8 madde 15, 21 Aralık; baz `olcum` görüldükten sonra, ayar ve test görülmeden)

- Zamansal grafta ilk satışı son 7 günde olan ürünler eğitimde hiç geçmiyordu, tahminde kenarlarıyla puanlanıyordu.
  GraphSAGE-dikkat ve LightGCN-dikkat artık bunları tahminde cold gibi puanlar (GraphSAGE S1, LightGCN S2).
- Yalnızca A (LightGCN-dikkat) ve B (GraphSAGE-dikkat) duman testi + `olcum`'u yeniden koşar; bütçe kararı bu iki
  ölçümün yeni sonucuyla verilir. Öbür modeller etkilenmez.

## Kapsam dışı (v1.8 madde 10, raporda yazılır)

- Eski Aşama 10, cold-start: puanlayıcıda T2 yok; eklemek K18'i bozar. (Madde 14 ile S2 ve T2 alt sınırı
  ek analiz olarak var; T2 üst sınırı, yapay cold deneyi (K43) ve S3 yine kapsam dışı.)
- Eski Aşama 12, tam veri (%100).
- K54'ün cold-start ekseni.

## Takvim (sunum 28 Aralık 2026 Pazartesi, en geç yükleme 29 Aralık 2026 Salı; en geç tarihler)

Ekip içi hedef: işler 27 Aralık'ta biter.

**Sunum süresi (ders duyurusu):** 2 dk hazırlık, 12 dk sunum, 3 dk demo, 3 dk soru; en az 10 dk önce hazır laptopla sınıfta.

| En geç | İş |
|:---|:---|
| 17 Aralık | v1.8 ön kaydı danışmana; etik onay sorulur (ön kayıt 19 Aralık'ta onaylandı) |
| 20 Aralık | Faz 1 tamam; 2019 paketi Kaggle'a yüklendi |
| 21 Aralık | Faz 2: dört hesapta duman testi |
| 22 Aralık | `olcum` (A ve B: LightGCN-dikkat ve GraphSAGE-dikkat §15 düzeltmesinden sonra yeniden); N ve kapsam kararı (`BUTCE_KARARI`): N = 8, ekler 26 Aralık kotasıyla (§17) |
| 22-24 Aralık | Çekirdek `ayar` ve `graf`; ALS yerel CPU'da, FunkSVD yerel GPU'da (ItemKNN koşulmaz, §16) |
| 23 Aralık | Anket uygunluk ölçütü eki (öneri geçmişte olmasın) danışmana |
| 24 Aralık | LightGCN seçilen ayarı, hm-v1 val seed 42 → anket malzemesi; anket yayında (etik onay geldiyse) |
| 24-25 Aralık | Çekirdek `dogrula` → `ana`; sadakat ölçümü |
| 25 Aralık | Sabit epoch'lar ve karışım seçim dosyaları commit |
| 26 Aralık | 2019 testi (bütün çekirdek; ekler yetiştiyse) ve karışımın test adımı (planlanan 26 Aralık; hazır olan model 24 Aralık'tan itibaren); 2020 testleri (zaman kalırsa); anket kapanır |
| 27 Aralık | HM_Tablolar, anket analizi, demo verisi, rapor, sunum |
| 28 Aralık (Pazartesi) | Sunum |
| 29 Aralık (Salı) | En geç yükleme (rapor, kod, demo) |

## Gecikme olursa

- **Bırakılma sırası (ekler):** SR-GNN, BERT4Rec, SASRec, Two-Tower, 2020 testleri. Karar `ayar` başlamadan verilir.
- **GPU yetmezse:** bütçe kuralı (N = 12, sonra N = 8 ve cv1/cv2 tek seed).
- **Anket:** etik onay gelmezse yapılmaz (açıklama yalnızca sadakatle değerlendirilir); 18 katılımcıya ulaşılmazsa
  pilot olarak betimsel tablo.
- **Asla atılmaz:** sızıntı denetimi, referanslar, 3 seed'li 2019 testi, sabit epoch kuralı, puanlayıcının tek
  kaynak olması.

## Ortak araçlar: özet

| Araç | Durum |
|:---|:---|
| Model şablonu (`hm_model/sablon.py`, K21-K28, test kipi, kod sha256, GPU adı, epoch süresi) | hazır, testli |
| Not defteri üretici (`kaggle_pasteable/uret_model_defterleri.py`) | hazır; iki kez koşunca aynı çıktı |
| Optuna adımları, korumalar, sabit epoch (`hm_model/optuna_ayar.py`) | hazır, testli |
| 2019 test paketi (`--donem 2019`) | hazır, 30/30 |
| FunkSVD, ItemKNN | hazır, testli |
| Açıklama, sadakat, anket malzemesi, demo verisi (`hm_model/aciklama.py`, `HM_Aciklama`) | hazır, testli |
| Tablolar, bootstrap, Holm (`hm_model/tablolar.py`, `HM_Tablolar`) | hazır, testli |
| Anket analizi (`kullanici_calismasi/analiz.py`) | hazır, testli |
| Smoke doğrulama turu (`araclar/dogrula_tur.py`) | hazır; 18 Aralık turu bütün gruplarla geçti |
| Ön işleme raporu (`hm_pipeline/onisleme_raporu.py`) | hazır |
| Gömülü kopya / sha256 tablosu testi (`unit_tests/test_kod_kopyalari.py`) | hazır |
