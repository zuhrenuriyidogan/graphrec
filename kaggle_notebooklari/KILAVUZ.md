# Kaggle kılavuzu (kural belgesi v1.8)

## Kurallar

- Notebook'taki koda dokunulmaz. Yalnızca aşağıda adı geçen ayar satırları değişir: `KIP`, `SORGU_ANI_TESTI`,
  `GPU_AYNI_SEED_KONTROLU`, `OPTUNA_ADIM`, `OPTUNA_SABIT_EPOCH` (HM_Aciklama'da `ADIM`, HM_Tablolar'da `DONEM`).
- Hata çıkarsa kodu düzeltmeye çalışma. Hatayı bana açıkla ve "ekran görüntüsünü Talha'ya at" de.
- Ücretli servis yok; her şey Kaggle'ın ücretsiz GPU'sunda.
- Test adımı bir kere koşulur. Sonuç kötü çıksa da tekrar koşulmaz, ayar değiştirilmez.
- Test'e geçmeden önce `sabit_epoch` sayısı Talha'ya gönderilmiş ve onun git'e kaydettiği teyit edilmiş olmalı.
- `dogrula` adımına Talha haber vermeden geçilmez.

## Hesaplar

Her hesap önce çekirdek modelini bitirir; ek modele ancak ondan sonra geçer.

| Hesap | Çekirdek | Ek (çekirdek bitince) |
|---|---|---|
| A | HM_LightGCN_dikkat (+ `graf` adımı) | HM_TwoTower |
| B | HM_GraphSAGE_dikkat | HM_SASRec |
| C | HM_LightFM_dikkat (`KIP = "hibrit"`, sonra `"id"`) | HM_BERT4Rec |
| D | HM_MLP_dikkat | HM_SRGNN |
| Yerel CPU | ALS, FunkSVD, ItemKNN (`python3 -m hm_model.optuna_ayar …`) | — |

Paketler (Add Input, Private Dataset):
- `hm-v1-smoke`: duman testi;
- `hm-v1-tune`: ayar ve graf karşılaştırması;
- `hm-v1-ana`: dogrula, ana, 2020 testi;
- `hm-v1-2019`: birincil test.

## Adımlar (her biri ayrı Save & Run All / Commit)

1. **Duman testi** (`hm-v1-smoke`):
   - `OPTUNA_ADIM = None`. İlk sefer `SORGU_ANI_TESTI = True`.
   - GPU açıkken bir kez `GPU_AYNI_SEED_KONTROLU = True`.
   - Çıktıyı (ekran görüntüsü) Talha'ya at.
2. **`OPTUNA_ADIM = "ayar"`** (`hm-v1-tune`): Optuna denemeleri.
   - "OTURUM SINIRI" yazarsa aynı adımı tekrar commit et. Önceki sürümün çıktısını (yalnızca sonuncusu yeter) Add Input
     ile ekle; kaldığı yerden sürer.
   - Hata veren deneme kaydedilir ve atlanır; 3 ardışık hatada not defteri DUR der: Talha'ya haber ver.
3. **`OPTUNA_ADIM = "graf"`**: yalnızca A hesabı, LightGCN. Zamansal ve standart graf, 6 koşu.
4. **`OPTUNA_ADIM = "dogrula"`**: Talha'ya haber vermeden geçilmez.
5. **`OPTUNA_ADIM = "ana"`**: val, cv1, cv2. Bitince not defteri sabit epoch'u yazar; bu sayıyı Talha'ya gönder.
6. **`OPTUNA_ADIM = "test_2019"`**:
   - `OPTUNA_SABIT_EPOCH = <Talha'nın commit ettiği sayı>`.
   - `hm-v1-2019` paketini Add Input ile ekle.
   - Bir kez koşulur.
7. **`OPTUNA_ADIM = "test"`** (2020, ikincil): aynı sabit epoch ile, zaman kalırsa ve Talha derse.

Not defteri kendisi şunları denetler ve tutmazsa DUR der:
- girdi olarak eklenen eski çıktı istenen koşuyla aynı mı;
- `ana` bitti mi;
- sabit epoch doğru mu;
- aynı test daha önce başka bir ayarla koşuldu mu.

DUR görünce ekran görüntüsünü Talha'ya at.

**Not defterinin sürümü:** Yeni sürümü yalnızca Talha söylerse al. Her koşu şablonun (`sablon.py`) ve modelin
sha256'sını kaydeder (model dosyası bağımlı dosyaların sha256'sını içerir). Yeni sürümde bunlardan biri değiştiyse
önceki çıktılar "şablon sha256" ya da "... sha256" DUR'u verir: bu bir hata değil, o modelin eski koşuları geçersizdir
ve Talha ne yapılacağını söyler. Yalnızca adım yönetimi (`optuna_ayar.py`, ör. bütçe kararı) değiştiyse DUR çıkmaz,
eski çıktılarla sürülür.

## Açıklama ve tablolar

- **HM_Aciklama:** Input olarak `hm-v1-ana`, LightGCN (ve GraphSAGE) not defterlerinin son çıktısı ve H&M yarışma
  verisi (`articles.csv`) eklenir. `ADIM` sırayla `"anket"`, `"sadakat"`, `"demo"` yapılır.
  - Anket malzemesi LightGCN'in `dogrula` (ya da `ana`'nın ilk) koşusu bitince üretilebilir.
- **HM_Tablolar:** bütün modellerin test çıktıları ve test paketi eklenir. Önce `DONEM = "2019"`, sonra `"2020"`.

Her oturumun sonunda çıktıyı Kaggle Dataset olarak kaydet ve Talha ile paylaş.
