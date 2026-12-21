# Sonuçlar (kural belgesi v1.8)

Bütün modeller v1.8'in düzeltilmiş koduyla baştan koşulur (`DEGISIKLIKLER_v1.8.md`). Önceki koşuların hepsi geçersiz
sayılır ve yeni sonuçlarla aynı tabloya konmaz. Optuna turunun (v1.7) belgeleri `eski_dosyalar/sonuclar/optuna_v1.7/`
altındadır; ilk turunkiler `eski_dosyalar/sonuclar/` altındadır.

Model başına belge buraya yazılır:
- ayar tablosu (`tuning/{model}_optuna.csv`);
- seçilen ayar;
- `ana`'nın en iyi epoch'ları ve sabit epoch (testten önce commit edilir);
- 2019 testi (birincil) ve 2020 testi (ikincil, "eski koşularda görüldü" notuyla);
- yorum.

Karşılaştırma tabloları `HM_Tablolar` not defterinden gelir. Esas değer seed ortalamasıdır; K37 güven aralıkları
birincildir; Holm yalnızca önceden yazılı onaylayıcı ailede uygulanır. Sonuç dosyalarının kendisi repoda değildir.

| Model | Belge | Seçilen | 2019 test NDCG@10 (`next_distinct`, T1) |
|:---|:---|:---|---:|
| henüz yok | | | |

Duman (smoke) doğrulama turunun kaydı: `DUMAN_TURU_v1.8.md` (sayılar yorumlanmaz).

Faz 2 ölçümleri (`olcum`, bütçe kararı için baz koşular): `OLCUM_v1.8.md` (A hesabı ve yerel modeller).
