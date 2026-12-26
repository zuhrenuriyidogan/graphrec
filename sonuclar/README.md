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
birincildir; Holm yalnızca önceden yazılı onaylayıcı ailede uygulanır. Sonuç dosyaları aşağıdaki klasörlerdedir; ağırlıklar repoda değildir.

## Test sonuçları (26 Aralık 2026)

Klasörler: `als_v1.8/`, `funksvd_v1.8/`, `itemknn_v1.8/`, `lightfm_dikkat_v1.8/`, `mlp_dikkat_v1.8/`,
`lightgcn_dikkat_v1.8/`, `graphsage_dikkat_v1.8/`; karşılaştırma tabloları `tablolar_v1.8/`. SR-GNN'de `ana` ve karışım
(val/cv) tamam, **testi koşulmadı**; SASRec ve Two-Tower'ın testi yok; BERT4Rec bırakıldı (§17 eki).

**Sunum ve rapor kapsamı (26 Aralık):** graf modelleri (LightGCN, GraphSAGE, SR-GNN), açıklanabilirlik ve kullanıcı
çalışması gelecek dönemin konusudur; sunuma ve rapora sonuç olarak konmaz. Graf sonuçları burada kayıt olarak durur.

Ölçü: T1 `next_distinct`, **×1000**, 3 seed ortalaması (2019 birincil, 2020 ikincil). "Ham" birincil sonuçtur.

**NDCG@10**

| Model | 2019 ham | 2019 karışımlı | 2020 ham | 2020 karışımlı |
|---|---|---|---|---|
| ALS | 22,55 | 22,84 | 22,22 | 25,95 |
| LightFM-dikkat hibrit | 16,71 | 22,65 | 17,97 | 28,00 |
| ItemKNN † | 16,04 | 23,01 | 15,24 | 26,32 |
| LightFM-dikkat id | 14,15 | 19,31 | 14,64 | 23,44 |
| FunkSVD | 12,83 | 17,70 | 15,16 | 21,45 |
| MLP-dikkat | 9,80 | 16,76 | 13,90 | 21,54 |
| LightGCN-dikkat | 11,75 | 18,16 | 15,94 | 23,50 |
| GraphSAGE-dikkat | 7,02 | 16,67 | 5,44 | 20,38 |
| Modelsiz (karışım kontrolü) | — | 16,17 | — | 20,58 |

† ItemKNN, başka modellerin test sonuçları görüldükten sonra eklendi (`DEGISIKLIKLER_v1.8.md` §22); böyle belirtilerek raporlanır.

**Referans tabanları (NDCG@10)**

| Taban | 2019 | 2020 |
|---|---|---|
| R1: tüm zamanların en çok satanları | 8,13 | 5,28 |
| R2: son 14 günün en çok satanları | 10,40 | 14,88 |
| R3: önce müşterinin geçmişi, sonra R2 | 14,22 | 15,93 |
| R4: ilk 2 sıra geçmiş, kalanı R2 | 15,17 | 19,01 |

**Onaylayıcı karşılaştırmalar: ham model − R4** (eşlenik bootstrap, 2000 tekrar)

| Model − R4 | 2019: fark [%95], Holm p | 2020: fark [%95], Holm p |
|---|---|---|
| ALS | +7,38 [+5,69, +9,01], p=0,011 | +3,21 [+1,61, +4,90], p=0,011 |
| LightFM-dikkat hibrit | +1,54 [−0,43, +3,46], p=0,412 | −1,04 [−3,02, +0,87], p=0,586 |
| ItemKNN † | +0,87 [−1,28, +3,11], p=0,828 | −3,78 [−5,98, −1,53], p=0,011 |
| LightFM-dikkat id | −1,02 [−2,61, +0,61], p=0,714 | −4,37 [−6,15, −2,59], p=0,011 |
| FunkSVD | −2,34 [−3,96, −0,79], p=0,025 | −3,85 [−5,65, −2,24], p=0,011 |
| MLP-dikkat | −5,38 [−6,89, −3,91], p=0,011 | −5,12 [−6,71, −3,58], p=0,011 |
| LightGCN-dikkat | −3,42 [−5,26, −1,63], p=0,011 | −3,07 [−4,70, −1,41], p=0,011 |
| GraphSAGE-dikkat | −8,15 [−9,60, −6,73], p=0,011 | −13,58 [−15,26, −11,93], p=0,011 |

- **R4'ü iki test yılında da anlamlı biçimde geçen tek model ALS'dir** (onaylayıcı aile, Holm).
- Karışım sonuçları **keşiftir**; güven aralığı hesaplanmadı. "Modelsiz" karışım kontrolüdür, R4 ile aynı şey değildir.
- ALS'nin diğer modellerden ve LightFM hibritin id kipinden farkı da aralıklarda sıfırı dışarıda bırakır, ama bu karşılaştırmalar keşiftir.
- Holm düzeltmesi önceden yazılı 11 karşılaştırmalık ailenin tamamında yapılır (graf satırları dahil). En küçük p_boot 2/2001'dir (≤ 0,001).

**Recall@10 ve HitRate@10 (ham; güven aralığı yok; koşu özetlerinden, Recall ×1000)**

| Model | 2019 Recall@10 | 2019 HitRate@10 | 2020 Recall@10 | 2020 HitRate@10 |
|---|---|---|---|---|
| ALS | 32,32 | %6,54 | 33,42 | %6,68 |
| LightFM-dikkat hibrit | 26,76 | %5,98 | 28,84 | %6,23 |
| ItemKNN † | 23,08 | %4,23 | 23,14 | %4,23 |
| LightFM-dikkat id | 21,02 | %4,83 | 23,28 | %4,98 |
| FunkSVD | 19,85 | %4,40 | 24,11 | %5,08 |
| MLP-dikkat | 16,00 | %3,98 | 21,61 | %4,77 |
| LightGCN-dikkat | 17,79 | %4,57 | 25,47 | %5,40 |
| GraphSAGE-dikkat | 10,97 | %3,00 | 9,76 | %2,47 |

Duman (smoke) doğrulama turunun kaydı: `DUMAN_TURU_v1.8.md` (sayılar yorumlanmaz).

Faz 2 ölçümleri (`olcum`, bütçe kararı için baz koşular): `OLCUM_v1.8.md` (A hesabı ve yerel modeller).

### Karışımlı sonuçlar: R4 ve modelsiz kontrole göre farklar (keşif)

NDCG@10 ×1000, next_distinct T1, seed ortalaması, K37 eşlenik bootstrap (B = 2000, seed 0), %95 aralık. Holm ailesinde
değildir, düzeltme yoktur. Yeni test koşulmadı; kayıtlı müşteri başı dosyalardan `python3 araclar/karisim_ga.py`.

| Karışımlı model | − R4, 2019 | − R4, 2020 | − modelsiz, 2019 | − modelsiz, 2020 |
|---|---|---|---|---|
| ItemKNN* | +7,84 [+6,09; +9,66] | +7,30 [+5,65; +9,01] | +6,84 [+5,23; +8,50] | +5,74 [+4,24; +7,39] |
| ALS | +7,66 [+6,03; +9,25] | +6,93 [+5,32; +8,53] | +6,66 [+5,18; +8,12] | +5,37 [+3,92; +6,75] |
| LightFM hibrit | +7,48 [+6,04; +8,86] | +8,99 [+7,36; +10,60] | +6,48 [+5,11; +7,81] | +7,43 [+5,94; +8,93] |
| LightFM id | +4,14 [+3,02; +5,26] | +4,43 [+3,14; +5,79] | +3,14 [+2,16; +4,12] | +2,87 [+1,80; +4,05] |
| FunkSVD | +2,52 [+1,50; +3,56] | +2,43 [+1,31; +3,58] | +1,53 [+0,71; +2,31] | +0,87 [+0,03; +1,74] |
| MLP-dikkat | +1,59 [+0,61; +2,53] | +2,53 [+1,47; +3,63] | +0,59 [-0,20; +1,33] | +0,97 [+0,08; +1,90] |
| Modelsiz | +1,00 [+0,30; +1,70] | +1,56 [+0,74; +2,33] | — | — |

MLP-dikkat'in 2019'da modelsiz kontrolden farkı sıfırı içerir. \* ItemKNN sonradan eklendi (§22).
