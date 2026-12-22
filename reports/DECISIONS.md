# Geri alınabilir kararlar

| Tarih | Karar | Neden | Nasıl geri alınır |
|---|---|---|---|
| 22 Ara | İş bu dizüstünde yapılır; "sunucu" bilgisi gelene kadar beklenmez | Sunucu tanımı yok; hazırlık işleri her yerde geçerli | Sunucu verilirse depo ve betikler oraya taşınır |
| 22 Ara | `server-run` dalı `butce-karari-n8` (`be27389`) üstünden | N = 8 kararı ve §17 bu dalda; `main`'i de içerir | Dal `main`'e taşınır |
| 22 Ara | Resmî GPU koşuları Kaggle'da kalır | Bu GPU'da süre ve bellek yetmez (PLAN.md) | Sunucu gelirse tarihli ek belge + yeniden `olcum` |
| 22 Ara | `hm_model` değiştirilmez (geçersiz kılan hata bulunmadıkça) | `olcum` koşuldu | — |
| 22 Ara | Denetim (faz 3) smoke'tan (faz 2) önce/paralel | Ekip `ayar`'a başlamadan hata bulunsun | — |
| 22 Ara | Smoke turu `~/graphrec/run/dogrula`'ya yazar | `~/hm_dogrula` açılmamış 2019 sonuçları içeriyor | — |
| 22 Ara | Commit'lerde yapay zekâ atıf satırı yok | Senin daha önce verdiğin talimat | — |
| 22 Ara | Ortam sunucuya (`ws-mef-0002`) taşınır; dizüstü yalnızca yardımcı | Sen sunucu bilgisini verdin | Dizüstü ortamı duruyor |
| 22 Ara | Sunucuda kütüphane sürümleri Kaggle `olcum` ortamıyla aynı (torch 2.11.0, polars 1.35.2, numpy 2.1.3); Python 3.12.3 (Kaggle 3.13) | Sonuçlar karşılaştırılabilsin | venv yeniden kurulur |
| 22 Ara | Depo sunucuya git bundle ile kopyalandı, GitHub'a push edilmedi | Gereksiz dışa gönderim yok | İstenirse push edilir |
| 22 Ara | `run_pipeline.sh` sunucuda `stage2-v1`de Bölüm 7.2 (sıcak havuz −%7,2) ile durdu; kayıtlı prosedür (`özet.md`, kural kitabı sürüm notu) gereği yalnız `v1` için `--accept-deviation` eklendi. Denetim ve kontrol değişmedi. |
| 22 Ara | Sunucuda GraphSAGE smoke `Hücre 2b`de durdu (GPU'da aynı seed birebir değil; kontrol CPU için yazılmış). Kontrol değiştirilmedi; smoke turu `CUDA_VISIBLE_DEVICES=""` ile CPU'da koşulur, `olcum` GPU'da. Ayrıca yeniden üretilen smoke/tune/v1 paketlerinin events + blocks_train içeriği Kaggle'dakilerle eşit, refs farkı ≤ 2e-17. |
| 22 Ara | ALS `olcum` §19 düzeltmesiyle yeniden koşuldu (`OPENBLAS_NUM_THREADS=1`, dizüstü CPU): 1,6 dk/koşu, tune val T1 NDCG@10 = 0,01801 (eski hatalı 0,01626). |
| 22 Ara | Smoke `graphsage` CPU'da `ana koşu sayısı`nda durdu: betik 9 bekliyordu, N = 8 kararıyla (cv1/cv2 tek seed) 5 koşulur. Beklenen sayı `CV_SEEDLER`den hesaplanır (tam eşitlik sürüyor). `duman`, `ayar`, `dogrula`, `ana` geçtiği için `olcum` önce koşulur, smoke turunun tamamı sonra. |
| 22 Ara | Ekip (Öykü): bundan sonra kararlar ekipçe alınır; çalışma belgelerine "danışmana sorulacak" maddesi yazılmaz. |
| 22 Ara | Ekip: LightGCN-dikkat de sunucuda koşar (§20); sunucu duman + K27 + 2b + `olcum` olmadan `ayar` yok. |
| 22 Ara | Ekip: SR-GNN, birleştirmeden sonra B'nin Kaggle'ında başlayabilir (§20). |
