"""Aşama 1 sabitleri. Kaynak: HM_Donmus_Kurallar_ve_Is_Plani v1.2, Bölüm 1 ve 2.1."""

HF_REPO_ID = "einrafh/hnm-fashion-recommendations-data"
HF_REPO_TYPE = "dataset"
# K1: sabit (doğrulanmış) commit sha; `main` kullanılmaz.
PINNED_REVISION = "acde210b0090be673abdba5f989c48925c856f78"

# K1: depodaki ham CSV'ler (`data/raw/` altında). Önceki bir sürümde bu dosya
# yanlışlıkla `data/processed/transactions_train.parquet`'e yönlendirilmişti --
# sebep, ilk keşif sorgusunun (dataset_info blobs=true) bu ~105k dosyalı repoda
# sibling listesini sessizce kırpıp data/raw/transactions_train.csv'yi
# atlamasıydı. `get_paths_info` ile doğrulandı: dosya gerçekten var,
# sha256=fff5e3b35c1b26016aa0bf2231be9525bc766eed32c94f1653420b465aef84fa.
RAW_FILES = [
    "data/raw/articles.csv",
    "data/raw/customers.csv",
    "data/raw/transactions_train.csv",
]
ARTICLES_FILE = "data/raw/articles.csv"
CUSTOMERS_FILE = "data/raw/customers.csv"
TRANSACTIONS_FILE = "data/raw/transactions_train.csv"

# K2: bucket = int(customer_id[:8], 16) % 1000
BUCKET_MOD = 1000
SAMPLE_TIERS = {
    "smoke": 10,   # %1,  bucket < 10
    "tune": 100,   # %10, bucket < 100
    "v1": 200,     # %20, bucket < 200  -- ana deney paketi
    "full": 1000,  # %100, bucket < 1000 -- yalnızca Aşama 12
}
SAMPLE_RATIO_TOLERANCE = 0.005  # Aşama 1 madde 5: "0,2 ± 0,005 olmalı"

# Bölüm 1: hm_stats.txt doğrulama referansı
REFERENCE_COUNTS = {
    "n_transactions": 31_788_324,
    "n_customers": 1_371_980,
    "n_customers_with_transactions": 1_362_281,
    "n_articles": 105_542,
    "n_articles_purchased": 104_547,
}
REFERENCE_DATE_RANGE = ("2018-09-20", "2020-09-22")
REFERENCE_MISMATCH_TOLERANCE = 0.0  # Aşama 1 madde 2: sayılar uyuşmazsa dur (tolerans yok)

# K12: item_static, articles.csv'den türeyen kategorik sütunlar.
# (kod_sütunu, idx_sütun_adı) -- 0 = bilinmiyor/null, 1.. = sıralı benzersiz değer
ITEM_CATEGORICAL_COLUMNS = [
    ("product_type_no", "product_type_idx"),
    ("product_group_name", "product_group_idx"),
    ("graphical_appearance_no", "graphical_appearance_idx"),
    ("colour_group_code", "colour_group_idx"),
    ("perceived_colour_value_id", "perceived_colour_value_idx"),
    ("perceived_colour_master_id", "perceived_colour_master_idx"),
    ("department_no", "department_idx"),
    ("index_code", "index_idx"),
    ("index_group_no", "index_group_idx"),
    ("section_no", "section_idx"),
    ("garment_group_no", "garment_group_idx"),
]

# Aşama 4 madde 2 hash karşılaştırması için: K12 *_idx sayısını NASIL ürettiği
# (hangi sıralama/tie-break) belgede pinlenmemiş -- iki bağımsız implementasyon
# aynı etikete farklı sayı verebilir, bu gerçek bir hata olmaz. Bu yüzden hash
# *_idx üzerinden değil, articles.csv'nin kendi orijinal metin etiketi
# (*_name) üzerinden alınır: (code_col, decoded_name_col). `product_group_name`
# zaten bir metin etiketidir (H&M kaynağında ayrı bir *_no kodu yok), kendi
# üzerinden decode edilir.
ITEM_DECODE_NAME_COLUMNS = [
    ("product_type_no", "product_type_name"),
    ("product_group_name", "product_group_name"),
    ("graphical_appearance_no", "graphical_appearance_name"),
    ("colour_group_code", "colour_group_name"),
    ("perceived_colour_value_id", "perceived_colour_value_name"),
    ("perceived_colour_master_id", "perceived_colour_master_name"),
    ("department_no", "department_name"),
    ("index_code", "index_name"),
    ("index_group_no", "index_group_name"),
    ("section_no", "section_name"),
    ("garment_group_no", "garment_group_name"),
]

# K12 "0 = bilinmiyor": articles.csv'de kategorik sütunlarda null YOK; bilinmeyen değerler
# kodla yazılmış (-1/"Unknown", garment_group 1001/"Unknown", algılanan renk 6/"Undefined"
# ve 14/"undefined"). Bunlar (ve null) *_idx = 0 alır. Etiket karşılaştırması küçük harfle.
UNKNOWN_CODES = {-1}
UNKNOWN_LABELS = {"unknown", "undefined"}

# K12: item_static'te bulunmaması gereken (işlemden türeyen) sütunlar -- defensive guard
FORBIDDEN_ITEM_STATIC_COLUMNS = {
    "first_seen", "age_days", "n_train", "n_last7", "n_last14", "n_last28",
    "price_mean", "price_last28", "rel_price", "is_warm", "price",
}

# Aşama 1 madde 4: cust_static'te kullanılmayacak sütunlar
EXCLUDED_CUSTOMER_COLUMNS = {"postal_code", "FN", "Active"}


# ---------------------------------------------------------------------------
# Aşama 2 sabitleri. Kaynak: belge Bölüm 2.1 (K3, K4), 2.2 (pencereler), 2.3
# (hedef tanımı), 2.4 (K13), 7.2 (beklenen büyüklükler), 11 (şemalar).
# ---------------------------------------------------------------------------

# K4: ord_key = ((article_id * 2654435761) + int(customer_id[:8], 16)) mod 2^32
ORD_KEY_MULT = 2_654_435_761
ORD_KEY_MOD = 2**32

DATA_END_DATE = "2020-09-22"  # Bölüm 1: verinin son günü

# Bölüm 2.2: (cut, end). Eğitim = date < cut; hedef = cut <= date <= end.
# test için eğitim = train + val, yani zaten 2020-09-16 öncesi her şey.
WINDOWS = {
    "cv1": ("2020-08-26", "2020-09-01"),
    "cv2": ("2020-09-02", "2020-09-08"),
    "val": ("2020-09-09", "2020-09-15"),
    "test": ("2020-09-16", "2020-09-22"),
}


def _kaydir(pencereler: dict, gun: int) -> dict:
    from datetime import date, timedelta
    k = lambda s: (date.fromisoformat(s) - timedelta(days=gun)).isoformat()  # noqa: E731
    return {w: (k(c), k(e)) for w, (c, e) in pencereler.items()}


# v1.8: birincil test haftası 2019 (hiç görülmemiş). Dört pencere 364 gün (52 hafta) geri kaydırılır: haftanın günü
# aynı kalır. Ayar ve `ana` yalnızca 2020 paketleriyle; 2019 paketinden yalnızca test penceresi kullanılır.
WINDOWS_2019 = _kaydir(WINDOWS, 364)
DONEMLER = {"2020": WINDOWS, "2019": WINDOWS_2019}
DONEM_EKI = {"2020": "", "2019": "-2019"}          # stage2 klasörü {tier}{ek}, paket {sample_id}{ek}
R2_W_2019 = 14                                     # 2019 paketinde W yeniden seçilmez (2020 val'in seçimi)

# K13 "son N gün": day_idx = (cut - date) gün, eğitimde day_idx >= 1.
# "son 7 gün" = cut-7 .. cut-1 = day_idx 1..7 (<= 7).
LAST_N_DAYS = (7, 14, 28)
PRICE_LAST_DAYS = 28

# K13 belirsizlikleri -- belge pinlemiyor, burada bilinçli seçim (bkz. AGENTS.md):
# "ürün tipi" = K12'deki kod sütunu product_type_no (132 kod; product_type_name 131
# benzersiz değer, bir isim iki koda karşılık geliyor).
ITEM_TYPE_COL = "product_type_no"
# Tip ortalaması: tipin eğitim dönemindeki OLAY fiyatlarının ortalaması (olay ağırlıklı).
# Tipin hiç eğitim satışı yoksa: tüm eğitim olaylarının fiyat ortalaması.
# rel_price = price_mean / tip ortalaması.
# price_last28: son 28 günde satışı yoksa price_mean (yedekli) kullanılır.

# Bölüm 7.2 beklenen büyüklükler (%20 paketi, "tahmin, ölçülmemiştir").
# %5'ten fazla sapma açıklanmadan ilerlenmez.
EXPECTED_V1 = {
    "n_raw_rows": 6_400_000,           # örneklem müşterilerinin ham işlem satırı
    "n_events": 5_800_000,             # K3 birleştirmeden sonra
    "test_target_plus_new": 13_800,    # test haftası alışveriş yapan müşteri (yeni müşteriler DAHİL)
    "test_warm_pool": 100_000,         # test penceresi sıcak havuzu
}
EXPECTED_DEVIATION = 0.05

# Aşama 4 hash'lerinde float sütunlar bu kadar ondalığa yuvarlanır (float32/64 ve
# toplama sırası farkları hash'i bozmasın diye).
HASH_FLOAT_DECIMALS = 4
