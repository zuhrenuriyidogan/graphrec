"""Aşama 4 birim testleri: sentetik paket üzerinde sızıntı denetimi + enjeksiyon testi,
bayraklar (10+ elle kurulmuş vaka), ord_key determinizmi, pencere sınırları, hash fonksiyonu."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from hm_pipeline import sizinti_denetimi as sd
from hm_pipeline.events import build_events
from hm_pipeline.fingerprint import content_hash
from hm_pipeline.item_tables import build_item_index, build_item_static
from hm_pipeline.run_stage2 import run as run_stage2
from hm_pipeline.windows import build_blocks_train, build_item_dyn, build_targets


def cid(prefix: str, fill: str) -> str:
    return prefix + fill * 56


A, B, C, D = cid("00000000", "a"), cid("00000001", "b"), cid("00000002", "c"), cid("00000003", "d")
OUTSIDER = cid("000003e7", "e")  # bucket 999: hiçbir örneklemde değil

ARTICLE_IDS = [100, 200, 300, 400, 500, 600]  # 600 hiç satılmaz


def articles_df() -> pl.DataFrame:
    rows = []
    for i, aid in enumerate(ARTICLE_IDS):
        unknown = aid == 600
        rows.append({
            "article_id": aid,
            "product_type_no": -1 if unknown else 250 + i % 2,
            "product_type_name": "Unknown" if unknown else f"type{i % 2}",
            "product_group_name": "Unknown" if unknown else "Garment",
            "graphical_appearance_no": 1, "graphical_appearance_name": "Solid",
            "colour_group_code": 9, "colour_group_name": "Black",
            "perceived_colour_value_id": 4, "perceived_colour_value_name": "Dark",
            "perceived_colour_master_id": 5, "perceived_colour_master_name": "Black",
            "department_no": 1, "department_name": "d",
            "index_code": "A", "index_name": "i",
            "index_group_no": 1, "index_group_name": "ig",
            "section_no": 1, "section_name": "s",
            "garment_group_no": 1002, "garment_group_name": "Jersey",
            "detail_desc": f"desc {aid}",
        })
    return pl.DataFrame(rows)


TX = [
    # A: geçmiş + her pencerede alışveriş (cv1 ve val hedefleri tekrar alım)
    ("2019-01-10", A, 100, 0.10, 2), ("2020-08-20", A, 200, 0.20, 2),
    ("2020-08-27", A, 100, 0.10, 2), ("2020-09-03", A, 300, 0.30, 1),
    ("2020-09-10", A, 200, 0.20, 2), ("2020-09-17", A, 400, 0.40, 2),
    # B
    ("2020-08-01", B, 300, 0.30, 2), ("2020-08-28", B, 500, 0.50, 2),
    ("2020-09-04", B, 300, 0.30, 2), ("2020-09-12", B, 100, 0.10, 1),
    ("2020-09-18", B, 300, 0.30, 2), ("2020-09-18", B, 300, 0.35, 1),
    ("2020-09-09", B, 200, 0.20, 2),  # test kesiminden tam 7 gün önce (day_idx = 7 sınırı)
    # C: yalnızca test haftasında -> new_customer
    ("2020-09-19", C, 200, 0.20, 2),
    # örneklem dışı müşteri
    ("2020-09-17", OUTSIDER, 100, 0.10, 2),
]


@pytest.fixture(scope="module")
def synthetic_package(tmp_path_factory):
    root = tmp_path_factory.mktemp("pkg")
    raw = root / "raw" / "data" / "raw"
    raw.mkdir(parents=True)
    arts = articles_df()
    arts.write_csv(raw / "articles.csv")
    pl.DataFrame({"customer_id": [A, B, C, D, OUTSIDER], "age": [30, 40, None, 25, 50]}).write_csv(raw / "customers.csv")
    pl.DataFrame(TX, schema=["t_dat", "customer_id", "article_id", "price", "sales_channel_id"], orient="row") \
        .write_csv(raw / "transactions_train.csv")

    s1 = root / "stage1"
    s1.mkdir()
    lazy = arts.lazy()
    item_index = build_item_index(lazy)
    item_index.write_parquet(s1 / "item_index.parquet")
    build_item_static(lazy, item_index).write_parquet(s1 / "item_static.parquet")
    for tier in ["smoke", "tune", "v1"]:  # A..D bucket 0..3: üç kademede de aynı
        pl.DataFrame({"customer_id": [A, B, C, D]}).sort("customer_id").with_row_index("cust_idx") \
            .with_columns(pl.lit(0, pl.Int64).alias("bucket")).write_parquet(s1 / f"customer_sample_{tier}.parquet")

    s2 = root / "stage2"
    run_stage2(root / "raw", s1, s2, "v1", accept_deviation=True)
    return root / "raw", s1, s2


@pytest.fixture
def small_n_items(monkeypatch):
    monkeypatch.setattr(sd, "N_ITEMS", len(ARTICLE_IDS))


def _load(synthetic_package):
    raw, s1, s2 = synthetic_package
    pkg = sd.load_package(raw, s1, s2, "v1")
    ref = sd.build_reference(raw, pkg, pl.read_parquet(s1 / "item_index.parquet"))
    return pkg, ref


def test_clean_package_passes_checks_1_to_25(synthetic_package, small_n_items):
    pkg, ref = _load(synthetic_package)
    res = sd.run_checks(pkg, ref, list(range(1, 26)))
    failed = {i: d for i, (s, d) in res.items() if s != sd.PASS}
    assert not failed, failed


def test_stage3_checks_are_pending_not_passed(synthetic_package, small_n_items, monkeypatch):
    """Aşama 3 fonksiyonları bulunamazsa 26-29 BEKLEMEDE (asla GEÇTİ değil)."""
    monkeypatch.setattr(sd, "STAGE3_FUNCS", {"top_k": "_yok_topk", "score_frame": "_yok_score"})
    pkg, ref = _load(synthetic_package)
    res = sd.run_checks(pkg, ref, [26, 27, 28, 29])
    assert all(s == sd.PENDING for s, _ in res.values())


def test_every_injection_is_caught_by_its_designated_check(synthetic_package, small_n_items):
    pkg, ref = _load(synthetic_package)
    rows, ok = sd.injection_test(pkg, ref)
    assert len(rows) >= 10
    assert ok, [r for r in rows if not r["caught"]]


def test_report_never_claims_publishable_with_pending():
    res = {i: (sd.PASS, "") for i in range(1, 27)} | {i: (sd.PENDING, "") for i in range(27, 30)}
    text = sd.format_report("v1", res)
    assert "YAYINLANAMAZ" in text and "3 beklemede" in text


# --------------------------------------------------------------------------------------
# Bayraklar: elle kurulmuş vakalar (cut = 2020-09-16, end = 2020-09-22)
# geçmiş satırları (gün, ürün) ve pencere satırları (gün, ürün) -> beklenen hedef bayrakları
# --------------------------------------------------------------------------------------
CUT, END = "2020-09-16", "2020-09-22"
X = cid("00000004", "f")
FLAG_CASES = [
    # ad, geçmiş, pencere, {ürün: (is_repeat, in_last_basket, is_cold)}
    ("tek yeni ürün (eğitimde satılmamış -> cold)", [("09-01", 100)], [("09-17", 200)], {1: (False, False, True)}),
    ("yeni ama sıcak ürün", [("09-01", 100)], [("09-17", 400)], {3: (False, False, False)}),
    ("son sepetteki ürün tekrar", [("09-01", 100)], [("09-17", 100)], {0: (True, True, False)}),
    ("eski sepetteki ürün tekrar", [("08-01", 100), ("09-01", 200)], [("09-17", 100)], {0: (True, False, False)}),
    ("son sepet 2 ürün, biri alınıyor", [("09-01", 100), ("09-01", 200)], [("09-17", 200)], {1: (True, True, False)}),
    ("cold ürün (eğitimde hiç satılmamış)", [("09-01", 100)], [("09-17", 600)], {5: (False, False, True)}),
    ("ilk gün 2 ürün", [("09-01", 100)], [("09-17", 100), ("09-17", 200)],
     {0: (True, True, False), 1: (False, False, True)}),
    ("yalnızca ilk gün hedef", [("09-01", 100)], [("09-17", 400), ("09-19", 300)], {3: (False, False, False)}),
    ("aynı gün aynı ürün 2 satır", [("09-01", 100)], [("09-18", 400), ("09-18", 400)], {3: (False, False, False)}),
    ("son geçmiş günü cut-1", [("09-15", 300)], [("09-16", 300)], {2: (True, True, False)}),
    ("pencere son günü", [("09-01", 100)], [("09-22", 100)], {0: (True, True, False)}),
    ("kesim öncesi son gün hedef değil", [("09-01", 100), ("09-15", 400)], [("09-20", 100)], {0: (True, False, False)}),
    ("geçmiş yok -> hedef yok", [], [("09-17", 100)], {}),
    ("pencerede alışveriş yok", [("09-01", 100)], [], {}),
]


@pytest.mark.parametrize("name,hist,win,expected", FLAG_CASES, ids=[c[0] for c in FLAG_CASES])
def test_target_flags(name, hist, win, expected):
    rows = [(f"2020-{d}", X, aid, 0.1, 2) for d, aid in hist + win]
    rows.append(("2019-06-01", A, 400, 0.1, 2))  # başka müşteri: ürün 400 sıcak
    tx = pl.DataFrame(rows, schema=["t_dat", "customer_id", "article_id", "price", "sales_channel_id"], orient="row").lazy()
    sample = pl.DataFrame({"cust_idx": [0, 1], "customer_id": [A, X], "bucket": [0, 4]}) \
        .with_columns(pl.col("cust_idx").cast(pl.UInt32))
    item_index = pl.DataFrame({"item_idx": list(range(6)), "article_id": ARTICLE_IDS}) \
        .with_columns(pl.col("item_idx").cast(pl.UInt32))
    static = pl.DataFrame({"item_idx": list(range(6)), "product_type_no": [1] * 6})
    events, _ = build_events(tx, sample, item_index)
    blocks = build_blocks_train(events, CUT)
    dyn = build_item_dyn(blocks, static, CUT)
    targets, _ = build_targets(events, blocks, dyn, CUT, END)
    got = {r["item_idx"]: (r["is_repeat"], r["in_last_basket"], r["is_cold"])
           for r in targets.filter(pl.col("cust_idx") == 1).iter_rows(named=True)}
    assert got == expected


# --------------------------------------------------------------------------------------
# ord_key determinizmi, pencere sınırları, hash fonksiyonu
# --------------------------------------------------------------------------------------
def test_ord_key_deterministic_and_independent_of_row_order():
    rows = [("2020-09-01", A, a, 0.1, 2) for a in ARTICLE_IDS[:5]]
    sample = pl.DataFrame({"cust_idx": [0], "customer_id": [A], "bucket": [0]}).with_columns(pl.col("cust_idx").cast(pl.UInt32))
    item_index = pl.DataFrame({"item_idx": list(range(6)), "article_id": ARTICLE_IDS}).with_columns(pl.col("item_idx").cast(pl.UInt32))
    mk = lambda r: pl.DataFrame(r, schema=["t_dat", "customer_id", "article_id", "price", "sales_channel_id"], orient="row").lazy()
    e1, _ = build_events(mk(rows), sample, item_index)
    e2, _ = build_events(mk(rows[::-1]), sample, item_index)
    assert e1.sort("item_idx")["ord_key"].to_list() == e2.sort("item_idx")["ord_key"].to_list()
    for aid, key in zip(ARTICLE_IDS, e1.sort("item_idx")["ord_key"].to_list()):
        assert key == (aid * 2654435761 + int(A[:8], 16)) % 2**32


def test_window_boundaries():
    ev = pl.DataFrame({
        "cust_idx": [0, 0, 0], "item_idx": [0, 1, 2],
        "date": [date(2020, 9, 15), date(2020, 9, 16), date(2020, 9, 22)],
        "ord_key": [1, 2, 3], "price": [0.1, 0.1, 0.1],
    }).with_columns(pl.col("cust_idx").cast(pl.Int32), pl.col("item_idx").cast(pl.Int32),
                    pl.col("ord_key").cast(pl.UInt32), pl.col("price").cast(pl.Float32))
    b = build_blocks_train(ev, "2020-09-16")
    assert b["date"].to_list() == [date(2020, 9, 15)]  # cut günü eğitimde değil
    assert b["day_idx"].to_list() == [1]


def test_content_hash_ignores_row_order_and_writer(tmp_path):
    df = pl.DataFrame({"k": [3, 1, 2], "v": ["c", None, "b"]})
    h = content_hash(df, sort_by=["k"])
    assert content_hash(df.reverse(), sort_by=["k"]) == h
    p = tmp_path / "x.parquet"
    df.write_parquet(p, compression="zstd", row_group_size=1)
    assert content_hash(pl.read_parquet(p), sort_by=["k"]) == h
    assert content_hash(df, sort_by=["k"], null_value="UNKNOWN") != h


# --------------------------------------------------------------------------------------
# Kontroller 26-29: Aşama 3 sözleşmesine uyan örnek (doğru ve hatalı) uygulamalarla
# --------------------------------------------------------------------------------------
def toy_top_k(scores: pl.DataFrame, k: int = 20, use_tie_key: bool = True) -> pl.DataFrame:
    df = scores.with_columns(((pl.col("item_idx").cast(pl.Int64) * 2654435761) % 2**32).alias("tk"))
    order = ["cust_idx", "score", "tk"] if use_tie_key else ["cust_idx", "score", "item_idx"]
    return (df.sort(order, descending=[False, True, False])
            .with_columns((pl.int_range(pl.len()).over("cust_idx") + 1).alias("rank"))
            .filter(pl.col("rank") <= k).select("cust_idx", "rank", "item_idx", "score"))


def toy_score_frame(preds: pl.DataFrame, relevant: pl.DataFrame, ndcg_bug: bool = False) -> pl.DataFrame:
    rel = {c: set(i) for c, i in relevant.group_by("cust_idx").agg(pl.col("item_idx")).iter_rows()}
    ranked = {c: i for c, i in preds.sort("cust_idx", "rank").group_by("cust_idx", maintain_order=True)
              .agg(pl.col("item_idx")).iter_rows()}
    rows = []
    for c, r in rel.items():
        m = sd.brute_force_metrics(ranked[c], r)
        if ndcg_bug:
            m["ndcg@10"] = m["recall@10"]
        rows.append({"cust_idx": c} | m)
    return pl.DataFrame(rows)


def test_stage3_checks_pass_with_correct_implementation(synthetic_package, small_n_items):
    pkg, ref = _load(synthetic_package)
    ref.stage3 = {"top_k": toy_top_k, "score_frame": toy_score_frame}
    res = sd.run_checks(pkg, ref, [26, 27, 28, 29])
    assert all(s == sd.PASS for s, _ in res.values()), res


def test_stage3_checks_catch_buggy_implementations(synthetic_package, small_n_items):
    pkg, ref = _load(synthetic_package)
    ref.stage3 = {"top_k": lambda s, k=20: toy_top_k(s, k, use_tie_key=False),
                  "score_frame": lambda p, r: toy_score_frame(p, r, ndcg_bug=True)}
    res = sd.run_checks(pkg, ref, [26, 27])
    assert res[26][0] == sd.FAIL and res[27][0] == sd.FAIL, res


def test_brute_force_metrics_hand_case():
    m = sd.brute_force_metrics([5, 1, 7] + list(range(100, 117)), {1, 7, 9})
    assert m["recall@5"] == pytest.approx(2 / 3)
    assert m["hitrate@10"] == 1.0 and m["mrr@10"] == 0.5
    import math
    assert m["ndcg@5"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3) + 1 / math.log2(4)))


def test_stage3_modules_pass_checks_26_to_29(synthetic_package, small_n_items):
    """Repodaki gerçek Aşama 3 dosyaları (topk_helper_hm, score_predictions_hm) sözleşmeye uyuyor."""
    import score_predictions_hm
    import topk_helper_hm

    pkg, ref = _load(synthetic_package)
    ref.stage3 = {"top_k": topk_helper_hm.top_k, "score_frame": score_predictions_hm.score_frame}
    res = sd.run_checks(pkg, ref, [26, 27, 28, 29])
    assert all(s == sd.PASS for s, _ in res.values()), res


def test_rec_eval_fast_matches_one():
    """Aşama 3 madde 2: metrics_fast ile metrics_one aynı (1e-12)."""
    import random as _r
    from rec_eval_hm import METRIC_COLS, metrics_fast, metrics_one

    rng = _r.Random(3)
    preds, rel, ranked, relsets = [], [], {}, {}
    for c in range(200):
        items = rng.sample(range(60), 20)
        ranked[c] = items
        relsets[c] = set(rng.sample(range(60), rng.randint(1, 25)))
        preds += [(c, r + 1, it) for r, it in enumerate(items)]
        rel += [(c, it) for it in relsets[c]]
    p = pl.DataFrame(preds, schema=["cust_idx", "rank", "item_idx"], orient="row")
    r = pl.DataFrame(rel, schema=["cust_idx", "item_idx"], orient="row")
    for row in metrics_fast(p, r).iter_rows(named=True):
        one = metrics_one(ranked[row["cust_idx"]], relsets[row["cust_idx"]])
        assert all(abs(one[m] - row[m]) <= 1e-12 for m in METRIC_COLS)


def test_refs_history_front_masks_then_truncates():
    """K38 R3/R4: geçmiş ürünler popülerliğe göre (eşitlikte tie_key), maskeliler çıkarılıp sonra kesilir."""
    from types import SimpleNamespace

    from hm_pipeline.refs import history_front

    wd = SimpleNamespace(hist=pl.DataFrame({"cust_idx": [1, 1, 1, 1], "item_idx": [10, 11, 12, 13]},
                                           schema={"cust_idx": pl.Int32, "item_idx": pl.Int32}))
    scores = pl.DataFrame({"item_idx": [10, 11, 12, 13], "s": [5.0, 9.0, 7.0, 7.0]},
                          schema={"item_idx": pl.Int32, "s": pl.Float64})
    tk = lambda i: (i * 2654435761) % 2**32
    tied = sorted([12, 13], key=tk)
    assert history_front(wd, scores, [1], {}, None)[1] == [11, *tied, 10]
    assert history_front(wd, scores, [1], {1: {11}}, 2)[1] == tied  # maskeli 11 atlanır, 2 slot
