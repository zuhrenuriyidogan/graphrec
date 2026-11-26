"""Aşama 2 birim testleri: elle kurulmuş minik vakalar (K3, K4, K13, Bölüm 2.3)."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from hm_pipeline.events import build_events, events_stats
from hm_pipeline.windows import build_blocks_train, build_item_dyn, build_targets

CUT, END = "2020-09-16", "2020-09-22"
A = "a" * 8 + "0" * 56  # customer_id'ler (ilk 8 hex hane ord_key'e girer)
B = "b" * 8 + "0" * 56
C = "c" * 8 + "0" * 56


def item_index() -> pl.DataFrame:
    return pl.DataFrame({"item_idx": [0, 1, 2, 3], "article_id": [100, 200, 300, 400]}).with_columns(
        pl.col("item_idx").cast(pl.UInt32)
    )


def item_static() -> pl.DataFrame:
    # 0,1 aynı tip (10); 2 tip 20; 3 tip 30 (tipte hiç satış yok)
    return pl.DataFrame({"item_idx": [0, 1, 2, 3], "product_type_no": [10, 10, 20, 30]})


def sample() -> pl.DataFrame:
    return pl.DataFrame(
        {"cust_idx": [0, 1, 2], "customer_id": [A, B, C], "bucket": [0, 0, 0]}
    ).with_columns(pl.col("cust_idx").cast(pl.UInt32))


def tx(rows) -> pl.LazyFrame:
    return pl.DataFrame(
        rows, schema=["t_dat", "customer_id", "article_id", "price", "sales_channel_id"], orient="row"
    ).lazy()


def base_rows():
    return [
        # A: geçmiş 09-01 (100), 09-09 (200, 300) -> son sepet {1, 2}
        ("2020-09-01", A, 100, 0.10, 2),
        ("2020-09-09", A, 200, 0.20, 2),
        ("2020-09-09", A, 300, 0.30, 1),
        ("2020-09-09", A, 300, 0.50, 2),  # aynı gün tekrar -> tek olay, price ort=0.40, channel=1
        # A: hedef penceresi -- ilk gün 09-17 {100, 400}, sonraki gün 09-20 hedef değil
        ("2020-09-17", A, 100, 0.10, 2),
        ("2020-09-17", A, 400, 0.90, 2),
        ("2020-09-20", A, 200, 0.20, 2),
        # B: yalnızca pencerede -> new_customer, hedefe girmez
        ("2020-09-18", B, 100, 0.10, 2),
        # C: yalnızca geçmiş (cut-8 = 09-08 ve cut-7 = 09-09)
        ("2020-09-08", C, 100, 0.30, 2),
        ("2020-09-09", C, 100, 0.50, 2),
    ]


@pytest.fixture
def built():
    events, n_raw = build_events(tx(base_rows()), sample(), item_index())
    blocks = build_blocks_train(events, CUT)
    dyn = build_item_dyn(blocks, item_static(), CUT)
    targets, st = build_targets(events, blocks, dyn, CUT, END)
    return events, n_raw, blocks, dyn, targets, st


def test_same_day_rows_merge_into_one_event(built):
    events, n_raw, *_ = built
    assert n_raw == 10
    assert events.height == 9
    row = events.filter((pl.col("cust_idx") == 0) & (pl.col("item_idx") == 2))
    assert row["n_rows"].item() == 2
    assert row["channel"].item() == 1
    assert row["price"].item() == pytest.approx(0.40, abs=1e-6)


def test_ord_key_formula():
    events, _ = build_events(tx([("2020-09-01", A, 200, 0.1, 2)]), sample(), item_index())
    expected = (200 * 2654435761 + int(A[:8], 16)) % 2**32
    assert events["ord_key"].item() == expected


def test_unmapped_article_stops():
    with pytest.raises(AssertionError):
        build_events(tx([("2020-09-01", A, 999, 0.1, 2)]), sample(), item_index())


def test_customers_outside_sample_are_dropped():
    other = "d" * 64
    events, n_raw = build_events(tx([("2020-09-01", other, 100, 0.1, 2)]), sample(), item_index())
    assert events.height == 0 and n_raw == 0


def test_blocks_train_cut_and_day_idx(built):
    _, _, blocks, *_ = built
    assert blocks["date"].max() < date(2020, 9, 16)
    c = blocks.filter(pl.col("cust_idx") == 2).sort("date")
    assert c["day_idx"].to_list() == [8, 7]


def test_n_last7_boundary_includes_day7_excludes_day8(built):
    _, _, _, dyn, *_ = built
    item0 = dyn.filter(pl.col("item_idx") == 0).row(0, named=True)
    # item 0: A 09-01 (day 15), C 09-08 (day 8), C 09-09 (day 7)
    assert item0["n_train"] == 3
    assert item0["n_last7"] == 1
    assert item0["n_last14"] == 2
    assert item0["n_last28"] == 3
    assert item0["first_seen"] == date(2020, 9, 1)
    assert item0["age_days"] == 15


def test_cold_item_price_falls_back_to_type_then_global(built):
    _, _, blocks, dyn, *_ = built
    item3 = dyn.filter(pl.col("item_idx") == 3).row(0, named=True)
    assert item3["n_train"] == 0 and item3["is_warm"] is False
    assert item3["first_seen"] is None and item3["age_days"] is None
    global_avg = blocks["price"].cast(pl.Float64).mean()
    assert item3["price_mean"] == pytest.approx(global_avg, rel=1e-5)  # tip 30'da satış yok
    assert item3["rel_price"] == pytest.approx(1.0, rel=1e-5)


def test_type_average_is_event_weighted(built):
    _, _, _, dyn, *_ = built
    # tip 10 olayları: item0 {0.10, 0.30, 0.50}, item1 {0.20} -> ort 0.275
    item1 = dyn.filter(pl.col("item_idx") == 1).row(0, named=True)
    assert item1["rel_price"] == pytest.approx(0.20 / 0.275, rel=1e-5)


def test_targets_first_day_only_and_flags(built):
    *_, targets, st = built
    assert targets["cust_idx"].unique().to_list() == [0]
    assert set(targets["item_idx"].to_list()) == {0, 3}  # 09-20'deki item 2 hedef değil
    assert targets["tdate"].unique().to_list() == [date(2020, 9, 17)]
    t = {r["item_idx"]: r for r in targets.iter_rows(named=True)}
    assert t[0]["is_repeat"] is True and t[0]["in_last_basket"] is False
    assert t[3]["is_repeat"] is False and t[3]["is_cold"] is True
    assert st["n_new_customer"] == 1
    assert st["n_cold_targets"] == 1


def test_in_last_basket():
    rows = base_rows() + [("2020-09-17", A, 200, 0.2, 2)]
    events, _ = build_events(tx(rows), sample(), item_index())
    blocks = build_blocks_train(events, CUT)
    dyn = build_item_dyn(blocks, item_static(), CUT)
    targets, _ = build_targets(events, blocks, dyn, CUT, END)
    r = targets.filter(pl.col("item_idx") == 1).row(0, named=True)
    assert r["in_last_basket"] is True and r["is_repeat"] is True


def test_events_stats_repeat(built):
    events, n_raw, *_ = built
    s = events_stats(events, n_raw)
    # çiftler: A-0 (2 gün), A-1 (2 gün), A-2, A-3, B-0, C-0 (2 gün) -> 6 çift, 3 tekrar
    assert s["n_pairs"] == 6
    assert s["repeat_pair_rate"] == pytest.approx(3 / 6)
    assert s["repeat_event_rate"] == pytest.approx((9 - 6) / 9)
