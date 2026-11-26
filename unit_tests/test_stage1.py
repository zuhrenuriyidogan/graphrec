"""Aşama 1 modülleri için birim testleri (K5, K12, K2 ve 'Aşama 1 madde 4' davranışlarını
gerçek 6 GB veri seti olmadan doğrular)."""

from __future__ import annotations

import polars as pl
import pytest

from hm_pipeline.customer_tables import build_cust_static
from hm_pipeline.item_tables import build_item_index, build_item_static
from hm_pipeline.sampling import build_samples, sample_vs_full_report


def make_articles(n_cold: int = 1) -> pl.LazyFrame:
    """article_id'leri bilinçli olarak sırasız verir; item_idx'in article_id'ye göre
    yeniden sıralandığını doğrulamak için. Son `n_cold` ürün hiçbir işlemde kullanılmaz
    (cold ürün); yine de item_static'te yer almalı (K5)."""
    rows = [
        {
            "article_id": aid,
            "product_type_no": 10 + (aid % 3),
            "product_group_name": f"group_{aid % 2}",
            "graphical_appearance_no": 1,
            "colour_group_code": aid % 4,
            "perceived_colour_value_id": 1,
            "perceived_colour_master_id": 1,
            "department_no": 100,
            "index_code": "A",
            "index_group_no": 1,
            "section_no": 1,
            "garment_group_no": 1,
            "detail_desc": f"desc {aid}" if aid % 5 != 0 else None,
        }
        for aid in [103, 101, 105, 102, 104]
    ]
    return pl.DataFrame(rows).lazy()


def test_build_item_index_sorts_by_article_id_and_covers_cold():
    articles = make_articles()
    idx = build_item_index(articles)
    assert idx.height == 5
    assert idx.sort("item_idx")["article_id"].to_list() == [101, 102, 103, 104, 105]
    assert set(idx["item_idx"].to_list()) == set(range(5))


def test_build_item_static_has_no_transaction_derived_columns():
    articles = make_articles()
    idx = build_item_index(articles)
    static = build_item_static(articles, idx)
    assert static.height == 5
    assert static["item_idx"].n_unique() == 5
    forbidden = {"price", "n_train", "first_seen", "is_warm"}
    assert forbidden.isdisjoint(static.columns)
    # null kategori -> idx 0
    null_rows = static.filter(pl.col("detail_desc").is_null())
    assert null_rows.height >= 1


def test_build_item_static_categorical_idx_starts_at_zero_for_unknown():
    articles = pl.DataFrame(
        [
            {
                "article_id": 1,
                "product_type_no": None,
                "product_group_name": "g1",
                "graphical_appearance_no": 1,
                "colour_group_code": 1,
                "perceived_colour_value_id": 1,
                "perceived_colour_master_id": 1,
                "department_no": 1,
                "index_code": "A",
                "index_group_no": 1,
                "section_no": 1,
                "garment_group_no": 1,
                "detail_desc": "x",
            },
            {
                "article_id": 2,
                "product_type_no": 5,
                "product_group_name": "g1",
                "graphical_appearance_no": 1,
                "colour_group_code": 1,
                "perceived_colour_value_id": 1,
                "perceived_colour_master_id": 1,
                "department_no": 1,
                "index_code": "A",
                "index_group_no": 1,
                "section_no": 1,
                "garment_group_no": 1,
                "detail_desc": "y",
            },
        ]
    ).lazy()
    idx = build_item_index(articles)
    static = build_item_static(articles, idx)
    row_null = static.filter(pl.col("article_id") == 1)
    row_known = static.filter(pl.col("article_id") == 2)
    assert row_null["product_type_idx"].item() == 0
    assert row_known["product_type_idx"].item() == 1


def test_build_cust_static_excludes_forbidden_columns():
    customers = pl.DataFrame(
        {
            "customer_id": ["c1", "c2"],
            "age": [25, None],
            "club_member_status": ["ACTIVE", "ACTIVE"],
            "fashion_news_frequency": ["Regularly", "NONE"],
            "postal_code": ["xxx", "yyy"],
            "FN": [1.0, None],
            "Active": [1.0, None],
        }
    ).lazy()
    out = build_cust_static(customers)
    assert set(out.columns) == {
        "customer_id",
        "age",
        "age_missing",
        "club_member_status",
        "fashion_news_frequency",
    }
    assert out.filter(pl.col("customer_id") == "c2")["age_missing"].item() is True
    assert out.filter(pl.col("customer_id") == "c1")["age_missing"].item() is False


def _customer_id_for_bucket(bucket: int, suffix: str) -> str:
    return f"{bucket:08x}" + suffix.zfill(56)


def _uniform_customers(per_bucket: int = 2) -> pl.LazyFrame:
    rows = []
    for bucket in range(1000):
        for i in range(per_bucket):
            rows.append({"customer_id": _customer_id_for_bucket(bucket, str(i))})
    return pl.DataFrame(rows).lazy()


def test_build_samples_nesting_and_ratios():
    customers = _uniform_customers(per_bucket=2)
    samples = build_samples(customers)
    assert set(samples.keys()) == {"smoke", "tune", "v1", "full"}
    assert samples["full"].height == 2000
    assert samples["smoke"].height == 20  # bucket<10, 2 per bucket
    assert samples["tune"].height == 200  # bucket<100
    assert samples["v1"].height == 400  # bucket<200

    smoke_ids = set(samples["smoke"]["customer_id"])
    tune_ids = set(samples["tune"]["customer_id"])
    v1_ids = set(samples["v1"]["customer_id"])
    full_ids = set(samples["full"]["customer_id"])
    assert smoke_ids <= tune_ids <= v1_ids <= full_ids

    # cust_idx her kademe içinde 0..n-1 ve customer_id'ye göre artan sırada
    v1_sorted = samples["v1"].sort("cust_idx")
    assert v1_sorted["cust_idx"].to_list() == list(range(400))
    assert v1_sorted["customer_id"].to_list() == sorted(v1_ids)


def test_build_samples_raises_on_ratio_violation(monkeypatch):
    import hm_pipeline.sampling as sampling_mod

    # yalnızca bucket<10 dolu, diğer tüm bucket'lar boş -> oranlar tamamen bozuk
    rows = [{"customer_id": _customer_id_for_bucket(b, "0")} for b in range(10)]
    customers = pl.DataFrame(rows).lazy()
    with pytest.raises(AssertionError):
        sampling_mod.build_samples(customers)


def test_sample_vs_full_report_runs_and_excludes_gender():
    customers = _uniform_customers(per_bucket=2)
    samples = build_samples(customers)
    age_df = pl.DataFrame(
        {
            "customer_id": [r["customer_id"] for r in customers.collect().to_dicts()],
            "age": [30] * customers.collect().height,
            "club_member_status": ["ACTIVE"] * customers.collect().height,
        }
    )
    age_stats, membership_stats = sample_vs_full_report(age_df, samples, tier="v1")
    assert "gender" not in age_stats.columns
    assert age_stats.filter(pl.col("population") == "full")["n"].item() == 2000
    assert age_stats.filter(pl.col("population") == "v1")["n"].item() == 400
    assert membership_stats.height >= 1


def test_unknown_codes_and_labels_map_to_zero():
    """K12: articles.csv'de null yok; -1/'Unknown', 1001/'Unknown' ve 'Undefined' 0 almalı."""
    base = {
        "product_group_name": "Garment Upper body",
        "graphical_appearance_no": 1, "graphical_appearance_name": "Solid",
        "colour_group_code": 9, "colour_group_name": "Black",
        "perceived_colour_value_id": 4, "perceived_colour_value_name": "Dark",
        "perceived_colour_master_id": 5, "perceived_colour_master_name": "Black",
        "department_no": 1, "department_name": "d",
        "index_code": "A", "index_name": "i",
        "index_group_no": 1, "index_group_name": "ig",
        "section_no": 1, "section_name": "s",
        "garment_group_no": 1002, "garment_group_name": "Jersey Basic",
        "detail_desc": "x",
    }
    rows = [
        base | {"article_id": 1, "product_type_no": -1, "product_type_name": "Unknown",
                "product_group_name": "Unknown", "garment_group_no": 1001,
                "garment_group_name": "Unknown", "perceived_colour_value_id": 6,
                "perceived_colour_value_name": "Undefined", "perceived_colour_master_id": 14,
                "perceived_colour_master_name": "undefined"},
        base | {"article_id": 2, "product_type_no": 253, "product_type_name": "Vest top"},
        base | {"article_id": 3, "product_type_no": 252, "product_type_name": "Sweater"},
    ]
    articles = pl.DataFrame(rows).lazy()
    static = build_item_static(articles, build_item_index(articles)).sort("article_id")
    unk = static.row(0, named=True)
    for c in ["product_type_idx", "product_group_idx", "garment_group_idx",
              "perceived_colour_value_idx", "perceived_colour_master_idx"]:
        assert unk[c] == 0, c
    # bilinen kodlar 1'den başlar, kod sırasıyla (252 < 253)
    assert static["product_type_idx"].to_list() == [0, 2, 1]
    assert static["garment_group_idx"].to_list() == [0, 1, 1]
    assert "product_type_name" not in static.columns
