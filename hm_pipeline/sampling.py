"""K2: müşteri örneklemi. bucket = int(customer_id[:8], 16) % 1000.

%1: bucket<10 (hm-v1-smoke), %10: bucket<100 (hm-v1-tune),
%20: bucket<200 (hm-v1, ana deney), %100: bucket<1000 (hm-full, Aşama 12).
Alt kümeler iç içedir; etkinliğe göre seçim yapılmaz.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .config import BUCKET_MOD, SAMPLE_RATIO_TOLERANCE, SAMPLE_TIERS


def with_bucket(customers: pl.LazyFrame) -> pl.LazyFrame:
    return customers.with_columns(
        pl.col("customer_id")
        .str.slice(0, 8)
        .str.to_integer(base=16, strict=True)
        .mod(BUCKET_MOD)
        .alias("bucket")
    )


def build_samples(customers: pl.LazyFrame) -> dict[str, pl.DataFrame]:
    """Her kademe (`smoke`,`tune`,`v1`,`full`) için `cust_idx, customer_id, bucket` döndürür.

    `cust_idx`, örneklem içinde `customer_id`'ye göre artan sırayla 0..n-1 atanır
    (kademeler arasında bağımsız numaralandırma -- her paket kendi dosyasında ayrı yayınlanır).
    """
    with_b = with_bucket(customers).collect()
    n_full = with_b.height

    samples: dict[str, pl.DataFrame] = {}
    prev_tier_df: pl.DataFrame | None = None
    for tier, threshold in sorted(SAMPLE_TIERS.items(), key=lambda kv: kv[1]):
        tier_df = (
            with_b.filter(pl.col("bucket") < threshold)
            .sort("customer_id")
            .with_row_index("cust_idx")
            .select("cust_idx", "customer_id", "bucket")
        )
        if prev_tier_df is not None:
            inner = set(prev_tier_df["customer_id"]) - set(tier_df["customer_id"])
            if inner:
                raise AssertionError(
                    f"'{tier}' kademesi önceki kademeyi kapsamıyor (K2 iç içelik ihlali)"
                )
        samples[tier] = tier_df
        prev_tier_df = tier_df

    for tier, threshold in SAMPLE_TIERS.items():
        expected_ratio = threshold / BUCKET_MOD
        actual_ratio = samples[tier].height / n_full
        if abs(actual_ratio - expected_ratio) > SAMPLE_RATIO_TOLERANCE:
            raise AssertionError(
                f"'{tier}' örneklem oranı sapması çok büyük: beklenen={expected_ratio:.4f}, "
                f"gerçek={actual_ratio:.4f}, tolerans=±{SAMPLE_RATIO_TOLERANCE}"
            )
    return samples


def sample_vs_full_report(
    customers_with_age: pl.DataFrame, samples: dict[str, pl.DataFrame], tier: str = "v1"
) -> pl.DataFrame:
    """Aşama 1 madde 5: örneklemin yaş/üyelik dağılımını tam veriyle karşılaştırır.

    Not: ham `customers.csv`'de cinsiyet alanı yoktur; bu karşılaştırma kapsam dışıdır.
    """
    sample_ids = set(samples[tier]["customer_id"])
    full = customers_with_age
    sample = full.filter(pl.col("customer_id").is_in(sample_ids))

    def stats(df: pl.DataFrame, label: str) -> dict:
        return {
            "population": label,
            "n": df.height,
            "age_mean": df["age"].mean(),
            "age_median": df["age"].median(),
            "age_missing_rate": df["age"].is_null().mean(),
        }

    rows = [stats(full, "full"), stats(sample, tier)]
    # club_member_status null olabilir; polars join'de null==null varsayılan olarak
    # eşleşmez (nulls_equal=False), bu da null grubu için n_{tier}'i yanlışlıkla
    # null bırakırdı -- sentinel ile doldurup sonra geri çeviriyoruz.
    null_sentinel = "__NULL__"
    full_g = full.with_columns(pl.col("club_member_status").fill_null(null_sentinel))
    sample_g = sample.with_columns(pl.col("club_member_status").fill_null(null_sentinel))
    membership = (
        full_g.group_by("club_member_status")
        .len()
        .rename({"len": "n_full"})
        .join(
            sample_g.group_by("club_member_status").len().rename({"len": f"n_{tier}"}),
            on="club_member_status",
            how="left",
        )
        .with_columns(
            pl.when(pl.col("club_member_status") == null_sentinel)
            .then(None)
            .otherwise(pl.col("club_member_status"))
            .alias("club_member_status")
        )
        .with_columns(pl.col(f"n_{tier}").fill_null(0))
    )
    return pl.DataFrame(rows), membership


def write_samples(samples: dict[str, pl.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for tier, df in samples.items():
        df.write_parquet(out_dir / f"customer_sample_{tier}.parquet")
