"""Aşama 2 orkestratörü: olay tablosu, pencereler (cv1/cv2/val/test), item_dyn, hedefler.

Girdi: Aşama 1 çıktıları (item_index, item_static, customer_sample_{tier}) ve ham
transactions_train.csv (Aşama 1'de sha256'sı doğrulanmış dosya).

Kullanım:
    python -m hm_pipeline.run_stage2 --data-dir ~/hm_data/raw --stage1-dir ~/hm_data/stage1 \\
        --out-dir ~/hm_data/stage2 --tier smoke
    python -m hm_pipeline.run_stage2 ... --tier v1

Çıktı düzeni (Bölüm 7.2): {out_dir}/{tier}/events.parquet, events_stats.txt,
{cv1,cv2,val,test}/{blocks_train,targets,item_dyn}.parquet, window_stats.json,
config_hm_v1.json (yalnızca `stage2` anahtarı altında).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

from .config import (
    EXPECTED_DEVIATION,
    EXPECTED_V1,
    HASH_FLOAT_DECIMALS,
    DONEM_EKI,
    DONEMLER,
    TRANSACTIONS_FILE,
)
from .download import write_config_fragment
from .events import build_events, events_stats
from .fingerprint import content_hash, short_hash
from .windows import build_blocks_train, build_item_dyn, build_targets


def _decoded(df: pl.DataFrame, sample: pl.DataFrame) -> pl.DataFrame:
    """Hash için cust_idx -> customer_id (cust_idx atanma sırası K5'te pinli değil);
    float sütunlar HASH_FLOAT_DECIMALS ondalığa yuvarlanır ve Float64 yazılır."""
    out = df
    if "cust_idx" in df.columns:
        out = (
            df.join(sample.select(pl.col("cust_idx").cast(pl.Int32), "customer_id"), on="cust_idx", how="left")
            .drop("cust_idx")
        )
    floats = [c for c, t in out.schema.items() if t in (pl.Float32, pl.Float64)]
    return out.with_columns([pl.col(c).cast(pl.Float64).round(HASH_FLOAT_DECIMALS) for c in floats])


def stage2_hashes(
    events: pl.DataFrame, per_window: dict[str, dict[str, pl.DataFrame]], sample: pl.DataFrame
) -> dict[str, str]:
    h = {
        "events_hash": content_hash(
            _decoded(events, sample),
            sort_by=["customer_id", "item_idx", "date"],
            columns=["customer_id", "item_idx", "date", "price", "channel", "ord_key", "n_rows"],
        )
    }
    for w, t in per_window.items():
        h[f"blocks_hash_{w}"] = content_hash(
            _decoded(t["blocks_train"], sample),
            sort_by=["customer_id", "item_idx", "date"],
            columns=["customer_id", "item_idx", "date", "day_idx", "ord_key", "price"],
        )
        h[f"target_hash_{w}"] = content_hash(
            _decoded(t["targets"], sample),
            sort_by=["customer_id", "item_idx"],
            columns=["customer_id", "item_idx", "tdate", "is_repeat", "is_cold", "in_last_basket"],
        )
        h[f"item_dyn_hash_{w}"] = content_hash(_decoded(t["item_dyn"], sample), sort_by=["item_idx"])
        h[f"pool_hash_{w}"] = content_hash(
            t["item_dyn"].filter(pl.col("is_warm")).select("item_idx"), sort_by=["item_idx"]
        )
    return h


def check_expected(ev_stats: dict, win_stats: dict, accept_deviation: bool) -> dict:
    """Bölüm 7.2: %20 paketi için %5'ten fazla sapma açıklanmadan ilerlenmez.
    `test_target_plus_new`: belgedeki ≈13.800 yeni müşterileri DAHİL sayar
    (targets yeni müşterileri dışarıda bırakır, ≈12.700)."""
    t = win_stats["test"]
    observed = {
        "n_raw_rows": ev_stats["n_raw_rows"],
        "n_events": ev_stats["n_events"],
        "test_target_plus_new": t["n_target_customers"] + t["n_new_customer"],
        "test_warm_pool": t["warm_pool_size"],
    }
    report = {}
    bad = []
    for k, exp in EXPECTED_V1.items():
        dev = (observed[k] - exp) / exp
        report[k] = {"expected": exp, "observed": observed[k], "deviation": round(dev, 4)}
        if abs(dev) > EXPECTED_DEVIATION:
            bad.append(f"{k}: beklenen≈{exp}, gerçek={observed[k]}, sapma={dev:+.1%}")
    for k, v in report.items():
        print(f"[Bölüm 7.2] {k}: beklenen≈{v['expected']}, gerçek={v['observed']}, sapma={v['deviation']:+.1%}")
    if bad and not accept_deviation:
        sys.exit(
            "Bölüm 7.2: %5'ten fazla sapma, nedeni açıklanmadan ilerlenmez:\n  " + "\n  ".join(bad)
            + "\nNeden açıklandıysa --accept-deviation ile yeniden çalıştırın (özet.md'ye yazın)."
        )
    return report


def run(data_dir: Path, stage1_dir: Path, out_root: Path, tier: str, accept_deviation: bool,
        donem: str = "2020") -> None:
    """donem "2019" (v1.8): pencereler 364 gün geri kaydırılır, çıktı {tier}-2019 klasörüne. Olaylar aynıdır."""
    WINDOWS = DONEMLER[donem]
    out_dir = out_root / f"{tier}{DONEM_EKI[donem]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    item_index = pl.read_parquet(stage1_dir / "item_index.parquet")
    item_static = pl.read_parquet(stage1_dir / "item_static.parquet")
    sample = pl.read_parquet(stage1_dir / f"customer_sample_{tier}.parquet")
    transactions = pl.scan_csv(data_dir / TRANSACTIONS_FILE)

    events, n_raw = build_events(transactions, sample, item_index)
    events.write_parquet(out_dir / "events.parquet")
    ev_stats = events_stats(events, n_raw)
    (out_dir / "events_stats.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in ev_stats.items()) + "\n"
    )
    print(f"[K3/K4] events: {ev_stats['n_events']} olay ({n_raw} ham satır, "
          f"kayıp %{ev_stats['merge_loss_rate'] * 100:.2f}), "
          f"tekrar çifti oranı %{ev_stats['repeat_pair_rate'] * 100:.2f}, "
          f"müşteri başına medyan {ev_stats['events_per_customer_median']}")

    per_window: dict[str, dict[str, pl.DataFrame]] = {}
    win_stats: dict[str, dict] = {}
    prev_rows = -1
    for w, (cut, end) in WINDOWS.items():
        blocks = build_blocks_train(events, cut)
        if blocks.height < prev_rows:
            raise AssertionError("blocks_train pencereler arasında iç içe değil (cv1 ⊂ cv2 ⊂ val ⊂ test)")
        prev_rows = blocks.height
        item_dyn = build_item_dyn(blocks, item_static, cut)
        targets, st = build_targets(events, blocks, item_dyn, cut, end)

        wdir = out_dir / w
        wdir.mkdir(exist_ok=True)
        blocks.write_parquet(wdir / "blocks_train.parquet")
        item_dyn.write_parquet(wdir / "item_dyn.parquet")
        targets.write_parquet(wdir / "targets.parquet")
        per_window[w] = {"blocks_train": blocks, "item_dyn": item_dyn, "targets": targets}
        win_stats[w] = st
        flag = "  <-- n_cold_targets < 300 (R5: T2 için pencere havuzlama)" if st["n_cold_targets"] < 300 else ""
        print(f"[{w}] cut={cut} blocks={st['n_blocks_train_rows']} hedef müşteri={st['n_target_customers']} "
              f"yeni müşteri={st['n_new_customer']} hedef satır={st['n_target_rows']} "
              f"is_repeat=%{st['is_repeat_rate'] * 100:.2f} is_cold=%{st['is_cold_rate'] * 100:.2f} "
              f"n_cold_targets={st['n_cold_targets']} sıcak havuz={st['warm_pool_size']}{flag}")

    (out_dir / "window_stats.json").write_text(json.dumps(win_stats, indent=2, ensure_ascii=False))

    # §7.2 beklenen büyüklükler yalnızca 2020 pencereleri için yazılmıştır; 2019'da gerçek boyutlar raporlanır
    expected_report = check_expected(ev_stats, win_stats, accept_deviation) if tier == "v1" and donem == "2020" else None

    hashes = stage2_hashes(events, per_window, sample)
    fingerprints = {k: short_hash(v) for k, v in hashes.items() if k.startswith("target_hash_")}
    for k, v in hashes.items():
        print(f"[Aşama 4 madde 2] {k} = {v} (kısa: {short_hash(v)})")

    stage1_cfg = stage1_dir / "config_hm_v1.json"
    data_version = json.loads(stage1_cfg.read_text()).get("data_version") if stage1_cfg.exists() else None
    write_config_fragment(
        out_dir / "config_hm_v1.json",
        {
            "stage2": {
                "tier": tier,
                "donem": donem,
                "data_version": data_version,
                "windows": {w: {"cut": c, "end": e} for w, (c, e) in WINDOWS.items()},
                "events_stats": ev_stats,
                "window_stats": win_stats,
                "expected_check": expected_report,
                "target_fingerprints": fingerprints,
                "content_hashes": hashes,
            }
        },
    )
    print(f"[Aşama 2] Bitti: {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="HM Aşama 2: olaylar, pencereler, item_dyn, hedefler")
    p.add_argument("--data-dir", type=Path, required=True, help="data/raw/transactions_train.csv'yi içeren kök")
    p.add_argument("--stage1-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tier", choices=["smoke", "tune", "v1", "full"], default="smoke")
    p.add_argument("--accept-deviation", action="store_true",
                   help="Bölüm 7.2 sapması açıklandıysa devam et")
    p.add_argument("--donem", choices=list(DONEMLER), default="2020",
                   help="2019: birincil test haftası için 364 gün geri kaydırılmış pencereler (v1.8)")
    a = p.parse_args()
    run(a.data_dir, a.stage1_dir, a.out_dir, a.tier, a.accept_deviation, a.donem)


if __name__ == "__main__":
    main()
