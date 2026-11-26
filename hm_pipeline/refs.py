"""Aşama 3 madde 4-5: eğitimsiz referanslar R1-R4 (K38) ve yeni müşteri raporu.

R1  popülerlik: eğitim dönemi toplam satış (item_dyn.n_train)
R2  son W gün popülerliği (item_dyn.n_last{W}); W ∈ {7, 14, 28}, `val` penceresinde
    next_distinct / T1 NDCG@10'a göre seçilir (eşitlikte küçük W) ve tüm pencerelerde kullanılır
R3  önce müşterinin kendi geçmiş ürünleri (kendi içinde R2 popülerliğine göre), sonra R2
R4  ilk 2 slot geçmiş (aynı sıra), kalan R2
Maskeler (K8) puanlayıcının tanımıyla: next_distinct = son sepet, new_item = tüm geçmiş.
Eşit skorda tie_key (K17). Top-20 `topk_helper_hm.topk_shared`, metrikler ve sert kurallar
`score_predictions_hm` ile (tek puanlayıcı, K18).

Yeni müşteriler (geçmişi yok, K11) ana kapsamda yoktur; yalnızca R1/R2 ile ayrı tabloda
(`refs_new_customer.csv`) raporlanır.

Kullanım (repo kökünden; Aşama 3 dosyaları kökte):
    python -m hm_pipeline.refs --stage1-dir ~/hm_data/stage1 --stage2-dir ~/hm_data/stage2 --tier v1
Çıktı: {stage2}/{tier}/refs/refs_{cv1,cv2,val,test}.csv, refs_new_customer.csv,
config_hm_v1.json["refs"] (seçilen W).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from rec_eval_hm import METRIC_COLS, metrics_fast, tie_key_expr
from score_predictions_hm import SCOPE_OF_POOL, TASKS, WindowData, score_predictions
from topk_helper_hm import topk_shared

R2_WINDOWS = (7, 14, 28)
WINDOW_ORDER = ["cv1", "cv2", "val", "test"]
POOLS = ("warm", "full")
SAMPLE_IDS = {"smoke": "hm-v1-smoke", "tune": "hm-v1-tune", "v1": "hm-v1", "full": "hm-full"}
R4_HISTORY_SLOTS = 2


def ensure_customer_index(pkg_dir: Path, stage1_dir: Path, tier: str) -> None:
    """Puanlayıcının cust_idx <-> customer_id eşlemesi (paket düzeninde customer_index.parquet)."""
    p = pkg_dir / "customer_index.parquet"
    if not p.exists():
        (pl.read_parquet(stage1_dir / f"customer_sample_{tier}.parquet")
         .select(pl.col("cust_idx").cast(pl.Int32), "customer_id").write_parquet(p))


def popularity(wd: WindowData, ref: str, w: int) -> pl.DataFrame:
    col = "n_train" if ref == "R1" else f"n_last{w}"
    return wd.item_dyn.select("item_idx", pl.col(col).cast(pl.Float64).alias("s"))


def history_front(wd: WindowData, scores: pl.DataFrame, customers: list[int],
                  masked: dict[int, set[int]], slots: int | None) -> dict[int, list[int]]:
    """Müşterinin geçmiş ürünleri, kendi içinde popülerliğe göre (eşitlikte tie_key);
    maskeli olanlar çıkarıldıktan sonra ilk `slots` tanesi (None = hepsi)."""
    h = (wd.hist.filter(pl.col("cust_idx").is_in(customers))
         .join(scores, on="item_idx", how="left").with_columns(pl.col("s").fill_null(0.0), tie_key_expr())
         .sort(["cust_idx", "s", "tie_key"], descending=[False, True, False])
         .group_by("cust_idx", maintain_order=True).agg(pl.col("item_idx")))
    out = {}
    for c, items in h.iter_rows():
        m = masked.get(int(c), set())
        keep = [int(i) for i in items if int(i) not in m]
        out[int(c)] = keep if slots is None else keep[:slots]
    return out


def ref_predictions(wd: WindowData, ref: str, w: int, pool: str) -> pl.DataFrame:
    scores = popularity(wd, ref, w)
    ps = pl.DataFrame({"item_idx": wd.pools[pool]}).join(scores, on="item_idx", how="left").fill_null(0.0)
    items, gs = ps["item_idx"].to_numpy(), ps["s"].to_numpy()
    frames = []
    for task in TASKS:
        custs = wd.relevant(task, pool)["cust_idx"].unique().sort().to_list()
        masked = wd.masked_dict(task, custs)
        front = None
        if ref in ("R3", "R4"):
            front = history_front(wd, scores, custs, masked, None if ref == "R3" else R4_HISTORY_SLOTS)
        frames.append(topk_shared(custs, items, gs, task, masked=masked, front=front))
    return pl.concat(frames)


def score_ref(wd: WindowData, ref: str, w: int, pool: str, data_version: str, sample_id: str) -> pl.DataFrame:
    preds = ref_predictions(wd, ref, w, pool)
    expected = wd.expected_manifest(pool, data_version, sample_id)
    summary, _ = score_predictions(preds, wd, pool, expected, expected)  # sert kurallar + metrikler
    return summary.with_columns(pl.lit(ref).alias("ref"), pl.lit(None if ref == "R1" else w, dtype=pl.Int32).alias("W"))


def choose_w(pkg_dir: Path, data_version: str, sample_id: str) -> tuple[int, pl.DataFrame]:
    """K38: R2'nin W değeri val'de seçilir (next_distinct, T1, NDCG@10; eşitlikte küçük W)."""
    wd = WindowData(str(pkg_dir), "val")
    rows, best_w, best = [], None, -1.0
    for w in R2_WINDOWS:
        s = score_ref(wd, "R2", w, "warm", data_version, sample_id)
        rows.append(s.with_columns(pl.lit("val").alias("window")))
        v = float(s.filter(pl.col("task") == "next_distinct")["ndcg@10"][0])
        if v > best:
            best_w, best = w, v
    return best_w, pl.concat(rows)


def new_customer_report(pkg_dir: Path, wd: WindowData, window: str, w: int) -> pl.DataFrame:
    """Aşama 3 madde 5: geçmişi olmayan müşterilerin ilk gün sepeti için R1/R2."""
    from score_predictions_hm import WINDOWS

    cut, end = (pl.lit(x).str.to_date() for x in WINDOWS[window])
    ev = pl.read_parquet(pkg_dir / "events.parquet", columns=["cust_idx", "item_idx", "date"]) \
        .with_columns(pl.col("cust_idx").cast(pl.Int32), pl.col("item_idx").cast(pl.Int32))
    fut = ev.filter((pl.col("date") >= cut) & (pl.col("date") <= end))
    fut = fut.join(wd.blocks.select("cust_idx").unique(), on="cust_idx", how="anti")
    first = fut.group_by("cust_idx").agg(pl.col("date").min().alias("d"))
    basket = fut.join(first, on="cust_idx").filter(pl.col("date") == pl.col("d")).select("cust_idx", "item_idx").unique()
    cold = wd.item_dyn.filter(pl.col("n_train") == 0).select("item_idx")
    rows = []
    for pool in POOLS:
        rel = basket if pool == "full" else basket.join(cold, on="item_idx", how="anti")
        custs = rel["cust_idx"].unique().sort().to_list()
        if not custs:
            continue
        for ref in ("R1", "R2"):
            ps = pl.DataFrame({"item_idx": wd.pools[pool]}).join(popularity(wd, ref, w), on="item_idx", how="left").fill_null(0.0)
            preds = topk_shared(custs, ps["item_idx"].to_numpy(), ps["s"].to_numpy(), "new_customer")
            per = metrics_fast(preds, rel)
            rows.append({"window": window, "ref": ref, "W": None if ref == "R1" else w,
                         "scope": SCOPE_OF_POOL[pool], "n": per.height}
                        | {m: float(per[m].mean()) for m in METRIC_COLS})
    return pl.DataFrame(rows)


COLS = ["window", "ref", "W", "task", "scope", "n", *METRIC_COLS]


def run(stage1_dir: Path, stage2_dir: Path, tier: str) -> None:
    pkg_dir = stage2_dir / tier
    ensure_customer_index(pkg_dir, stage1_dir, tier)
    cfg_path = pkg_dir / "config_hm_v1.json"
    cfg = json.loads(cfg_path.read_text())
    data_version = cfg["stage2"]["data_version"]
    sample_id = SAMPLE_IDS[tier]
    out = pkg_dir / "refs"
    out.mkdir(exist_ok=True)

    w, w_table = choose_w(pkg_dir, data_version, sample_id)
    print(f"[K38] R2 W seçimi (val, next_distinct, T1, NDCG@10): "
          + ", ".join(f"W={r['W']}: {r['ndcg@10']:.5f}" for r in
                      w_table.filter(pl.col("task") == "next_distinct").iter_rows(named=True))
          + f" -> W={w}", flush=True)

    new_rows = []
    for window in WINDOW_ORDER:
        wd = WindowData(str(pkg_dir), window)
        tables = [score_ref(wd, ref, w, pool, data_version, sample_id)
                  for ref in ("R1", "R2", "R3", "R4") for pool in POOLS]
        t = pl.concat(tables).with_columns(pl.lit(window).alias("window")).select(COLS)
        t.write_csv(out / f"refs_{window}.csv")
        main = t.filter((pl.col("task") == "next_distinct") & (pl.col("scope") == "T1"))
        print(f"[{window}] next_distinct/T1 NDCG@10: "
              + ", ".join(f"{r['ref']}={r['ndcg@10']:.5f}" for r in main.iter_rows(named=True)), flush=True)
        new_rows.append(new_customer_report(pkg_dir, wd, window, w))
    new_t = pl.concat(new_rows)
    new_t.write_csv(out / "refs_new_customer.csv")

    w_sel = {str(r["W"]): r["ndcg@10"] for r in w_table.filter(pl.col("task") == "next_distinct").iter_rows(named=True)}
    cfg["refs"] = {"R2_W": w, "R2_W_selection_val_ndcg10": w_sel, "sample_id": sample_id,
                   "files": sorted(p.name for p in out.glob("*.csv"))}
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False, sort_keys=True))
    print(f"[Aşama 3 madde 4-5] refs yazıldı: {out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="HM Aşama 3 madde 4-5: R1-R4 referansları")
    p.add_argument("--stage1-dir", type=Path, required=True)
    p.add_argument("--stage2-dir", type=Path, required=True)
    p.add_argument("--tier", choices=list(SAMPLE_IDS), default="smoke")
    a = p.parse_args()
    run(a.stage1_dir, a.stage2_dir, a.tier)


if __name__ == "__main__":
    main()
