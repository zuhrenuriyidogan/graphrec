# score_predictions_hm.py -- tek bagimsiz puanlayici (K18) + manifest kontrolu (K19)
# Sert kurallar (ihlalde ScorerError): her hedef musteri tam bir kez ve 20 satir; rank 1-20
# eksiksiz; yinelenen oneri yok; havuz disi kimlik yok; maskelenen urun (K8) onerilmemis;
# manifest eslesiyor. Gorevler (K8): next_distinct (maske = son sepet), new_item
# (maske = tum gecmis). Kapsamlar (K10): T1 = sicak havuz + sicak hedefler (ana tablo),
# T3 = tam havuz + tum hedefler.
import hashlib
import json
import os

import polars as pl

from rec_eval_hm import K_TOP, METRIC_COLS, metrics_fast

RULES_VERSION = "1.3"
TASKS = ("next_distinct", "new_item")
SCOPE_OF_POOL = {"warm": "T1", "full": "T3"}
WINDOWS = {"cv1": ("2020-08-26", "2020-09-01"), "cv2": ("2020-09-02", "2020-09-08"),
           "val": ("2020-09-09", "2020-09-15"), "test": ("2020-09-16", "2020-09-22")}
ALARM_NDCG10 = 0.5   # gercekci modeller ~0.01-0.1; bunun ustu "gelecegi biliyor" suphesi

# K19 alanlarinin hesap tarifi (belge tanimlamiyor; ekip onayina sunulacak)
PROTOCOL = {
    "k": K_TOP, "metrics": METRIC_COLS,
    "tie_key": "(item_idx*2654435761) mod 2^32, kucuk once",
    "tasks": {"next_distinct": "maske=son gecmis gun sepeti; ilgili=T\\son_sepet",
              "new_item": "maske=tum gecmis urunler; ilgili=T\\gecmis"},
    "target": "cut sonrasi ilk alisveris gunu sepeti; gecmisi bos musteri yok",
    "scopes": {"T1": "sicak havuz (n_train>0), cold hedefler cikar", "T3": "tam havuz, tum hedefler"},
    "windows": WINDOWS,
}


class ScorerError(Exception):
    pass


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def scorer_sha256():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def protocol_hash():
    return _sha(json.dumps(PROTOCOL, sort_keys=True, ensure_ascii=False))


def _path(data_dir, window, name):
    """Paket duzeni (data_dir/val/targets.parquet) ya da duz duzen (data_dir/targets_val.parquet)."""
    for p in (os.path.join(data_dir, window, f"{name}.parquet"),
              os.path.join(data_dir, f"{name}_{window}.parquet")):
        if os.path.exists(p):
            return p
    raise ScorerError(f"{name} dosyasi bulunamadi: pencere={window}, klasor={data_dir}")


def _cust_map(data_dir):
    p = os.path.join(data_dir, "customer_index.parquet")   # paket duzeni: seviyenin kendi eslemesi
    if os.path.exists(p):
        return pl.read_parquet(p).select(pl.col("customer_id"), pl.col("cust_idx").cast(pl.Int32))
    for name in ("raw_customers_hm_v1.parquet", "customer_sample_v1.parquet"):
        p = os.path.join(data_dir, name)
        if os.path.exists(p):
            return (pl.read_parquet(p).select("customer_id").sort("customer_id")
                    .with_columns(pl.int_range(0, pl.len()).cast(pl.Int32).alias("cust_idx")))
    raise ScorerError("musteri eslesme dosyasi (raw_customers_hm_v1.parquet) bulunamadi")


class WindowData:
    """Bir pencerenin hedefleri, maskeleri ve havuzlari."""

    def __init__(self, data_dir, window):
        if window not in WINDOWS:
            raise ScorerError(f"bilinmeyen pencere: {window}")
        self.window = window
        self.cmap = _cust_map(data_dir)
        t = pl.read_parquet(_path(data_dir, window, "targets"))
        b = pl.read_parquet(_path(data_dir, window, "blocks_train"), columns=None)
        self.targets = self._idx(t).select(
            pl.col("cust_idx").cast(pl.Int32), pl.col("item_idx").cast(pl.Int32),
            "tdate", "is_repeat", "is_cold", "in_last_basket")
        b = self._idx(b).select(pl.col("cust_idx").cast(pl.Int32), pl.col("item_idx").cast(pl.Int32), "date")
        self.hist = b.select("cust_idx", "item_idx").unique()
        last_day = b.group_by("cust_idx").agg(pl.col("date").max().alias("last_day"))
        self.last_basket = (b.join(last_day, on="cust_idx").filter(pl.col("date") == pl.col("last_day"))
                            .select("cust_idx", "item_idx").unique())
        self.blocks = b
        d = pl.read_parquet(_path(data_dir, window, "item_dyn"))
        self.item_dyn = d.with_columns(pl.col("item_idx").cast(pl.Int32))
        self.pools = {"warm": self.item_dyn.filter(pl.col("is_warm"))["item_idx"],
                      "full": self.item_dyn["item_idx"]}
        if self.pools["full"].len() != 105_542:
            raise ScorerError("tam havuz 105.542 urun degil")

    def _idx(self, df):
        if "cust_idx" in df.columns:
            return df
        return df.join(self.cmap, on="customer_id", how="inner")

    def mask(self, task):
        if task == "next_distinct":
            return self.last_basket
        if task == "new_item":
            return self.hist
        raise ScorerError(f"bilinmeyen gorev: {task}")

    def relevant(self, task, pool):
        rel = self.targets.join(self.mask(task), on=["cust_idx", "item_idx"], how="anti")
        if pool == "warm":
            rel = rel.filter(~pl.col("is_cold"))
        elif pool != "full":
            raise ScorerError(f"bilinmeyen havuz: {pool}")
        return rel.select("cust_idx", "item_idx")

    def masked_dict(self, task, customers=None):
        m = self.mask(task)
        if customers is not None:
            m = m.filter(pl.col("cust_idx").is_in(pl.Series(customers).implode()))
        out = {}
        for c, items in m.group_by("cust_idx").agg(pl.col("item_idx")).iter_rows():
            out[int(c)] = set(int(i) for i in items)
        return out

    def target_hash(self):
        t = self.targets.join(self.cmap, on="cust_idx", how="left").sort(["customer_id", "item_idx"])
        csv = t.select("customer_id", "item_idx", "tdate", "is_repeat", "is_cold", "in_last_basket").write_csv()
        return _sha(csv)

    def pool_policy_hash(self, pool):
        items_csv = pl.DataFrame({"item_idx": self.pools[pool].sort()}).write_csv()
        return _sha(json.dumps({"pool": pool, "scope": SCOPE_OF_POOL[pool],
                                "rule": PROTOCOL["scopes"][SCOPE_OF_POOL[pool]],
                                "pool_items_sha256": _sha(items_csv)}, sort_keys=True))

    def expected_manifest(self, pool, data_version, sample_id="hm-v1"):
        return {"rules_version": RULES_VERSION, "data_version": data_version, "sample_id": sample_id,
                "window_id": self.window, "task_id": ",".join(TASKS),
                "protocol_hash": protocol_hash(), "target_hash": self.target_hash(),
                "pool_policy_hash": self.pool_policy_hash(pool), "scorer_sha256": scorer_sha256()}


def check_manifest(manifest, expected):
    bad = [f"{k}: beklenen={expected[k]!r} gelen={manifest.get(k)!r}"
           for k in expected if manifest.get(k) != expected[k]]
    if bad:
        raise ScorerError("manifest uyusmuyor (K19):\n  " + "\n  ".join(bad))


def validate(preds, wd, pool):
    """K18 sert kurallari. Hata varsa ScorerError."""
    need = {"cust_idx", "task", "rank", "item_idx", "score"}
    if not need <= set(preds.columns):
        raise ScorerError(f"eksik sutun: {sorted(need - set(preds.columns))}")
    preds = preds.with_columns(pl.col("cust_idx").cast(pl.Int32), pl.col("item_idx").cast(pl.Int32),
                               pl.col("rank").cast(pl.Int32))
    tasks = set(preds["task"].unique().to_list())
    if tasks != set(TASKS):
        raise ScorerError(f"gorevler {sorted(TASKS)} olmali, gelen {sorted(tasks)}")
    if preds["score"].is_null().any() or preds["score"].is_nan().any():
        raise ScorerError("skor sutununda bos/NaN var")
    pool_df = pl.DataFrame({"item_idx": wd.pools[pool]})
    for task in TASKS:
        p = preds.filter(pl.col("task") == task)
        req = set(wd.relevant(task, pool)["cust_idx"].unique().to_list())
        got = set(p["cust_idx"].unique().to_list())
        if req - got:
            raise ScorerError(f"{task}: {len(req - got)} hedef musteri eksik")
        if got - req:
            raise ScorerError(f"{task}: hedef kumesinde olmayan {len(got - req)} musteri var")
        per = p.group_by("cust_idx").agg(pl.len().alias("n"), pl.col("rank").n_unique().alias("nr"),
                                         pl.col("rank").min().alias("rmin"), pl.col("rank").max().alias("rmax"),
                                         pl.col("item_idx").n_unique().alias("ni"))
        if (per["n"] != K_TOP).any():
            raise ScorerError(f"{task}: musteri basina {K_TOP} satir olmali")
        if ((per["nr"] != K_TOP) | (per["rmin"] != 1) | (per["rmax"] != K_TOP)).any():
            raise ScorerError(f"{task}: rank 1-{K_TOP} eksiksiz ve tekil olmali")
        if (per["ni"] != K_TOP).any():
            raise ScorerError(f"{task}: yinelenen oneri var")
        n_out = p.join(pool_df, on="item_idx", how="anti").height
        if n_out:
            raise ScorerError(f"{task}: havuz disi {n_out} oneri var (havuz={pool})")
        n_masked = p.join(wd.mask(task), on=["cust_idx", "item_idx"], how="semi").height
        if n_masked:
            raise ScorerError(f"{task}: maskelenmesi gereken {n_masked} urun onerilmis (K8)")
    return preds


def score_predictions(preds, wd, pool, manifest, expected):
    """Donus: (summary, per_user). summary sutunlari Bolum 11 summary.csv ile uyumlu."""
    check_manifest(manifest, expected)
    preds = validate(preds, wd, pool)
    rows, per_users = [], []
    for task in TASKS:
        rel = wd.relevant(task, pool)
        per = metrics_fast(preds.filter(pl.col("task") == task), rel)
        per = per.with_columns(pl.lit(task).alias("task"), pl.lit(SCOPE_OF_POOL[pool]).alias("scope"))
        per_users.append(per)
        row = {"task": task, "scope": SCOPE_OF_POOL[pool], "n": per.height}
        row.update({m: float(per[m].mean()) for m in METRIC_COLS})
        row["alarm"] = row["ndcg@10"] > ALARM_NDCG10
        if row["alarm"]:
            print(f"ALARM: {task}/{row['scope']} NDCG@10={row['ndcg@10']:.3f} > {ALARM_NDCG10} "
                  f"(gelecek bilgisi sizmis olabilir)")
        rows.append(row)
    return pl.DataFrame(rows), pl.concat(per_users)


def score_file(pred_path, manifest_path, data_dir, window, pool, data_version, sample_id="hm-v1"):
    """Model ciktisini dosyadan puanlar. pool: 'warm' (predictions_top20_warm) ya da 'full'."""
    wd = WindowData(data_dir, window)
    with open(manifest_path) as f:
        manifest = json.load(f)
    expected = wd.expected_manifest(pool, data_version, sample_id)
    return score_predictions(pl.read_parquet(pred_path), wd, pool, manifest, expected)


def score_frame(predictions, relevant):
    """Asama 4 denetim sozlesmesi: girdi cust_idx, rank, item_idx ve cust_idx, item_idx (|R| >= 1);
    cikti musteri basina cust_idx + METRIC_COLS (K15). Hesap metrics_fast ile aynidir."""
    return metrics_fast(predictions, relevant).select("cust_idx", *METRIC_COLS)
