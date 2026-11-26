"""HM Aşama 3 -- puanlayıcı, top-20 yardımcısı, metrikler ve R1-R4 referansları, Kaggle tek dosya kopyası.

Kaynak: repo kökündeki rec_eval_hm.py, topk_helper_hm.py, score_predictions_hm.py (birebir).
Not defterinde `__file__` olmadığı için (puanlayıcı kendi sha256'sını dosyadan okur, K18/K19)
bu hücre üç dosyayı WORK_DIR'e AYNEN yazar ve oradan import eder; böylece puanlayıcı sha256'sı
her ortamda repodakiyle aynıdır. HM_Asama4_kaggle.py'den ÖNCE çalıştırın (kontrol 26-29
buradaki `top_k` ve `score_frame`'i kullanır).
"""

# %% [Hücre 1: Aşama 3 dosyalarını WORK_DIR'e yaz]
import hashlib
import importlib
import sys
from pathlib import Path

WORK_DIR = Path("/kaggle/working")
_SOURCES = {}

# --- rec_eval_hm.py ---
_SOURCES['rec_eval_hm.py'] = r'''# rec_eval_hm.py -- metrik fonksiyonlari (K15) ve tie_key (K17)
# Iki uygulama var: metrics_one (saf Python, tek musteri) ve metrics_fast (polars, toplu).
# Kaba kuvvet testi (Asama 3 madde 2) ikisinin 1e-12 icinde ayni oldugunu dogrular.
import math

import numpy as np
import polars as pl

K_TOP = 20
KS = (5, 10, 20)
METRIC_COLS = ["recall@5", "recall@10", "recall@20", "ndcg@5", "ndcg@10", "ndcg@20",
               "hitrate@10", "mrr@10"]
TIE_MULT = 2654435761
TIE_MOD = 2 ** 32


def tie_key(item_idx):
    """K17: (item_idx * 2654435761) mod 2^32; esit skorda kucuk olan once."""
    if isinstance(item_idx, (int, np.integer)):
        return (int(item_idx) * TIE_MULT) % TIE_MOD
    arr = np.asarray(item_idx, dtype=np.uint64)
    return (arr * np.uint64(TIE_MULT)) % np.uint64(TIE_MOD)


def tie_key_expr(col="item_idx"):
    return ((pl.col(col).cast(pl.UInt64) * TIE_MULT) % TIE_MOD).alias("tie_key")


def metrics_one(ranked, relevant):
    """Saf Python. ranked: rank 1..20 sirasinda item_idx listesi; relevant: bos olmayan kume."""
    n_rel = len(relevant)
    if n_rel == 0:
        raise ValueError("ilgili kume bos olamaz (K8: musteri gorevden cikar)")
    hits = [1 if it in relevant else 0 for it in ranked]
    out = {}
    for k in KS:
        out[f"recall@{k}"] = sum(hits[:k]) / n_rel
    for k in KS:
        dcg = sum(hits[i] / math.log2(i + 2) for i in range(min(k, len(hits))))
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(n_rel, k)))
        out[f"ndcg@{k}"] = dcg / idcg
    out["hitrate@10"] = 1.0 if sum(hits[:10]) > 0 else 0.0
    first = next((i for i, h in enumerate(hits[:10]) if h), None)
    out["mrr@10"] = 0.0 if first is None else 1.0 / (first + 1)
    return out


def metrics_fast(preds, relevant):
    """Toplu hesap. preds: cust_idx, rank (1..20), item_idx. relevant: cust_idx, item_idx.
    Donus: musteri basina METRIC_COLS (yalnizca relevant'taki musteriler)."""
    n_rel = relevant.group_by("cust_idx").agg(pl.len().alias("n_rel"))
    hits = (
        preds.select("cust_idx", "rank", "item_idx")
        .join(relevant.select("cust_idx", "item_idx").with_columns(pl.lit(1).alias("hit")),
              on=["cust_idx", "item_idx"], how="left")
        .with_columns(pl.col("hit").fill_null(0))
        .with_columns((pl.col("hit") / (pl.col("rank") + 1).cast(pl.Float64).log(2)).alias("gain"))
    )
    agg = []
    for k in KS:
        agg.append(pl.col("hit").filter(pl.col("rank") <= k).sum().alias(f"h{k}"))
        agg.append(pl.col("gain").filter(pl.col("rank") <= k).sum().alias(f"dcg{k}"))
    agg.append(pl.col("rank").filter((pl.col("hit") == 1) & (pl.col("rank") <= 10)).min().alias("first10"))
    per = hits.group_by("cust_idx").agg(agg)
    per = n_rel.join(per, on="cust_idx", how="left").fill_null(0)

    idcg_table = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(2, K_TOP + 2)))])
    cols = []
    for k in KS:
        cols.append((pl.col(f"h{k}") / pl.col("n_rel")).alias(f"recall@{k}"))
    for k in KS:
        idcg = pl.col("n_rel").clip(upper_bound=k).map_elements(
            lambda m: float(idcg_table[m]), return_dtype=pl.Float64)
        cols.append((pl.col(f"dcg{k}") / idcg).alias(f"ndcg@{k}"))
    cols.append((pl.col("h10") > 0).cast(pl.Float64).alias("hitrate@10"))
    cols.append(pl.when(pl.col("first10") > 0).then(1.0 / pl.col("first10")).otherwise(0.0).alias("mrr@10"))
    return per.select(pl.col("cust_idx"), pl.col("n_rel"), *cols).sort("cust_idx")
'''

# --- topk_helper_hm.py ---
_SOURCES['topk_helper_hm.py'] = r'''# topk_helper_hm.py -- top-20 uretimi (K16), esitlikte tie_key (K17)
# Modeller metrik hesaplamaz; skorlarini buraya verir, cikan tablo puanlayiciya gider.
# Siralama: skor buyukten kucuge, esit skorda tie_key kucukten buyuge. 20. siradaki
# esitlikler de dogru cozulur (esik degerine esit TUM urunler tie_key sirasiyla aday olur).
import numpy as np
import polars as pl

from rec_eval_hm import K_TOP, tie_key, tie_key_expr

PRED_SCHEMA = {"cust_idx": pl.Int32, "task": pl.Utf8, "rank": pl.Int16,
               "item_idx": pl.Int32, "score": pl.Float64}


def _topk_row(scores, tie_order, tie_rank, k):
    """scores: havuz uzunlugunda dizi (maskeli olanlar -inf). Donus: havuz icindeki konumlar.
    tie_order: havuz konumlarinin tie_key'e gore sirasi; tie_rank: her konumun o siradaki yeri."""
    if np.isnan(scores).any():
        raise ValueError("skorlarda NaN var")
    if np.isfinite(scores).sum() < k:
        raise ValueError(f"maskeden sonra {k}'dan az aday kaldi")
    part = np.argpartition(-scores, k - 1)[:k]
    v = scores[part].min()                         # k'inci en buyuk skor
    gt = np.flatnonzero(scores > v)
    need = k - gt.size
    eq = tie_order[scores[tie_order] == v][:need]  # esikteki esitler tie_key sirasiyla
    gt = gt[np.lexsort((tie_rank[gt], -scores[gt]))]
    return np.concatenate([gt, eq])


def topk_from_matrix(cust_idx, scores, pool_items, task, masked=None, k=K_TOP):
    """Genel yol (sinir agi modelleri icin).
    cust_idx: (B,) musteri; scores: (B, P) skor matrisi, sutunlar pool_items sirasinda;
    pool_items: (P,) havuz item_idx; masked: {cust_idx: set(item_idx)} (K8 maskesi).
    Buyuk B icin musterileri parcalar halinde (ornek 512) cagir."""
    pool_items = np.asarray(pool_items)
    scores = np.array(scores, dtype=np.float64, copy=True)
    pos_of = {int(it): j for j, it in enumerate(pool_items)}
    tie_order = np.argsort(tie_key(pool_items), kind="stable")
    tie_rank = np.empty(tie_order.size, dtype=np.int64)
    tie_rank[tie_order] = np.arange(tie_order.size)
    rows = []
    for b, c in enumerate(np.asarray(cust_idx)):
        if masked and int(c) in masked:
            idx = [pos_of[i] for i in masked[int(c)] if i in pos_of]
            scores[b, idx] = -np.inf
        sel = _topk_row(scores[b], tie_order, tie_rank, k)
        for r, j in enumerate(sel, start=1):
            rows.append((int(c), task, r, int(pool_items[j]), float(scores[b, j])))
    return pl.DataFrame(rows, schema=PRED_SCHEMA, orient="row")


def topk_shared(cust_idx, pool_items, global_score, task, masked=None, front=None, k=K_TOP):
    """Hizli yol (populerlik referanslari icin): herkes ayni global skoru paylasir.
    front: {cust_idx: [item_idx, ...]} musteriye ozel one alinan urunler (verilen sirayla).
    Sonuc, front urunlerine 'global + 1e6 - sira' skoru verilmis tam siralamayla aynidir."""
    pool_items = np.asarray(pool_items)
    gs = np.asarray(global_score, dtype=np.float64)
    order = np.lexsort((tie_key(pool_items), -gs))      # skor azalan, esitlikte tie_key
    ranked_items = pool_items[order]
    ranked_scores = gs[order]
    in_pool = set(int(i) for i in pool_items)
    score_of = {int(i): float(s) for i, s in zip(pool_items, gs)}
    rows = []
    for c in np.asarray(cust_idx):
        c = int(c)
        m = masked.get(c, set()) if masked else set()
        chosen, used = [], set()
        for it in (front.get(c, []) if front else []):
            if it in in_pool and it not in m and it not in used and len(chosen) < k:
                chosen.append((it, 1e6 + score_of[it] - len(chosen)))
                used.add(it)
        j = 0
        while len(chosen) < k:
            if j >= ranked_items.size:
                raise ValueError(f"musteri {c}: maskeden sonra {k}'dan az aday kaldi")
            it = int(ranked_items[j])
            if it not in m and it not in used:
                chosen.append((it, float(ranked_scores[j])))
                used.add(it)
            j += 1
        for r, (it, s) in enumerate(chosen, start=1):
            rows.append((c, task, r, it, s))
    return pl.DataFrame(rows, schema=PRED_SCHEMA, orient="row")


def top_k(scores, k=K_TOP):
    """Uzun bicim (Asama 4 denetim sozlesmesi): girdi cust_idx, item_idx, score;
    cikti cust_idx, rank (1..k), item_idx, score. Yuksek skor once, esitlikte tie_key kucuk once (K17).
    Maskeleme yapmaz: maskeli urunleri girdiye koymayin."""
    df = scores.select(pl.col("cust_idx").cast(pl.Int32), pl.col("item_idx").cast(pl.Int32),
                       pl.col("score").cast(pl.Float64))
    if df["score"].is_null().any() or df["score"].is_nan().any():
        raise ValueError("skorlarda bos/NaN var")
    return (df.with_columns(tie_key_expr())
            .sort(["cust_idx", "score", "tie_key"], descending=[False, True, False])
            .group_by("cust_idx", maintain_order=True).head(k)
            .with_columns(pl.int_range(1, pl.len() + 1).over("cust_idx").cast(pl.Int16).alias("rank"))
            .select("cust_idx", "rank", "item_idx", "score"))
'''

# --- score_predictions_hm.py ---
_SOURCES['score_predictions_hm.py'] = r'''# score_predictions_hm.py -- tek bagimsiz puanlayici (K18) + manifest kontrolu (K19)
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
'''

WORK_DIR.mkdir(parents=True, exist_ok=True)
for _name, _src in _SOURCES.items():
    (WORK_DIR / _name).write_text(_src)
    print(f"yazıldı: {WORK_DIR / _name}  sha256={hashlib.sha256(_src.encode()).hexdigest()[:12]}")


# %% [Hücre 2: import ve kaba kuvvet testi (Aşama 3 madde 2)]
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))
import rec_eval_hm  # noqa: E402
import topk_helper_hm  # noqa: E402
import score_predictions_hm  # noqa: E402

for _m in (rec_eval_hm, topk_helper_hm, score_predictions_hm):
    importlib.reload(_m)

# HM_Asama4_kaggle.py kontrol 26-29 bu adları not defteri globallerinde arar.
top_k = topk_helper_hm.top_k
score_frame = score_predictions_hm.score_frame

import random as _random  # noqa: E402

import polars as pl  # noqa: E402

_rng = _random.Random(0)
_preds, _rel, _ranked, _relsets = [], [], {}, {}
for _c in range(5000):
    _items = _rng.sample(range(500), 20)
    _ranked[_c] = _items
    _relsets[_c] = set(_rng.sample(range(500), _rng.randint(1, 30)))
    _preds += [(_c, _r + 1, _it) for _r, _it in enumerate(_items)]
    _rel += [(_c, _it) for _it in _relsets[_c]]
_fast = rec_eval_hm.metrics_fast(pl.DataFrame(_preds, schema=["cust_idx", "rank", "item_idx"], orient="row"),
                                 pl.DataFrame(_rel, schema=["cust_idx", "item_idx"], orient="row"))
_worst = max(abs(rec_eval_hm.metrics_one(_ranked[r["cust_idx"]], _relsets[r["cust_idx"]])[m] - r[m])
             for r in _fast.iter_rows(named=True) for m in rec_eval_hm.METRIC_COLS)
assert _worst <= 1e-12, f"DUR: metrics_fast ile metrics_one farkı {_worst} > 1e-12"
print(f"[Aşama 3 madde 2] kaba kuvvet testi: 5.000 müşteri, en büyük fark {_worst:.1e} -> geçti")
print(f"[K18] scorer_sha256 = {score_predictions_hm.scorer_sha256()}")


# %% [Hücre 3: R1-R4 referansları (K38) ve yeni müşteri raporu (Aşama 3 madde 4-5) -- hm_pipeline/refs.py]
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


# %% [Hücre 4: referansları çalıştır]
# Aşama 1/2 Kaggle dosyalarıyla aynı yollar. Çıktı: {STAGE2_DIR}/{tier}/refs/refs_*.csv
STAGE1_DIR = Path("/kaggle/working/data/stage1")
STAGE2_DIR = Path("/kaggle/working/data/stage2")
REF_TIERS = ["smoke", "tune", "v1"]
for _tier in REF_TIERS:
    print(f"\n===== refs: {_tier} =====")
    run(STAGE1_DIR, STAGE2_DIR, _tier)
