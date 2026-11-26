# topk_helper_hm.py -- top-20 uretimi (K16), esitlikte tie_key (K17)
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
