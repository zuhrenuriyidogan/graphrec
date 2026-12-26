"""GraphRec inference demo (saved predictions): ALS, FunkSVD, ItemKNN, LightFM-attention, MLP or the no-model ranking, H&M 2019 test week, seed 42.
Prints the SAVED top-20 lists of the real test run (no model weights are loaded, nothing is retrained).
Usage (repo root): python3 demo/graphrec_inference_demo.py [--model als|funksvd|itemknn|lightfm|mlp|popularity] [cust_idx ...]
"""
import sys
from pathlib import Path
import polars as pl

HOME = Path.home()
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "sonuclar/lightfm_dikkat_v1.8"
PKG = HOME / "hm_data/packages/hm-v1-2019"
RAW = next((HOME / "hm_data/raw").rglob("articles.csv"))
RAW_RUN = REPO / "kosu_ozetleri/hm-v1-2019/lightfm_dikkat_hibrit/test/optuna_006"
BLEND = REPO / "karisim/hibrit/karisim_sonuc/hm-v1-2019/lightfm_dikkat_hibrit/test"

def log(tag, msg=""):
    print(f"[{tag:<5}] {msg}")

argv = sys.argv[1:]
MODEL = "lightfm"
if "--model" in argv:
    i = argv.index("--model"); MODEL = argv[i + 1]; del argv[i:i + 2]
S = ROOT / "sonuclar"
NONE = REPO / "karisim/hibrit/karisim_sonuc/hm-v1-2019/modelsiz/test"

def run_dir(folder, name, variant):
    return S / folder / f"kosu_ozetleri/hm-v1-2019/{name}/test/{variant}"

def blend_dir(folder, name):
    hits = sorted(p.parent for p in (S / folder).glob(f"**/karisim_sonuc/hm-v1-2019/{name}/test/predictions_top20_full_seed42.parquet"))
    return [("blend", hits[0])] if hits else []

TITLE, SOURCES = {
    "als": ("ALS", [("model", run_dir("als_v1.8", "als", "optuna_007"))] + blend_dir("als_v1.8", "als")),
    "funksvd": ("FunkSVD", [("model", run_dir("funksvd_v1.8", "funksvd", "optuna_007"))] + blend_dir("funksvd_v1.8", "funksvd")),
    "itemknn": ("ItemKNN", [("model", run_dir("itemknn_v1.8", "itemknn", "optuna_007"))] + blend_dir("itemknn_v1.8", "itemknn")),
    "lightfm": ("LightFM-attention hybrid", [("model", RAW_RUN), ("blend", BLEND)]),
    "mlp": ("MLP-attention", [("model", run_dir("mlp_dikkat_v1.8", "mlp_dikkat", "optuna_000"))] + blend_dir("mlp_dikkat_v1.8", "mlp_dikkat")),
    "popularity": ("no model: popularity + history", [("rule", NONE)])}[MODEL]
log("load", f"saved predictions of the 2019 test run ({TITLE}, seed 42)")
def read(folder):
    return pl.read_parquet(folder / "predictions_top20_full_seed42.parquet").filter(pl.col("task") == "next_distinct")
tables = [(label, read(folder), folder) for label, folder in SOURCES]
raw = tables[0][1]
tgt = pl.read_parquet(PKG / "test/targets.parquet")
hist = pl.read_parquet(PKG / "test/blocks_train.parquet")
art = (pl.read_csv(RAW, infer_schema_length=0)
       .select(pl.col("article_id").cast(pl.Int64), "prod_name", "product_type_name", "colour_group_name"))
idx = pl.read_parquet(PKG / "item_index.parquet").with_columns(pl.col("article_id").cast(pl.Int64))
names = {r["item_idx"]: f'{r["prod_name"][:28]:<28} {r["product_type_name"][:14]:<14} {r["colour_group_name"]}'
         for r in idx.join(art, on="article_id").iter_rows(named=True)}
log("load", f"{raw['cust_idx'].n_unique():,} customers, catalogue {idx.height:,} items")

def top(df, c):
    return df.filter(pl.col("cust_idx") == c).sort("rank").head(10)

def bought(c):
    return set(tgt.filter(pl.col("cust_idx") == c)["item_idx"].to_list())

if argv:
    chosen = [int(a) for a in argv]
else:  # first customer (by index) with 6-12 past purchases and a hit, and first without a hit
    n = hist.group_by("cust_idx").len().filter(pl.col("len").is_between(6, 12))["cust_idx"].to_list()
    ok = set(n) & set(raw["cust_idx"].unique().to_list())
    hit = miss = None
    for c in sorted(ok):
        found = bool(bought(c) & set(top(raw, c)["item_idx"].to_list()))
        if found and hit is None: hit = c
        if not found and miss is None: miss = c
        if hit is not None and miss is not None: break
    chosen = [hit, miss]
    log("pick", "one example WITH a hit and one WITHOUT (chosen for illustration)")

for c in chosen:
    real = bought(c)
    print()
    log("query", f"customer #{c}")
    for r in hist.filter(pl.col("cust_idx") == c).sort("date", descending=True).head(5).iter_rows(named=True):
        log("hist", f'{r["date"]}  {names[r["item_idx"]]}')
    for label, df, _ in tables:
        print()
        log(label, "rank  score   item")
        t = top(df, c)
        for r in t.iter_rows(named=True):
            mark = "  <-- BOUGHT that week" if r["item_idx"] in real else ""
            log(label, f'{r["rank"]:>4}  {r["score"]:8.4g}  {names[r["item_idx"]]}{mark}')
        log(label, f'hits in top-10: {len(real & set(t["item_idx"].to_list()))} of {len(real)} items bought')

print()
for label, _, folder in tables:
    s = pl.read_csv(folder / "summary_seed42.csv").filter((pl.col("task") == "next_distinct") & (pl.col("scope") == "T1"))
    if "surum" in s.columns and label == "blend":
        s = s.filter(pl.col("surum") == "karisim")
    r = s.row(0, named=True)
    log("eval", f'all {r["n"]:,} test customers ({label}, seed 42): NDCG@10 {r["ndcg@10"]:.4f}   hit rate@10 {r["hitrate@10"]:.1%}')
