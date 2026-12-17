"""Ortak model şablonu (Aşama 6-9): modelden bağımsız her şey burada.

Model sahibi yalnızca bir model sınıfı yazar (bkz. `ModelArayuzu`) ve `kos(...)` çağırır. Şablon:
- paketi bulur, puanlayıcı sha256'sını doğrular (K18),
- eğitim verisini verir ve kesim kontrollerini yapar (K26: assert + 3.000 örneğin düz dilimlemeyle doğrulanması),
- epoch 0 kontrolü (K25), erken durdurma (K21), sabit 5.000 müşterilik doğrulama örneği (K22),
  süre bütçesi (K24) ve seed'leri (K23) yönetir,
- görev maskelerini (K8) ve havuzları (K9) puanlayıcının kendi tanımlarından alır,
- top-20'yi `topk_helper_hm.topk_from_matrix` ile parça parça üretir (K16, K17),
- metrikleri yalnızca tek puanlayıcıdan alır (K18) ve manifesti yazar (K19),
- kırılımları ve popülerlik yanlılığını yazar (Aşama 6 kontrol listesi), sonuç dosyalarını Bölüm 11
  düzeninde kaydeder (K28),
- test penceresini açık onay olmadan çalıştırmaz (K6) ve sorgu anı değişmezliği testini sağlar (K27).

Şablon modelin kendi mantığını doğrulayamaz; yalnızca veri, maske, sıralama, puanlama ve kayıt
tarafını garanti eder.
"""

from __future__ import annotations

import glob
import hashlib
import importlib
import inspect
import json
import math
import os
import pickle
import platform
import sys
import time
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import polars as pl

# Deterministik cuBLAS: CUDA bağlamı kurulmadan önce (şablon modellerden önce içe aktarılır). Modeller deterministik
# algoritmaları `warn_only=True` ile açar: GPU'da deterministik sürümü olmayan bir işlem koşuyu durdurmaz, uyarı verir;
# aynı seed kontrolü (not defteri Hücre 2b) sonucu ölçer.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

K_TOP = 20
MAX_EPOCHS = 200            # K21
PATIENCE = 10               # K21
VAL_SAMPLE_N = 5_000        # K22
VAL_SAMPLE_SEED = 22        # K22: tüm modellerde aynı müşteriler
K26_SAMPLE_N = 3_000        # K26
BATCH = 512                 # skor matrisi müşteri parçası (bellek)
SEEDS = (42, 43, 44)        # K23
TIME_BUDGET_SEC = 150 * 60  # K24 (seed başına); ayar koşusunda 90 dk verin
HIST_BUCKETS = [(1, 1), (2, 4), (5, 9), (10, 19), (20, None)]  # geçmiş uzunluğu = eğitimdeki alışveriş GÜNÜ sayısı
POP_BUCKETS = 5             # popülerlik yanlılığı: eşit satış payı (birikimli %20/40/60/80 sınırları)


# --------------------------------------------------------------------------------------
# Model arayüzü (model sahibinin dolduracağı kısım)
# --------------------------------------------------------------------------------------
class ModelArayuzu(Protocol):
    """Model sahibinin yazacağı sınıfın sağlaması gerekenler.

    epoch_based: True ise şablon fit_epoch'u en fazla 200 kez çağırır ve erken durdurur;
                 False ise (ör. ALS, popülerlik) fit_epoch bir kez çağrılır.
    loss_type:   "bpr" (ln 2 beklenir), "softmax" (ln(n_classes) beklenir) ya da "none" (K25).
    """

    epoch_based: bool
    loss_type: str

    def initial_loss(self) -> float | None: ...          # eğitimsiz kayıp (K25); "none" ise None
    def n_softmax_classes(self) -> int | None: ...       # softmax ise sınıf sayısı (aday sayısı)
    def fit_epoch(self, epoch: int) -> float | None: ... # bir epoch; ortalama kayıp
    def score_batch(self, cust_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray: ...
    # (len(cust_idx), len(item_idx)) skor matrisi; büyük skor = önce. NaN olmamalı.
    def get_state(self) -> Any: ...
    # En iyi epoch ağırlıklarının GERÇEK KOPYASI: PyTorch'ta copy.deepcopy(model.state_dict()).
    # state_dict() tensörleri referansla döndürür; kopyalanmazsa sonraki epoch'lar 'en iyi' ağırlığı ezer.
    def set_state(self, state: Any) -> None: ...


# --------------------------------------------------------------------------------------
# Paket ve veri
# --------------------------------------------------------------------------------------
def paket_bul(ad: str, kok: str = "/kaggle/input") -> Path:
    """Paket klasörünü SHA256SUMS'u arayarak bulur (Kaggle bağlama yolu kullanıcıya göre değişebilir).
    ad: Kaggle URL adı (hm-v1-smoke, hm-v1-tune, hm-v1-ana) ya da yerel klasör yolu."""
    if Path(ad).is_dir() and (Path(ad) / "SHA256SUMS").exists():
        return Path(ad)
    hits = [p for p in glob.glob(f"{kok}/**/SHA256SUMS", recursive=True)
            if os.path.basename(os.path.dirname(p)) == ad]
    if not hits:
        raise FileNotFoundError(f"DUR: '{ad}' paketi bulunamadı ({kok} altında). Add Input ile ekleyin.")
    return Path(os.path.dirname(hits[0]))


def puanlayici_yukle(pkg: Path):
    """Paketin içindeki puanlayıcıyı yükler ve sha256'sını config ile karşılaştırır (K18)."""
    if str(pkg) not in sys.path:
        sys.path.insert(0, str(pkg))
    mods = {}
    for name in ("rec_eval_hm", "topk_helper_hm", "score_predictions_hm"):
        if name in sys.modules and Path(sys.modules[name].__file__).resolve().parent != pkg.resolve():
            del sys.modules[name]
        mods[name] = importlib.import_module(name)
    cfg = json.loads((pkg / "config_hm_v1.json").read_text())
    beklenen = cfg["package"]["scorer_sha256"]
    gercek = mods["score_predictions_hm"].scorer_sha256()
    if gercek != beklenen:
        raise RuntimeError(f"DUR: puanlayıcı sha256 {gercek[:12]} != paketteki {beklenen[:12]} (K18)")
    return mods["rec_eval_hm"], mods["topk_helper_hm"], mods["score_predictions_hm"], cfg


@dataclass
class Veri:
    """Bir pencerenin model tarafına açık verisi. Gelecek (hedef haftası) burada YOKTUR."""
    pkg: Path
    window: str
    cut: date
    train: pl.DataFrame          # blocks_train: cust_idx, item_idx, date, day_idx, ord_key, price
    item_static: pl.DataFrame
    item_dyn: pl.DataFrame       # yalnızca bu pencerenin eğitim döneminden (K13)
    cust_static: pl.DataFrame
    n_items: int
    n_customers: int
    wd: Any = field(repr=False, default=None)   # puanlayıcının WindowData'sı (hedefler dahil); modele VERİLMEZ (None)


def veri_yukle(pkg: Path, window: str, sp, test_onay: bool = False) -> Veri:
    if window == "test" and not test_onay:
        raise PermissionError("DUR: test penceresi ayar sırasında çalıştırılmaz (K6). "
                              "Nihai testte TEST_ONAY=True verin.")
    if window not in sp.WINDOWS:
        raise ValueError(f"bilinmeyen pencere: {window}")
    cut = date.fromisoformat(sp.WINDOWS[window][0])
    train = pl.read_parquet(pkg / window / "blocks_train.parquet")
    # K26: eğitim verisinde date >= cut olay yok
    mx = train["date"].max()
    assert mx is None or mx < cut, f"DUR (K26): eğitimde {mx} >= cut {cut}"
    # K26: 3.000 rastgele eğitim örneğinin geçmişi, events.parquet'in düz dilimlenmesiyle aynı olmalı
    ev = pl.read_parquet(pkg / "events.parquet", columns=["cust_idx", "item_idx", "date"])
    rng = np.random.default_rng(26)
    sample_c = np.unique(train["cust_idx"].to_numpy()[rng.choice(train.height, min(K26_SAMPLE_N, train.height), replace=False)])
    a = train.filter(pl.col("cust_idx").is_in(sample_c)).select("cust_idx", "item_idx", "date").sort("cust_idx", "item_idx", "date")
    b = (ev.filter(pl.col("cust_idx").is_in(sample_c) & (pl.col("date") < cut))
         .sort("cust_idx", "item_idx", "date"))
    assert a.equals(b.select(a.columns).cast(a.schema)), "DUR (K26): eğitim geçmişi düz dilimlemeyle uyuşmuyor"
    wd = sp.WindowData(str(pkg), window)
    return Veri(pkg=pkg, window=window, cut=cut, train=train,
                item_static=pl.read_parquet(pkg / "item_static.parquet"),
                item_dyn=pl.read_parquet(pkg / window / "item_dyn.parquet"),
                cust_static=pl.read_parquet(pkg / "cust_static.parquet"),
                n_items=105_542, n_customers=pl.read_parquet(pkg / "customer_index.parquet").height, wd=wd)


def dogrulama_ornegi(wd, n: int = VAL_SAMPLE_N, seed: int = VAL_SAMPLE_SEED) -> np.ndarray:
    """K22: next_distinct / T1 ilgili müşterilerinden sabit tohumla en fazla 5.000 müşteri (tüm modellerde aynı)."""
    custs = np.sort(wd.relevant("next_distinct", "warm")["cust_idx"].unique().to_numpy())
    if custs.size <= n:
        return custs
    return np.sort(np.random.default_rng(seed).choice(custs, n, replace=False))


# --------------------------------------------------------------------------------------
# Tahmin ve puanlama
# --------------------------------------------------------------------------------------
def tahmin(model, wd, tk, customers: np.ndarray, task: str, pool: str, batch: int = BATCH) -> pl.DataFrame:
    """Top-20: skorlar parça parça, maskeler ve havuz puanlayıcıdan (K8, K9, K16, K17)."""
    items = wd.pools[pool].to_numpy()
    masked = wd.masked_dict(task, customers.tolist())
    frames = []
    for i in range(0, customers.size, batch):
        chunk = customers[i:i + batch]
        s = np.asarray(model.score_batch(chunk, items), dtype=np.float64)
        if s.shape != (chunk.size, items.size):
            raise ValueError(f"score_batch şekli {s.shape}, beklenen {(chunk.size, items.size)}")
        if np.isnan(s).any():
            raise ValueError("score_batch NaN döndürdü")
        frames.append(tk.topk_from_matrix(chunk, s, items, task, masked))
    return pl.concat(frames) if frames else pl.DataFrame(schema=tk.PRED_SCHEMA)


def ornek_ndcg10(model, wd, tk, re, sample: np.ndarray) -> dict[str, float]:
    """K22 istisnası: epoch'lar arası doğrulama, sabit örnekte next_distinct / T1 (metrik puanlayıcının fonksiyonuyla).
    Maliyet: ~1,3 ms/müşteri (5.000 müşteri ≈ 7 sn/epoch, ölçüldü)."""
    rel = wd.relevant("next_distinct", "warm").filter(pl.col("cust_idx").is_in(sample))
    preds = tahmin(model, wd, tk, sample, "next_distinct", "warm")
    per = re.metrics_fast(preds, rel)
    return {m: float(per[m].mean()) for m in ("ndcg@10", "recall@10", "recall@20")}


def tam_puanla(model, wd, tk, sp, data_version: str, sample_id: str):
    """Tam pencere: iki görev × iki havuz, tek puanlayıcıdan (K18) ve manifestle (K19)."""
    out = {}
    for pool in ("warm", "full"):
        preds = pl.concat([tahmin(model, wd, tk, wd.relevant(t, pool)["cust_idx"].unique().sort().to_numpy(), t, pool)
                           for t in sp.TASKS])
        manifest = wd.expected_manifest(pool, data_version, sample_id)
        summary, per_user = sp.score_predictions(preds, wd, pool, dict(manifest), manifest)
        out[pool] = {"preds": preds, "summary": summary, "per_user": per_user, "manifest": manifest}
    return out


def kirilimlar(res: dict, veri: Veri, re, sp) -> pl.DataFrame:
    """Aşama 6: geçmiş uzunluğu ve tekrar/yeni kırılımları (next_distinct ve new_item, T1 ve T3)."""
    wd = veri.wd
    hist_len = (veri.train.group_by("cust_idx").agg(pl.col("date").n_unique().alias("hist_len"))  # alışveriş günü sayısı
                .with_columns(pl.col("cust_idx").cast(pl.Int32)))
    rows = []
    for pool, r in res.items():
        for task in sp.TASKS:
            per = r["per_user"].filter(pl.col("task") == task).join(hist_len, on="cust_idx", how="left")
            for lo, hi in HIST_BUCKETS:
                cond = pl.col("hist_len") >= lo if hi is None else pl.col("hist_len").is_between(lo, hi)
                g = per.filter(cond)
                rows.append({"breakdown": "hist_len", "group": f"{lo}+" if hi is None else f"{lo}-{hi}",
                             "task": task, "scope": sp.SCOPE_OF_POOL[pool], "n": g.height,
                             **{m: (float(g[m].mean()) if g.height else None) for m in re.METRIC_COLS}})
            preds = r["preds"].filter(pl.col("task") == task)
            rel = wd.relevant(task, pool).join(wd.targets.select("cust_idx", "item_idx", "is_repeat"),
                                               on=["cust_idx", "item_idx"], how="left")
            for name, flag in (("repeat", True), ("new", False)):
                sub = rel.filter(pl.col("is_repeat") == flag).select("cust_idx", "item_idx")
                g = re.metrics_fast(preds.filter(pl.col("cust_idx").is_in(sub["cust_idx"].unique().implode())), sub) \
                    if sub.height else pl.DataFrame()
                rows.append({"breakdown": "repeat_new", "group": name, "task": task,
                             "scope": sp.SCOPE_OF_POOL[pool], "n": g.height,
                             **{m: (float(g[m].mean()) if g.height else None) for m in re.METRIC_COLS}})
    return pl.DataFrame(rows, infer_schema_length=None)


def pop_kovalari(items: pl.DataFrame) -> pl.DataFrame:
    """items: item_idx, n_train, tk (tie_key). Döner: + pop_rank (0 = en popüler), bucket (1..5).
    Eşit satış payı: ürünün kendisinden ÖNCEKİ birikimli satış payı hangi %20 dilimindeyse o kova
    (sınırlar birikimli %20/40/60/80); hiç satılmamış ürünler kova 5."""
    items = items.sort(["n_train", "tk"], descending=[True, False]).with_row_index("pop_rank")
    total = max(int(items["n_train"].sum()), 1)
    return (items.with_columns(((pl.col("n_train").cum_sum() - pl.col("n_train")) / total).alias("cum_before"))
            .with_columns(pl.when(pl.col("n_train") == 0).then(POP_BUCKETS)
                          .otherwise((pl.col("cum_before") * POP_BUCKETS).floor().clip(0, POP_BUCKETS - 1) + 1)
                          .cast(pl.Int32).alias("bucket")))


def populerlik_yanliligi(res: dict, veri: Veri, sp) -> pl.DataFrame:
    """Aşama 6: kapsama@10, ilk-100 payı, 5 kovalı pay (top-10 önerileri üzerinden).
    Kovalar eşit SATIŞ payıdır: havuz n_train'e göre azalan (eşitlikte tie_key) sıralanır; birikimli satış payı
    %20, %40, %60, %80 sınırlarıyla 5 kova (1 = en popüler; hiç satılmamış ürünler kova 5)."""
    tie = (veri.item_dyn.select("item_idx", "n_train")
           .with_columns(((pl.col("item_idx").cast(pl.UInt64) * 2654435761) % 2**32).alias("tk")))
    rows = []
    for pool, r in res.items():
        items = pop_kovalari(pl.DataFrame({"item_idx": veri.wd.pools[pool]}).join(tie, on="item_idx", how="left"))
        n = items.height
        for task in sp.TASKS:
            top10 = r["preds"].filter((pl.col("task") == task) & (pl.col("rank") <= 10)) \
                .join(items.select("item_idx", "pop_rank", "bucket"), on="item_idx", how="left")
            row = {"task": task, "scope": sp.SCOPE_OF_POOL[pool], "n_recs": top10.height, "pool_size": n,
                   "coverage@10": top10["item_idx"].n_unique() / n,
                   "top100_share": float((top10["pop_rank"] < 100).mean())}
            for b in range(1, POP_BUCKETS + 1):
                row[f"bucket{b}_share"] = float((top10["bucket"] == b).mean())
            rows.append(row)
    return pl.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Eğitim döngüsü ve kayıt
# --------------------------------------------------------------------------------------
def epoch0_kontrolu(model, pool_size: int, m0: dict) -> None:
    """K25: kayıp rastgele referansta, eğitimsiz Recall rastgele düzeyinde olmalı; değilse DUR."""
    if model.loss_type == "bpr":
        l0, exp = model.initial_loss(), math.log(2)
        assert abs(l0 - exp) <= 0.05, f"DUR (K25): ilk BPR kaybı {l0:.4f}, beklenen ≈ {exp:.4f}"
    elif model.loss_type == "softmax":
        l0, exp = model.initial_loss(), math.log(model.n_softmax_classes())
        assert abs(l0 - exp) <= 0.1 * exp, f"DUR (K25): ilk softmax kaybı {l0:.3f}, beklenen ≈ {exp:.3f}"
    level = min(1.0, K_TOP / pool_size)
    assert m0["recall@20"] <= 5 * level + 0.005, \
        f"DUR (K25): eğitimsiz recall@20 {m0['recall@20']:.4f} rastgele düzeyin ({level:.5f}) çok üstünde"


def _torch_mu(state) -> bool:
    try:
        import torch
    except ImportError:
        return False
    if torch.is_tensor(state):
        return True
    if isinstance(state, dict):
        return any(_torch_mu(v) for v in state.values())
    if isinstance(state, (list, tuple)):
        return any(_torch_mu(v) for v in state)
    return False


def agirlik_kaydet(state, out: Path, sfx: str) -> Path:
    """K28: PyTorch ağırlıkları best{sfx}.pt (torch.save), diğerleri best{sfx}.pkl."""
    if _torch_mu(state):
        import torch
        p = out / f"best{sfx}.pt"
        torch.save(state, p)
    else:
        p = out / f"best{sfx}.pkl"
        with open(p, "wb") as f:
            pickle.dump(state, f)
    return p


def kod_surumu(model) -> dict:
    """Koşuyu üreten kodun sürümü (K28 ek): şablonun ve model dosyasının sha256'sı. Kaggle not defterleri
    şablonun gömülü kopyasını taşır; eski kopyayla üretilmiş kırılım/popbias tabloları bununla ayırt edilir.
    Model sınıfı not defterinde tanımlıysa (dosyası yoksa) sınıfın kaynak metninin sha256'sı alınır."""
    out = {"template_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    cls = type(model)
    mod = sys.modules.get(cls.__module__)
    f = getattr(mod, "__file__", None)
    if f and cls.__module__ != "__main__" and Path(f).is_file():
        out["model_file"] = Path(f).name
        out["model_sha256"] = hashlib.sha256(Path(f).read_bytes()).hexdigest()
    else:
        try:
            out["model_file"] = f"{cls.__module__}.{cls.__name__} (kaynak metni)"
            out["model_sha256"] = hashlib.sha256(inspect.getsource(cls).encode()).hexdigest()
        except (OSError, TypeError):
            out["model_file"], out["model_sha256"] = f"{cls.__module__}.{cls.__name__}", None
    return out


def _gpu_adi(cihaz: str) -> str | None:
    """K33'ün "en ucuz" karşılaştırması için: koşunun GPU modeli (CPU'da None)."""
    if not cihaz.startswith("cuda") or "torch" not in sys.modules:
        return None
    try:
        return sys.modules["torch"].cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        return None


def _versions() -> dict:
    out = {"python": platform.python_version(), "polars": pl.__version__, "numpy": np.__version__}
    for lib in ("torch", "implicit", "torch_geometric", "scipy"):
        try:
            out[lib] = importlib.import_module(lib).__version__
        except Exception:  # noqa: BLE001
            pass
    return out


def _senkron() -> None:
    """GPU'da kuyruktaki işleri bekler (süre ölçümü fit_epoch'un gerçek süresini görsün)."""
    t = sys.modules.get("torch")
    if t is not None and t.cuda.is_available() and t.cuda.is_initialized():
        t.cuda.synchronize()


class _FitSaati:
    """Saf eğitim süresi (K33 "en ucuz"): yalnızca fit_epoch çağrıları; değerlendirme ve kurulum dahil değil."""

    def __init__(self, model):
        self.model, self.sn = model, 0.0

    def __call__(self, ep: int):
        _senkron()
        t = time.perf_counter()
        kayip = self.model.fit_epoch(ep)
        _senkron()
        self.sn += time.perf_counter() - t
        return kayip


def kos(model_kur: Callable[[Veri, dict, int], Any], *, model_adi: str, varyant: str, config: dict,
        paket: str, pencere: str, seed: int = 42, cikti: str = "/kaggle/working/results",
        cold_support: str = "none", sure_butcesi: int = TIME_BUDGET_SEC, test_onay: bool = False,
        sabit_epoch: int | None = None, epoch0: bool = True, device: str = "cpu") -> dict:
    """Bir koşu: (paket, pencere, seed). model_kur(veri, config, seed) -> ModelArayuzu nesnesi.
    Çıktı: {cikti}/{sample_id}/{model_adi}/{pencere}/{varyant}/ altında K28 dosyaları (seed'li adlarla).
    sample_id paketten gelir (hm-v1-smoke | hm-v1-tune | hm-v1): ayar koşuları, K33 doğrulaması ve asıl
    koşular birbirinin üstüne yazılmaz; Aşama 11 seçilen varyantın klasörünü alır.

    Test kipi (K6, K35, K36): pencere="test" yalnızca test_onay=True ile; epoch'lu modellerde sabit_epoch
    zorunludur. `device` yalnızca geriye uyumluluk içindir: params.json'daki cihaz modelin kendi `device`
    özelliğinden alınır (yoksa "cpu"). Kod sürümü (şablon + model sha256) params.json ve run_manifest'e yazılır.
    Testte epoch 0 metriği, epoch arası değerlendirme, erken durdurma ve en iyi epoch seçimi
    YOKTUR; tam olarak sabit_epoch kadar eğitilir ve son epoch puanlanır."""
    pkg = paket_bul(paket)
    re, tk, sp, cfg = puanlayici_yukle(pkg)
    data_version, sample_id = cfg["data_version"], cfg["package"]["sample_id"]
    veri = veri_yukle(pkg, pencere, sp, test_onay=test_onay)
    np.random.seed(seed)
    model = model_kur(replace(veri, wd=None), config, seed)   # model hedeflere erişemez
    test_kipi = pencere == "test"
    if test_kipi and model.epoch_based and (sabit_epoch is None or sabit_epoch < 1):
        raise ValueError("DUR (K35/K36): test penceresinde sabit_epoch (cv1/cv2/val en iyi epoch'larının alt "
                         "medyanı) zorunludur")
    out = Path(cikti) / sample_id / model_adi / pencere / varyant
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    fit = _FitSaati(model)
    curve = []
    if test_kipi:  # K36: değerlendirme yok, sabit epoch, son epoch puanlanır
        n_ep = sabit_epoch if model.epoch_based else 1
        for ep in range(1, n_ep + 1):
            loss = fit(ep)
            curve.append({"epoch": ep, "loss": loss})
            print(f"  epoch {ep:3d} kayıp={loss}", flush=True)
        best = {"epoch": n_ep, "state": model.get_state()}
        stopped_by = "fixed_epochs" if model.epoch_based else "single_fit"
        return _bitir(model, veri, tk, sp, re, data_version, sample_id, out, seed, curve, best, stopped_by,
                      time.time() - t0, model_adi, varyant, pencere, paket, device, cold_support, config, None,
                      fit.sn)

    sample = dogrulama_ornegi(veri.wd)
    stopped_by = "single_fit"
    if model.epoch_based:   # epoch 0 ölçümü ve K25 yalnızca epoch'lu modellerde (ALS gibi modeller eğitimsiz puanlayamaz)
        m0 = ornek_ndcg10(model, veri.wd, tk, re, sample)
        curve.append({"epoch": 0, "loss": model.initial_loss() if model.loss_type != "none" else None, **m0})
        if epoch0:
            epoch0_kontrolu(model, veri.wd.pools["warm"].len(), m0)
        best = {"epoch": 0, "ndcg@10": m0["ndcg@10"], "state": model.get_state()}
        stopped_by = "max_epochs"
        for ep in range(1, MAX_EPOCHS + 1):
            loss = fit(ep)
            m = ornek_ndcg10(model, veri.wd, tk, re, sample)
            curve.append({"epoch": ep, "loss": loss, **m})
            print(f"  epoch {ep:3d} kayıp={loss} ndcg@10={m['ndcg@10']:.5f}", flush=True)
            if m["ndcg@10"] > best["ndcg@10"]:
                best = {"epoch": ep, "ndcg@10": m["ndcg@10"], "state": model.get_state()}
            if ep - best["epoch"] >= PATIENCE:
                stopped_by = "patience"
                break
            if time.time() - t0 > sure_butcesi:
                stopped_by = "time_budget"
                break
        model.set_state(best["state"])
    else:
        fit(1)
        m = ornek_ndcg10(model, veri.wd, tk, re, sample)
        curve.append({"epoch": 1, "loss": None, **m})
        best = {"epoch": 1, "ndcg@10": m["ndcg@10"], "state": model.get_state()}
    return _bitir(model, veri, tk, sp, re, data_version, sample_id, out, seed, curve, best, stopped_by,
                  time.time() - t0, model_adi, varyant, pencere, paket, device, cold_support, config, sample, fit.sn)


def _bitir(model, veri, tk, sp, re, data_version, sample_id, out, seed, curve, best, stopped_by, train_seconds,
           model_adi, varyant, pencere, paket, device, cold_support, config, sample, fit_seconds: float) -> dict:
    res = tam_puanla(model, veri.wd, tk, sp, data_version, sample_id)   # tam pencere bir kez (K22)
    sfx = f"_seed{seed}"
    pl.concat([r["summary"] for r in res.values()]).with_columns(pl.lit(seed).alias("seed")) \
        .write_csv(out / f"summary{sfx}.csv")
    pl.concat([r["per_user"] for r in res.values()]).write_parquet(out / f"per_user_metrics{sfx}.parquet")
    for pool, r in res.items():
        r["preds"].write_parquet(out / f"predictions_top20_{pool}{sfx}.parquet")
    kirilimlar(res, veri, re, sp).write_csv(out / f"groups{sfx}.csv")
    populerlik_yanliligi(res, veri, sp).write_csv(out / f"popbias{sfx}.csv")
    pl.DataFrame(curve, infer_schema_length=None).write_csv(out / f"curve{sfx}.csv")
    agirlik_kaydet(best["state"], out, sfx)
    kod = kod_surumu(model)
    gercek_cihaz = str(getattr(model, "device", "cpu"))   # modelin gerçekten kullandığı cihaz (yoksa CPU)
    (out / f"run_manifest{sfx}.json").write_text(json.dumps(
        {p: {**r["manifest"], **kod} for p, r in res.items()}, indent=2, ensure_ascii=False))
    n_ep = max(1, sum(1 for c in curve if c.get("epoch", 0) >= 1))
    params = {"model": model_adi, "variant": varyant, "seed": seed, "window": pencere, "package": paket,
              "sample_id": sample_id, "best_epoch": best["epoch"], "stopped_by": stopped_by,
              "train_seconds": round(train_seconds, 1),             # duvar saati: eğitim + epoch arası değerlendirme
              "epoch_seconds": round(train_seconds / n_ep, 2),
              "fit_seconds": round(fit_seconds, 2),                  # saf eğitim (yalnızca fit_epoch; K33 "en ucuz")
              "fit_epoch_seconds": round(fit_seconds / n_ep, 3),
              "gpu": _gpu_adi(gercek_cihaz), "device": gercek_cihaz, "library_versions": _versions(),
              "code": kod,
              "cold_support": cold_support, "config": config,
              "val_sample": None if sample is None else {"n": int(sample.size), "seed": VAL_SAMPLE_SEED}}
    (out / f"params{sfx}.json").write_text(json.dumps(params, indent=2, ensure_ascii=False, default=str))
    t1 = res["warm"]["summary"].filter(pl.col("task") == "next_distinct")
    print(f"[{model_adi}/{varyant}/{pencere}/seed{seed}] en iyi epoch={best['epoch']} durma={stopped_by} "
          f"next_distinct T1 NDCG@10={float(t1['ndcg@10'][0]):.5f} -> {out}", flush=True)
    return {"params": params, "results": res, "out": out}


def sorgu_ani_testi(model_kur, config: dict, paket: str, pencere: str = "val", n: int = 60, seed: int = 42) -> bool:
    """K27: kesim ve sonrasındaki TÜM olaylar ve bu pencerenin hedefleri rastgele ürünlerle değiştirilir,
    sonraki pencerelerin klasörleri silinir; 60 müşterinin top-20'si değişmemeli. Bozma paketin geçici bir
    KOPYASINDA yapılır; modelin bellekten ya da diskten okuduğu gelecek bilgisi de yakalanır.
    Model aynı seed'le deterministik eğitilmeli (gerekirse küçük yapılandırma + CPU)."""
    pkg = paket_bul(paket)
    re, tk, sp, _ = puanlayici_yukle(pkg)
    cut = date.fromisoformat(sp.WINDOWS[pencere][0])
    rng = np.random.default_rng(seed)
    torch_mod = sys.modules.get("torch")
    eski_thread = torch_mod.get_num_threads() if torch_mod else None
    if torch_mod:   # çok iş parçacıklı toplama sırası ~1e-9 gürültü üretir; test bit bit deterministik olsun
        torch_mod.set_num_threads(1)
    try:
        return _sorgu_ani(model_kur, config, pkg, pencere, n, seed, re, tk, sp, cut, rng)
    finally:
        if torch_mod:
            torch_mod.set_num_threads(eski_thread)


def _sorgu_ani(model_kur, config, pkg, pencere, n, seed, re, tk, sp, cut, rng) -> bool:

    def _run(p: Path, custs=None):
        v = veri_yukle(p, pencere, sp)
        np.random.seed(seed)
        m = model_kur(replace(v, wd=None), config, seed)
        if m.epoch_based:
            for ep in range(1, 3):
                m.fit_epoch(ep)
        else:
            m.fit_epoch(1)
        custs = dogrulama_ornegi(v.wd, n=n, seed=27) if custs is None else custs
        return custs, tahmin(m, v.wd, tk, custs, "next_distinct", "full").sort("cust_idx", "rank")

    custs, a = _run(pkg)
    with tempfile.TemporaryDirectory() as tmp:
        cp = Path(tmp) / pkg.name
        shutil.copytree(pkg, cp)
        ev = pl.read_parquet(cp / "events.parquet")
        fut = ev["date"] >= cut
        ev.with_columns(pl.when(fut).then(pl.Series(rng.integers(0, 105_542, ev.height), dtype=pl.Int32))
                        .otherwise(pl.col("item_idx")).alias("item_idx")).write_parquet(cp / "events.parquet")
        for w in sp.WINDOWS:
            wcut = date.fromisoformat(sp.WINDOWS[w][0])
            if wcut > cut:      # sonraki pencereler (ör. test/blocks_train bu pencerenin hedef haftasını içerir)
                shutil.rmtree(cp / w)
            elif wcut == cut:
                t = pl.read_parquet(cp / w / "targets.parquet")
                t.with_columns(pl.Series("item_idx", rng.integers(0, 105_542, t.height), dtype=pl.Int32)) \
                    .write_parquet(cp / w / "targets.parquet")
        try:
            _, b = _run(cp, custs)
        except Exception as e:  # noqa: BLE001 -- silinen gelecek dosyasına erişim de sızıntıdır
            print(f"[K27] sorgu anı değişmezliği: BAŞARISIZ (bozulmuş kopyada hata: {type(e).__name__}: {e})")
            return False
    ok = a.select("cust_idx", "rank", "item_idx").equals(b.select("cust_idx", "rank", "item_idx"))
    print(f"[K27] sorgu anı değişmezliği: {'GEÇTİ' if ok else 'BAŞARISIZ'} ({custs.size} müşteri)")
    return ok


# --------------------------------------------------------------------------------------
# Örnek model: popülerlik (şablonun doğrulama kapısı; R1/R2 ile birebir aynı olmalı)
# --------------------------------------------------------------------------------------
class PopulerlikModeli:
    """Eğitimsiz referans: skor = item_dyn sütunu (R1: n_train, R2: n_last{W}). Şablon testidir."""
    epoch_based = False
    loss_type = "none"

    def __init__(self, veri: Veri, config: dict, seed: int):
        col = config.get("kolon", "n_last14")
        self.score = np.zeros(veri.n_items, dtype=np.float64)
        d = veri.item_dyn.select("item_idx", col)
        self.score[d["item_idx"].to_numpy()] = d[col].to_numpy().astype(np.float64)

    def initial_loss(self):
        return None

    def n_softmax_classes(self):
        return None

    def fit_epoch(self, epoch):
        return None

    def score_batch(self, cust_idx, item_idx):
        return np.broadcast_to(self.score[item_idx], (len(cust_idx), len(item_idx)))

    def get_state(self):
        return None

    def set_state(self, state):
        pass
