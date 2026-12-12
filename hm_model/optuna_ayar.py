"""Optuna ile ayar ve sonraki aşamalar (Ekip kararları madde 10). Bütün modeller aynı betiği kullanır.

Danışmanın isteğiyle Aşama 7'deki sabit tarama (K31: baz + 4 varyant) yerine Optuna kullanılır; K31'in eşit bütçe
ilkesi korunur (her modele aynı sayıda deneme), K32 eşiği ve K33 doğrulaması aynı mantıkla kalır. Şablon, veri,
puanlayıcı değişmez; Optuna yalnızca hangi ayarın deneneceğini seçer.

Protokol:
- Ayar (`ayar`): `hm-v1-tune`, val, seed 42, toplam N_DENEME tamamlanmış deneme. Deneme 0 ve 1 baz ayardır
  (eşik K32 = max(|d0 − d1|, 0,001); baz her zaman karşılaştırmada). Kalanlar TPE ile modelin `ARAMA_ALANI`'ndan.
  Örnekleyici her denemede `TPESampler(seed=42 + tamamlanan deneme sayısı)` ile yeniden kurulur: oturum yarıda
  kesilip devam ettirilse de aynı geçmişten aynı deneme gelir. Denemeler sırayla (paralel değil) koşulur.
  Hedef: tam pencere `next_distinct` T1 NDCG@10 (`summary_seed42.csv`).
  Durum SQLite'ta ({sonuclar}/optuna/{model}.db): Kaggle oturumu kapanırsa önceki çıktı Input olarak eklenip
  kaldığı yerden sürer. Yarıda kalan deneme FAIL sayılır, yerine yenisi koşulur.
- Doğrulama (`dogrula`, K33): bazı eşikten fazla geçen denemelerden en iyisinin eşik içinde kalanlar (en iyi
  dahil) adaydır; birden çok aday varsa **en ucuzu**, yani ayar koşusunda ölçülen saf eğitim süresi
  (`train_seconds`, seed 42) en kısa olan seçilir (K33'ün "en ucuz" yargı kararı; Ekip kararları madde 13, onay bekliyor).
  Seçilen aday ve baz `hm-v1` val'de seed 42/43/44 ile koşulur; aday yalnızca ort3(aday) − ort3(baz) > eşik ise
  seçilir, yoksa baz.
- Aşama 8 (`ana`): seçilen ayar, `hm-v1`, val/cv1/cv2 × 42/43/44; sonunda 9 en iyi epoch ve alt medyan (madde 8).
- Aşama 9 (`test`): `--test-onay` ve (epoch'lu modelde) `--sabit-epoch N`; N test öncesi commit edilmiş olmalı
  (madde 8). Her seed bir kez.
Oturum sınırı (`--en-fazla-kosu N`, Kaggle'ın 12 saatlik oturumu için): adım bu oturumda en fazla N yeni koşu
yapar ve normal biter; aynı adım önceki çıktı Input olarak eklenip yeniden çalıştırılınca kalan koşulara devam eder
(var olan koşular atlanır, Optuna denemeleri aynı sırayla sürer). Sınır sonuçları değiştirmez.
Klasör adı (varyant): `optuna_{deneme:03d}`; baz = `optuna_000`. Her koşunun `config`'inde `ayar_yontemi` ve
`optuna_deneme` yazar. Tablo: `{tuning}/{model}_optuna.csv`.

Kullanım (repo kökünden):
  python -m hm_model.optuna_ayar ayar    --model als --paketler ~/hm_data/packages --sonuclar ~/hm_data/results_optuna
  python -m hm_model.optuna_ayar dogrula --model als ...
  python -m hm_model.optuna_ayar ana     --model als ...
  python -m hm_model.optuna_ayar test    --model lightfm --kip hibrit --test-onay --sabit-epoch 5 ...
LightFM: ayar hibrit kipte yapılır; id kipi hibritte seçilen ayarı kullanır (madde 6), `ana`/`test` `--kip id` ile.
Two-Tower aynı düzende: ayar `featid` kipinde; `feat` (kimliksiz, ablation A2) onun seçimini kullanır.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import polars as pl

from hm_model import sablon as S

N_DENEME = 20               # madde 10: bütün modellerde aynı
ESIK_ALT = 0.001            # K32
YONTEM = "optuna-v1"
TUNE, ANA = "hm-v1-tune", "hm-v1"
SEEDLER = (42, 43, 44)
COLD = {"als": "none", "lightgcn": "none", "lightfm_id": "none", "lightfm_hibrit": "S1", "mlp": "S1",
        "lightgcn_zaman": "none", "lightfm_zaman_id": "none", "lightfm_zaman_hibrit": "S1", "mlp_zaman": "S1",
        "sasrec": "none", "bert4rec": "none", "srgnn": "none", "graphsage": "S1", "two_tower_featid": "S1",
        "two_tower_feat": "S1"}
# Kipli modeller: ayar ilk kipte yapılır, öbür kip onun seçtiği ayarı kullanır (madde 6; Two-Tower feat = ablation A2)
KIPLI = {"lightfm": "hibrit", "lightfm_zaman": "hibrit", "two_tower": "featid"}
SUTUNLAR = ["deneme", "varyant", "params", "ndcg10_val", "recall10_val", "best_epoch", "train_seconds",
            "delta_vs_base", "threshold", "exceeded", "k33_aday", "validated_3seed", "selected"]


def sid(paket: str) -> str:
    """Paket adı -> sonuç klasöründeki sample_id (Kaggle'da hm-v1-ana, sonuçta hm-v1)."""
    ad = Path(paket).name
    return ANA if ad in ("hm-v1-ana", ANA) else ad


def varyant_adi(n: int) -> str:
    return f"optuna_{n:03d}"


def model_yukle(model: str, kip: str | None):
    mod = importlib.import_module(f"hm_model.{model}")
    ad = model if kip is None else f"{model}_{kip}"
    ekstra = {} if kip is None else {"kip": kip}
    if not hasattr(mod, "ARAMA_ALANI"):
        raise SystemExit(f"DUR: hm_model/{model}.py içinde ARAMA_ALANI yok (madde 10)")
    return mod, ad, ekstra


def coz(mod, params: dict) -> dict:
    """Optuna parametrelerini model yapılandırmasına çevirir (ör. MLP '128-64' -> [128, 64])."""
    return mod.ayar_coz(params) if hasattr(mod, "ayar_coz") else dict(params)


def baz_params(mod) -> dict:
    """BAZ'ın arama alanı karşılığı (deneme 0 ve 1)."""
    out = {}
    for k, spec in mod.ARAMA_ALANI.items():
        v = mod.BAZ[k]
        if spec[0] == "kat" and isinstance(v, list):
            v = "-".join(str(x) for x in v)
        out[k] = v
    return out


def ornekle(trial, alan: dict) -> dict:
    p = {}
    for k, spec in alan.items():
        tur = spec[0]
        if tur == "kat":
            p[k] = trial.suggest_categorical(k, spec[1])
        elif tur == "log":
            p[k] = trial.suggest_float(k, spec[1], spec[2], log=True)
        elif tur == "float":
            p[k] = trial.suggest_float(k, spec[1], spec[2])
        elif tur == "int":
            p[k] = trial.suggest_int(k, spec[1], spec[2])
        else:
            raise ValueError(f"bilinmeyen arama türü: {spec}")
    return p


def _yapilandirma(mod, ekstra: dict, params: dict, deneme: int) -> dict:
    return {**mod.BAZ, **coz(mod, params), **ekstra, "ayar_yontemi": YONTEM, "optuna_deneme": deneme}


def _ozet(sonuclar, sample_id, ad, pencere, varyant, seed) -> dict:
    d = Path(sonuclar) / sample_id / ad / pencere / varyant
    r = pl.read_csv(d / f"summary_seed{seed}.csv").filter((pl.col("task") == "next_distinct") & (pl.col("scope") == "T1"))
    p = json.loads((d / f"params_seed{seed}.json").read_text(encoding="utf-8"))
    return {"ndcg": float(r["ndcg@10"][0]), "recall": float(r["recall@10"][0]), "best_epoch": p["best_epoch"],
            "train_seconds": p.get("train_seconds")}


class OturumSiniri(Exception):
    """Bu oturumdaki yeni koşu sınırı doldu (`--en-fazla-kosu`); adım sonraki oturumda kaldığı yerden sürer."""


def _sinir_doldu(a) -> bool:
    return getattr(a, "en_fazla_kosu", None) is not None and getattr(a, "_yeni_kosu", 0) >= a.en_fazla_kosu


def _kos(a, mod, ad, cfg, paket, pencere, varyant, seed, sure_dk, **kw) -> None:
    if (Path(a.sonuclar) / sid(paket) / ad / pencere / varyant / f"params_seed{seed}.json").exists():
        print(f"ATLA (var): {sid(paket)}/{ad}/{pencere}/{varyant}/seed{seed}", flush=True)
        return
    if _sinir_doldu(a):
        raise OturumSiniri()
    a._yeni_kosu = getattr(a, "_yeni_kosu", 0) + 1
    yol = str(Path(a.paketler) / paket) if a.paketler else paket       # boşsa paket adıyla aranır (Kaggle)
    S.kos(mod.model_kur, model_adi=ad, varyant=varyant, config=cfg, paket=yol,
          pencere=pencere, seed=seed, cikti=a.sonuclar, cold_support=COLD.get(ad, "none"),
          sure_butcesi=sure_dk * 60, **kw)


# ----------------------------------------------------------------------------------------------------------------
def calisma(a, ad: str):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    db = Path(a.sonuclar) / "optuna" / f"{ad}.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    return optuna.create_study(study_name=ad, storage=f"sqlite:///{db}", direction="maximize", load_if_exists=True)


def ayar(a) -> None:
    import optuna
    from optuna.trial import TrialState
    mod, ad, ekstra = model_yukle(a.model, a.kip)
    st = calisma(a, ad)
    for t in st.trials:                                   # önceki oturumda yarıda kalan deneme
        if t.state == TrialState.RUNNING:
            st.tell(t.number, state=TrialState.FAIL)
            print(f"deneme {t.number} yarıda kalmıştı: FAIL", flush=True)

    def hedef(trial):
        p = ornekle(trial, mod.ARAMA_ALANI)
        v = varyant_adi(trial.number)
        print(f"=== {ad} deneme {trial.number} ({v}): {p}", flush=True)
        _kos(a, mod, ad, _yapilandirma(mod, ekstra, p, trial.number), a.paket_tune, "val", v, 42, a.sure_dk)
        o = _ozet(a.sonuclar, sid(a.paket_tune), ad, "val", v, 42)
        trial.set_user_attr("recall10", o["recall"])
        trial.set_user_attr("best_epoch", o["best_epoch"])
        trial.set_user_attr("train_seconds", o["train_seconds"])
        return o["ndcg"]

    while True:
        tamam = [t for t in st.trials if t.state == TrialState.COMPLETE]
        if len(tamam) >= a.n_deneme:
            break
        if _sinir_doldu(a):                               # deneme başlamadan dur: yarım deneme (FAIL) kalmaz
            print(f"[{ad}] oturum sınırı: bu oturumda {a._yeni_kosu} deneme koşuldu, {len(tamam)}/{a.n_deneme} tamam. "
                  "Aynı adımı önceki çıktıyı Input olarak ekleyip yeniden çalıştırın.", flush=True)
            break
        bekleyen = [t for t in st.trials if t.state == TrialState.WAITING]
        if len(tamam) < 2 and not bekleyen:               # deneme 0 ve 1 = baz (K32 eşiği)
            st.enqueue_trial(baz_params(mod))
        st.sampler = optuna.samplers.TPESampler(seed=42 + len(tamam))
        st.optimize(hedef, n_trials=1, catch=())
    tablo_yaz(a, ad, mod)


def tablo(a, ad: str, mod) -> tuple[pl.DataFrame, dict]:
    from optuna.trial import TrialState
    st = calisma(a, ad)
    tamam = sorted((t for t in st.trials if t.state == TrialState.COMPLETE), key=lambda t: t.number)
    if len(tamam) < 2:
        raise SystemExit("DUR: en az iki tamamlanmış deneme (baz, baz tekrarı) gerekli")
    b0, b1 = tamam[0], tamam[1]                            # ilk iki tamamlanan deneme baz (ayar() sırası)
    bazp = baz_params(mod)
    for b in (b0, b1):
        if set(b.params) != set(bazp) or any(
                (b.params[k] != v) if not isinstance(v, float) else abs(b.params[k] - v) > 1e-12 * max(1, abs(v))
                for k, v in bazp.items()):
            raise SystemExit(f"DUR (K32): deneme {b.number} baz ayar değil: {b.params} != {bazp}")
    esik = max(abs(b0.value - b1.value), ESIK_ALT)
    adaylar = [t for t in tamam if t.number not in (b0.number, b1.number)]
    asanlar = [t for t in adaylar if t.value - b0.value > esik]
    asti = bool(asanlar)
    en_yuksek = max(adaylar, key=lambda t: (t.value, -t.number)) if adaylar else None
    k33 = []                                               # K33 adayları: en iyinin eşik içindekiler (en iyi dahil)
    sure = {}
    if asti:
        k33 = [t for t in asanlar if en_yuksek.value - t.value <= esik]
        if len(k33) > 1:                                   # K33: birden çok aday -> en ucuz (saf eğitim süresi)
            for t in k33:
                sure[t.number] = _egitim_suresi(a, ad, t)
            eksik = [n for n, x in sure.items() if x is None]
            if eksik:
                raise SystemExit(f"DUR (K33, K46): deneme {eksik} için eğitim süresi (train_seconds) yok; "
                                 "en ucuz aday seçilemez")
            en_iyi = min(k33, key=lambda t: (sure[t.number], -t.value, t.number))
        else:
            en_iyi = k33[0]
    else:
        en_iyi = en_yuksek
    durum = {"esik": esik, "baz": b0.number, "en_iyi": None if en_iyi is None else en_iyi.number, "asti": asti,
             "n": len(tamam), "en_yuksek": None if en_yuksek is None else en_yuksek.number,
             "k33_adaylar": [t.number for t in k33], "k33_kural": "en kısa train_seconds" if len(k33) > 1 else None}
    dogru, secilen = None, None
    if len(tamam) >= a.n_deneme:
        if not asti:
            secilen = b0.number
        else:
            mv = _ort3(a, ad, varyant_adi(en_iyi.number))
            mb = _ort3(a, ad, varyant_adi(b0.number))
            if mv is not None and mb is not None:
                dogru = (mv - mb) > esik
                secilen = en_iyi.number if dogru else b0.number
                durum.update(ort3_en_iyi=mv, ort3_baz=mb)
    durum["secilen"] = secilen
    rows = [{"deneme": t.number, "varyant": varyant_adi(t.number), "params": json.dumps(t.params, sort_keys=True),
             "ndcg10_val": t.value, "recall10_val": t.user_attrs.get("recall10"),
             "best_epoch": t.user_attrs.get("best_epoch"),
             "train_seconds": sure.get(t.number, t.user_attrs.get("train_seconds")),
             "delta_vs_base": t.value - b0.value, "threshold": esik,
             "exceeded": t.value - b0.value > esik and t.number not in (b0.number, b1.number),
             "k33_aday": t.number in durum["k33_adaylar"],
             "validated_3seed": dogru if (en_iyi is not None and t.number == en_iyi.number and asti) else None,
             "selected": secilen is not None and t.number == secilen} for t in tamam]
    return pl.DataFrame(rows, schema_overrides={"validated_3seed": pl.Boolean, "train_seconds": pl.Float64}) \
        .select(SUTUNLAR), durum


def _egitim_suresi(a, ad: str, t) -> float | None:
    """Denemenin ayar koşusundaki saf eğitim süresi (sn): Optuna kaydı, yoksa koşunun params dosyası."""
    if t.user_attrs.get("train_seconds") is not None:
        return float(t.user_attrs["train_seconds"])
    f = Path(a.sonuclar) / sid(a.paket_tune) / ad / "val" / varyant_adi(t.number) / "params_seed42.json"
    if not f.exists():
        return None
    x = json.loads(f.read_text(encoding="utf-8")).get("train_seconds")
    return None if x is None else float(x)


def _ort3(a, ad, varyant) -> float | None:
    try:
        return sum(_ozet(a.sonuclar, sid(a.paket_ana), ad, "val", varyant, s)["ndcg"] for s in SEEDLER) / len(SEEDLER)
    except FileNotFoundError:
        return None


def tablo_yaz(a, ad: str, mod) -> dict:
    df, durum = tablo(a, ad, mod)
    out = Path(a.tuning)
    out.mkdir(parents=True, exist_ok=True)
    df.write_csv(out / f"{ad}_optuna.csv")
    with pl.Config(tbl_rows=50, fmt_str_lengths=80):
        print(df.select("deneme", "params", "ndcg10_val", "delta_vs_base", "exceeded", "selected"))
    print(f"[{ad}] {durum}  -> {out / f'{ad}_optuna.csv'}", flush=True)
    return durum


def dogrula(a) -> None:
    mod, ad, ekstra = model_yukle(a.model, a.kip)
    df, durum = tablo(a, ad, mod)
    if durum["n"] < a.n_deneme:
        raise SystemExit(f"DUR: {durum['n']}/{a.n_deneme} deneme tamam; önce `ayar`")
    if durum["asti"]:
        for n in (durum["en_iyi"], durum["baz"]):          # K33: aşan deneme ve baz, hm-v1 val, 3 seed
            p = json.loads(df.filter(pl.col("deneme") == n)["params"][0])
            for s in SEEDLER:
                _kos(a, mod, ad, _yapilandirma(mod, ekstra, p, n), a.paket_ana, "val", varyant_adi(n), s, 150)
    else:
        print(f"[{ad}] hiçbir deneme bazı eşikten ({durum['esik']:.5f}) fazla geçmedi: baz seçilir (K33 gerekmez)")
    tablo_yaz(a, ad, mod)


def secilen(a, ayar_adi: str, mod) -> tuple[int, dict]:
    f = Path(a.tuning) / f"{ayar_adi}_optuna.csv"
    sec = pl.read_csv(f).filter(pl.col("selected"))
    if sec.height != 1:
        raise SystemExit(f"DUR: {f} içinde seçilmiş tek deneme yok (önce `dogrula`)")
    return int(sec["deneme"][0]), json.loads(sec["params"][0])


def _ayar_adi(a) -> str:
    return f"{a.model}_{KIPLI[a.model]}" if a.model in KIPLI else a.model   # madde 6: öbür kip ayar kipinin seçimini kullanır


def ana(a) -> None:
    mod, ad, ekstra = model_yukle(a.model, a.kip)
    n, p = secilen(a, _ayar_adi(a), mod)
    v = varyant_adi(n)
    for pencere in ("val", "cv1", "cv2"):                  # Aşama 8 (K34)
        for s in SEEDLER:
            _kos(a, mod, ad, _yapilandirma(mod, ekstra, p, n), a.paket_ana, pencere, v, s, 150)
    e = []
    for pencere in ("cv1", "cv2", "val"):
        for s in SEEDLER:
            b = _ozet(a.sonuclar, sid(a.paket_ana), ad, pencere, v, s)["best_epoch"]
            print(f"  {pencere} seed{s}: en iyi epoch {b}")
            e.append(b)
    print(f"[{ad}] seçilen {v} {p}; K35 (madde 8): e = {sorted(e)} -> sabit_epoch = {sorted(e)[(len(e) - 1) // 2]} "
          f"(test öncesi commit edilmeden test koşulmaz)", flush=True)


def test(a) -> None:
    mod, ad, ekstra = model_yukle(a.model, a.kip)
    n, p = secilen(a, _ayar_adi(a), mod)
    if not a.test_onay:
        raise SystemExit("DUR (K6): test için --test-onay gerekir")
    # epoch'lu modelde --sabit-epoch yoksa şablon durur (K35/K36); değer test öncesi commit edilmiş olmalı (madde 8)
    for s in SEEDLER:
        _kos(a, mod, ad, _yapilandirma(mod, ekstra, p, n), a.paket_ana, "test", varyant_adi(n), s, 150,
             test_onay=True, sabit_epoch=a.sabit_epoch)


def main(argv=None) -> None:
    ev = Path.home() / "hm_data"
    ap = argparse.ArgumentParser()
    ap.add_argument("adim", choices=["ayar", "dogrula", "ana", "test", "tablo"])
    ap.add_argument("--model", required=True, help="hm_model altındaki modül: als | lightfm | mlp | lightgcn | lightfm_zaman | mlp_zaman | "
                    "lightgcn_zaman | sasrec | bert4rec | srgnn | graphsage | two_tower")
    ap.add_argument("--kip", default=None, help="lightfm / lightfm_zaman: hibrit | id; two_tower: featid | feat")
    ap.add_argument("--paketler", default=str(ev / "packages"),
                    help="paket klasörlerinin üstü; Kaggle'da \"\" (paket /kaggle/input altında adıyla aranır)")
    ap.add_argument("--paket-tune", default="hm-v1-tune")
    ap.add_argument("--paket-ana", default="hm-v1", help="yerelde hm-v1, Kaggle'da hm-v1-ana")
    ap.add_argument("--sonuclar", default=str(ev / "results_optuna"))
    ap.add_argument("--tuning", default=None, help="varsayılan: {sonuclar}/tuning")
    ap.add_argument("--n-deneme", type=int, default=N_DENEME)
    ap.add_argument("--sure-dk", type=int, default=90, help="K24: ayar denemesi başına")
    ap.add_argument("--test-onay", action="store_true")
    ap.add_argument("--sabit-epoch", type=int, default=None)
    ap.add_argument("--en-fazla-kosu", type=int, default=None,
                    help="bu oturumda en fazla bu kadar yeni koşu (Kaggle'ın 12 saatlik sınırı için); yoksa sınırsız")
    a = ap.parse_args(argv)
    a.tuning = a.tuning or str(Path(a.sonuclar) / "tuning")
    if a.model in KIPLI and a.kip is None:
        a.kip = KIPLI[a.model]
    if a.adim == "tablo":
        mod, ad, _ = model_yukle(a.model, a.kip)
        tablo_yaz(a, ad, mod)
    else:
        try:
            {"ayar": ayar, "dogrula": dogrula, "ana": ana, "test": test}[a.adim](a)
        except OturumSiniri:
            print(f"OTURUM SINIRI: bu oturumda {a._yeni_kosu} yeni koşu yapıldı; `{a.adim}` bitmedi. Aynı adımı önceki "
                  "çıktıyı Input olarak ekleyip yeniden çalıştırın, kaldığı yerden sürer.", flush=True)


if __name__ == "__main__":
    main()
