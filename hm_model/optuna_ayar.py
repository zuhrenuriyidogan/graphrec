"""Optuna ile ayar ve sonraki aşamalar (Ekip kararları madde 10). Bütün modeller aynı betiği kullanır.

Danışmanın isteğiyle Aşama 7'deki sabit tarama (K31: baz + 4 varyant) yerine Optuna kullanılır; K31'in eşit bütçe
ilkesi korunur (her modele aynı sayıda deneme), K32 eşiği ve K33 doğrulaması aynı mantıkla kalır. Şablon, veri,
puanlayıcı değişmez; Optuna yalnızca hangi ayarın deneneceğini seçer.

Protokol:
- Ölçüm (`olcum`, planın Faz 2'si): yalnızca deneme 0 ve 1 (baz, baz tekrarı) koşulur; bütçe raporu
  `tuning/olcum_{model}.json` (v1.8 madde 6). Bütçe kararı commit edilince `ayar` deneme 2'den sürer.
- Ayar (`ayar`): `hm-v1-tune`, val, seed 42, toplam N_DENEME tamamlanmış deneme. Deneme 0 ve 1 baz ayardır
  (eşik K32 = max(|d0 − d1|, 0,001); baz her zaman karşılaştırmada). Kalanlar TPE ile modelin `ARAMA_ALANI`'ndan.
  Örnekleyici her denemede `TPESampler(seed=42 + bütün denemelerin sayısı)` ile yeniden kurulur (FAIL dahil:
  hata veren deneme aynı parametrelerle tekrar gelmez). Hata veren deneme FAIL kaydedilir ve sonrakine geçilir;
  3 ardışık FAIL'de DUR. Denemeler sırayla (paralel değil) koşulur.
  Hedef: tam pencere `next_distinct` T1 NDCG@10 (`summary_seed42.csv`).
  Durum SQLite'ta ({sonuclar}/optuna/{model}.db): Kaggle oturumu kapanırsa önceki çıktı Input olarak eklenip
  kaldığı yerden sürer. Yarıda kalan deneme FAIL sayılır, yerine yenisi koşulur.
- Doğrulama (`dogrula`, K33): bazı eşikten fazla geçen denemelerden en iyisinin eşik içinde kalanlar (en iyi
  dahil) adaydır; birden çok aday varsa **en ucuzu**, yani ayar koşusunda ölçülen saf eğitim süresi
  (`fit_seconds`: yalnızca fit_epoch çağrıları, epoch arası değerlendirme hariç; seed 42) en kısa olan seçilir (K33'ün "en ucuz" yargı kararı; Ekip kararları madde 13, onay bekliyor).
  Seçilen aday ve baz `hm-v1` val'de seed 42/43/44 ile koşulur; aday yalnızca ort3(aday) − ort3(baz) > eşik ise
  seçilir, yoksa baz.
- Aşama 8 (`ana`): seçilen ayar, `hm-v1`, val × 42/43/44 ve cv1/cv2 × CV_SEEDLER (bütçe kararı); sonunda en iyi
  epoch'ların alt medyanı (madde 8). İlk koşu val/seed 42'dir (anket modelinin ağırlıkları).
- Aşama 9 (`test`): `--test-onay` ve (epoch'lu modelde) `--sabit-epoch N`. N, `ana` sonuçlarından yeniden
  hesaplanır ve verilenle aynı olmalıdır; aynı modelin başka ayarla test sonucu varsa DUR. `--paket-test hm-v1-2019`
  ile 2019 testi (ayrı sample_id, ayrı klasör). Her seed bir kez; kesilen test kalan seed'lerden sürer.
Var olan koşu atlanırken yapılandırması, şablon/model sha256'sı ve (testte) sabit epoch'u karşılaştırılır; farklıysa DUR.
Oturum sınırı (Kaggle'ın 12 saatlik oturumu için): `--en-fazla-kosu N` (en fazla N yeni koşu) ve `--oturum-saat S`
(geçen süre + yeni koşunun bütçesi + 30 dk > S saat ise koşu başlatılmaz). Adım normal biter; aynı adım önceki çıktı
Input olarak eklenip yeniden çalıştırılınca kalan koşulara devam eder. Sınır sonuçları değiştirmez.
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
import hashlib
import importlib
import json
import os
import time
import traceback
from pathlib import Path

import polars as pl

from hm_model import sablon as S

N_DENEME = 8                # madde 10: bütün modellerde aynı; bütçe kararı 22 Aralık 2026 (madde 6)
ESIK_ALT = 0.001            # K32
YONTEM = "optuna-v1"
TUNE, ANA = "hm-v1-tune", "hm-v1"
SEEDLER = (42, 43, 44)
# Bütçe kararı (planın Faz 2'si; GPU deneme koşusundan sonra bir kez yazılır ve commit edilir): N_DENEME ve
# cv1/cv2'nin seed'leri. Val her zaman 3 seed. Değişince bu dosyanın sha256'sı, dolayısıyla not defterleri değişir.
CV_SEEDLER = (42,)          # N = 8: cv1/cv2 yalnızca seed 42 (madde 6); val 3 seed kalır
BUTCE_KARARI = "2026-12-22"  # Faz 2 bütçe kararının tarihi; None iken `ayar` tune'da başlamaz
ARDISIK_FAIL = 3            # bu kadar ardışık hata veren deneme -> DUR
# Cold desteği (K39-K40): S1 özelliklerle, S2 en yakın 20 sıcak ürünün vektörlerinden (`cold_s2.py`). lightgcn ve
# lightfm_id taban modellerdir (koşulmaz, kodları değişmez): "none" kalır.
COLD = {"als": "S2", "lightgcn": "none", "lightfm_id": "none", "lightfm_hibrit": "S1", "mlp": "S1",
        "lightfm_dikkat_id": "S2", "lightfm_dikkat_hibrit": "S1", "mlp_dikkat": "S1", "lightgcn_dikkat": "S2",
        "graphsage_dikkat": "S1", "sasrec": "S2", "bert4rec": "S2", "srgnn": "S2", "two_tower_featid": "S1",
        "two_tower_feat": "S1",
        "funksvd": "S2", "itemknn": "S2"}
# Kipli modeller: ayar ilk kipte yapılır, öbür kip onun seçtiği ayarı kullanır (madde 6; Two-Tower feat = ablation A2)
KIPLI = {"lightfm": "hibrit", "lightfm_dikkat": "hibrit", "two_tower": "featid"}
SUTUNLAR = ["deneme", "varyant", "params", "ndcg10_val", "recall10_val", "best_epoch", "fit_seconds", "train_seconds",
            "delta_vs_base", "threshold", "exceeded", "k33_aday", "validated_3seed", "selected"]


_SID: dict[str, str] = {}


def sid(paket: str, paketler: str | None = None) -> str:
    """Paket -> sonuç klasöründeki sample_id. Paket bulunursa paketin kendi config'inden okunur (şablon da sonucu
    oraya yazar; Kaggle'da hm-v1-ana -> hm-v1, hm-v1-2019 -> hm-v1-2019). Bulunamazsa (yalnızca sahte testler)
    ad eşlemesi kullanılır."""
    yol = str(Path(paketler) / paket) if paketler else paket
    if yol not in _SID:
        try:
            pkg = S.paket_bul(yol)
            _SID[yol] = json.loads((pkg / "config_hm_v1.json").read_text())["package"]["sample_id"]
        except (FileNotFoundError, OSError, KeyError):
            ad = Path(paket).name
            return ANA if ad in ("hm-v1-ana", ANA) else ad
    return _SID[yol]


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
            "train_seconds": p.get("train_seconds"), "fit_seconds": p.get("fit_seconds")}


class OturumSiniri(Exception):
    """Bu oturumda yeni koşuya yer yok (`--en-fazla-kosu` ya da `--oturum-saat`); adım sonraki oturumda
    kaldığı yerden sürer."""


GUVENLIK_SN = 30 * 60       # süre sınırında koşu bütçesinin üstüne bırakılan pay (tam puanlama, kayıtlar)


def _sinir_doldu(a, gerek_sn: float = 0.0) -> bool:
    """Koşu sayısı sınırı doldu mu, ya da `gerek_sn` saniyelik yeni koşu oturumun süresine sığmıyor mu?"""
    if getattr(a, "en_fazla_kosu", None) is not None and getattr(a, "_yeni_kosu", 0) >= a.en_fazla_kosu:
        return True
    saat = getattr(a, "oturum_saat", None)
    if saat is None:
        return False
    basi = getattr(a, "oturum_basi", None) or getattr(a, "_baslangic", None) or time.time()
    return time.time() - basi + gerek_sn + GUVENLIK_SN > saat * 3600


def _json(x):
    return json.loads(json.dumps(x, sort_keys=True, default=str))


def _sha(f: Path) -> str:
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def _var_olan_uyusuyor_mu(f: Path, cfg: dict, sabit_epoch: int | None) -> None:
    """Atlanacak koşu istenenle aynı mı? Yapılandırma, şablon ve model kodu (sha256) ve testte sabit epoch
    aynı olmalı; değilse DUR (eski koddan ya da başka ayardan kalmış çıktı sessizce kullanılmaz)."""
    p = json.loads(f.read_text(encoding="utf-8"))
    farklar = []
    if "config" in p and _json(p["config"]) != _json(cfg):
        farklar.append("config")
    kod = p.get("code") or {}
    if kod.get("template_sha256") and kod["template_sha256"] != _sha(S.__file__):
        farklar.append("şablon sha256")
    mf = kod.get("model_file")
    if kod.get("model_sha256") and mf and (Path(S.__file__).parent / mf).is_file() \
            and kod["model_sha256"] != _sha(Path(S.__file__).parent / mf):
        farklar.append(f"{mf} sha256")
    if sabit_epoch is not None and p.get("best_epoch") != sabit_epoch:
        farklar.append(f"sabit epoch ({p.get('best_epoch')} != {sabit_epoch})")
    if farklar:
        raise SystemExit(f"DUR: {f} var ama istenen koşuyla aynı değil ({', '.join(farklar)}). Eski ya da yanlış "
                         "çıktı Input olarak eklenmiş olabilir; Talha'ya haber verin.")


def _kos(a, mod, ad, cfg, paket, pencere, varyant, seed, sure_dk, gerek_sn=None, **kw) -> None:
    f = Path(a.sonuclar) / sid(paket, a.paketler) / ad / pencere / varyant / f"params_seed{seed}.json"
    if f.exists():
        _var_olan_uyusuyor_mu(f, cfg, kw.get("sabit_epoch"))
        print(f"ATLA (var): {sid(paket, a.paketler)}/{ad}/{pencere}/{varyant}/seed{seed}", flush=True)
        return
    if _sinir_doldu(a, sure_dk * 60 if gerek_sn is None else gerek_sn):
        raise OturumSiniri()
    a._yeni_kosu = getattr(a, "_yeni_kosu", 0) + 1
    yol = str(Path(a.paketler) / paket) if a.paketler else paket       # boşsa paket adıyla aranır (Kaggle)
    S.kos(mod.model_kur, model_adi=ad, varyant=varyant, config=cfg, paket=yol,
          pencere=pencere, seed=seed, cikti=a.sonuclar, cold_support=COLD.get(ad, "none"),
          sure_butcesi=sure_dk * 60, **kw)


def girdileri_birlestir(kaynaklar: list[str], hedef: str) -> Path | None:
    """Kaggle'da önceki oturum(lar)ın `results` klasörlerini `hedef`e kopyalar (Hücre 3). Her oturumun çıktısı bir
    öncekini içerdiği için en çok dosyalı kaynak seçilir; öbür kaynakların her dosyası onda aynı içerikle olmalı
    (Optuna veritabanı hariç: seçilen kaynağınki en yenisidir), yoksa DUR. Dönüş: seçilen kaynak."""
    import shutil
    kok = [Path(k) for k in sorted(kaynaklar)]
    if not kok:
        return None
    dosyalar = {k: {f.relative_to(k): f for f in k.rglob("*") if f.is_file()} for k in kok}
    secilen = max(kok, key=lambda k: (len(dosyalar[k]), str(k)))
    for k in kok:
        for r, f in dosyalar[k].items():
            if r.parts[0] == "optuna":
                continue
            g = dosyalar[secilen].get(r)
            if g is None or g.read_bytes() != f.read_bytes():
                raise SystemExit(f"DUR: Input'lardaki sonuçlar çelişiyor ({k}/{r} seçilen {secilen} içinde "
                                 f"{'yok' if g is None else 'farklı'}). Yalnızca son oturumun çıktısını ekleyin.")
    shutil.copytree(secilen, hedef, dirs_exist_ok=True)
    print(f"önceki sonuçlar: {secilen} -> {hedef} ({len(dosyalar[secilen])} dosya)", flush=True)
    return secilen


# ----------------------------------------------------------------------------------------------------------------
def calisma(a, ad: str):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    db = Path(a.sonuclar) / "optuna" / f"{ad}.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    return optuna.create_study(study_name=ad, storage=f"sqlite:///{db}", direction="maximize", load_if_exists=True)


def ayar(a, olcum: bool = False) -> None:
    """Optuna denemeleri (madde 10). olcum=True: yalnızca deneme 0 ve 1 (baz, baz tekrarı; sabit ayar, TPE yok)
    koşulur ve bütçe raporu yazılır (planın Faz 2'si); sonraki `ayar` oturumu deneme 2'den sürer."""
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
        o = _ozet(a.sonuclar, sid(a.paket_tune, a.paketler), ad, "val", v, 42)
        trial.set_user_attr("recall10", o["recall"])
        trial.set_user_attr("best_epoch", o["best_epoch"])
        trial.set_user_attr("train_seconds", o["train_seconds"])
        trial.set_user_attr("fit_seconds", o["fit_seconds"])
        return o["ndcg"]

    if not olcum and BUTCE_KARARI is None and "smoke" not in sid(a.paket_tune, a.paketler):
        raise SystemExit("DUR (v1.8 madde 6): bütçe kararı (N_DENEME, CV_SEEDLER, BUTCE_KARARI) commit edilmedi. "
                         "Önce bütün hesaplarda `olcum`; Talha kararı yazıp not defterlerini yenileyince `ayar`.")
    hedef_n = 2 if olcum else a.n_deneme
    duvar = {}                                            # bu oturumda yeni koşulan denemelerin duvar saati (sn)
    while True:
        tamam = [t for t in st.trials if t.state == TrialState.COMPLETE]
        if len(tamam) >= hedef_n:
            break
        if _sinir_doldu(a, a.sure_dk * 60):               # deneme başlamadan dur: yarım deneme (FAIL) kalmaz
            print(f"[{ad}] OTURUM SINIRI: bu oturumda {getattr(a, '_yeni_kosu', 0)} deneme koşuldu, "
                  f"{len(tamam)}/{hedef_n} tamam. Aynı adımı önceki çıktıyı Input olarak ekleyip yeniden "
                  "çalıştırın.", flush=True)
            return
        bekleyen = [t for t in st.trials if t.state == TrialState.WAITING]
        if len(tamam) < 2 and not bekleyen:               # deneme 0 ve 1 = baz (K32 eşiği)
            st.enqueue_trial(baz_params(mod))
        # Seed bütün denemelerin (FAIL dahil) sayısından: hata veren deneme aynı parametrelerle sonsuza dek
        # tekrar gelmez. Kesintisiz oturumda (FAIL yoksa) dizi, tamamlanan sayısına göre kurulanla aynıdır.
        st.sampler = optuna.samplers.TPESampler(seed=42 + len(st.trials))
        trial = st.ask()
        t0, once = time.time(), getattr(a, "_yeni_kosu", 0)
        try:
            deger = hedef(trial)
            if getattr(a, "_yeni_kosu", 0) > once:
                duvar[trial.number] = time.time() - t0
        except OturumSiniri:                              # olmamalı (yukarıda denetlendi); yine de FAIL sayılmaz
            trial.set_user_attr("oturum_siniri", True)
            st.tell(trial, state=TrialState.FAIL)
            print(f"[{ad}] OTURUM SINIRI (deneme {trial.number} başlamadan).", flush=True)
            return
        except Exception as e:  # noqa: BLE001 -- hata veren deneme FAIL kaydedilir, sonrakine geçilir
            traceback.print_exc()
            trial.set_user_attr("hata", f"{type(e).__name__}: {e}"[:500])
            st.tell(trial, state=TrialState.FAIL)
            print(f"[{ad}] deneme {trial.number} HATA -> FAIL: {type(e).__name__}: {e}", flush=True)
            son = [t for t in st.trials if not t.user_attrs.get("oturum_siniri")][-ARDISIK_FAIL:]
            if len(son) == ARDISIK_FAIL and all(t.state == TrialState.FAIL for t in son):
                raise SystemExit(f"DUR: {ARDISIK_FAIL} ardışık deneme hata verdi (son hata yukarıda); "
                                 "kod ya da ortam sorunu. Ekran görüntüsünü Talha'ya atın.") from e
            continue
        st.tell(trial, deger)
    if olcum:
        olcum_raporu(a, ad, duvar)
    else:
        tablo_yaz(a, ad, mod)


def _egitim_satiri(paket: str, paketler, pencere: str) -> int | None:
    try:
        pkg = S.paket_bul(str(Path(paketler) / paket) if paketler else paket)
    except FileNotFoundError:
        return None
    return int(json.loads((pkg / "window_stats.json").read_text())[pencere]["n_blocks_train_rows"])


def olcum_raporu(a, ad: str, duvar: dict) -> dict:
    """Faz 2 bütçe raporu (v1.8 madde 6). Koşu süresi = deneme 0 ve 1'in duvar saati ortalaması (tune val). dogrula,
    ana ve 2020 testi hm-v1'de, 2019 testi hm-v1-2019'da koşar: süre eğitim satırı oranıyla ölçeklenir (paketlerin
    window_stats.json'ı). 2019 paketi bağlı değilse oran olarak hm-v1'inki alınır (üst sınır)."""
    tune_sid = sid(a.paket_tune, a.paketler)
    ps = [json.loads((Path(a.sonuclar) / tune_sid / ad / "val" / varyant_adi(n) / "params_seed42.json")
                     .read_text(encoding="utf-8")) for n in (0, 1)]
    sure = [duvar.get(n) for n in (0, 1)]
    if any(x is None for x in sure):                     # önceki oturumda koşulmuş: duvar saati yok
        sure = [float(p.get("train_seconds") or 0.0) * 1.25 for p in ps]
        kaynak = "train_seconds × 1,25 (duvar saati bu oturumda ölçülmedi)"
    else:
        kaynak = "duvar saati"
    t = sum(sure) / len(sure) / 3600
    n_tune = _egitim_satiri(a.paket_tune, a.paketler, "val")
    n_ana = _egitim_satiri(a.paket_ana, a.paketler, "val")
    if n_tune is None or n_ana is None:
        raise SystemExit(f"DUR: oran için {a.paket_tune} ve {a.paket_ana} paketleri Input olarak eklenmeli")
    n_19 = _egitim_satiri(a.paket_test or "hm-v1-2019", a.paketler, "test")
    r_ana, r_19 = n_ana / n_tune, (n_19 if n_19 is not None else n_ana) / n_tune
    graf = 6 if ad == "lightgcn_dikkat" else 0
    satirlar = []
    for n, cv in ((20, 3), (12, 3), (8, 1)):
        ana = 3 + 2 * cv
        saat = t * (n + graf) + t * r_ana * (6 + ana + 3) + t * r_19 * 3
        satirlar.append({"N": n, "cv_seed": cv, "ana_kosu": ana, "ihtiyac_saat": round(saat, 2)})
    rapor = {"model": ad, "gpu": ps[0].get("gpu"), "kosu_saat_tune": round(t, 4), "kaynak": kaynak,
             "epoch_saniye": [p.get("epoch_seconds") for p in ps], "en_iyi_epoch": [p.get("best_epoch") for p in ps],
             "oran_hm_v1": round(r_ana, 3), "oran_2019": round(r_19, 3), "graf_kosusu": graf,
             "formul": "t·(N + graf) + t·oran_hm_v1·(6 dogrula + ana + 3 test 2020) + t·oran_2019·3 test 2019",
             "secenekler": satirlar}
    if a.model in KIPLI:                                   # öbür kip ayar koşmaz, ana ve testleri koşar
        rapor["ikinci_kip_ek_saat"] = {str(r["N"]): round(t * r_ana * (r["ana_kosu"] + 3) + t * r_19 * 3, 2)
                                       for r in satirlar}
    out = Path(a.tuning) / f"olcum_{ad}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rapor, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{ad}] FAZ 2 ÖLÇÜM ({kaynak}): tune koşusu {t * 60:.1f} dk, GPU {rapor['gpu']}; hm-v1/tune = {r_ana:.2f}, "
          f"2019/tune = {r_19:.2f}", flush=True)
    for x in satirlar:
        print(f"  N = {x['N']:>2}, cv1/cv2 seed {x['cv_seed']}: {x['ihtiyac_saat']:.1f} GPU saati", flush=True)
    if "ikinci_kip_ek_saat" in rapor:
        print(f"  ikinci kip (ana + testler) ek: {rapor['ikinci_kip_ek_saat']}", flush=True)
    print(f"  -> {out}. Bu çıktıyı Talha'ya gönderin; karar (N_DENEME, CV_SEEDLER) bütün hesaplardan sonra bir kez "
          "verilir. Karar commit edilmeden `ayar` başlatılmaz.", flush=True)
    return rapor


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
                raise SystemExit(f"DUR (K33, K46): deneme {eksik} için saf eğitim süresi (fit_seconds) yok; "
                                 "en ucuz aday seçilemez")
            en_iyi = min(k33, key=lambda t: (sure[t.number], -t.value, t.number))
            gpular = sorted({str(_params(a, ad, t).get("gpu")) for t in k33})
            if len(gpular) > 1:                            # süreler farklı GPU'larda ölçüldü: tabloya yazılır (K46)
                print(f"UYARI (K33): adayların süreleri farklı GPU'larda ölçüldü: {gpular}", flush=True)
        else:
            en_iyi = k33[0]
    else:
        en_iyi = en_yuksek
    durum = {"esik": esik, "baz": b0.number, "en_iyi": None if en_iyi is None else en_iyi.number, "asti": asti,
             "n": len(tamam), "en_yuksek": None if en_yuksek is None else en_yuksek.number,
             "k33_adaylar": [t.number for t in k33],
             "k33_kural": (("en kısa fit_seconds (saf eğitim)" + (f" (GPU'lar farklı: {gpular})" if len(gpular) > 1 else ""))
                           if len(k33) > 1 else None)}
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
             "fit_seconds": sure.get(t.number, t.user_attrs.get("fit_seconds")),
             "train_seconds": t.user_attrs.get("train_seconds"),
             "delta_vs_base": t.value - b0.value, "threshold": esik,
             "exceeded": t.value - b0.value > esik and t.number not in (b0.number, b1.number),
             "k33_aday": t.number in durum["k33_adaylar"],
             "validated_3seed": dogru if (en_iyi is not None and t.number == en_iyi.number and asti) else None,
             "selected": secilen is not None and t.number == secilen} for t in tamam]
    return pl.DataFrame(rows, schema_overrides={"validated_3seed": pl.Boolean, "fit_seconds": pl.Float64,
                                                "train_seconds": pl.Float64}) \
        .select(SUTUNLAR), durum


def _params(a, ad: str, t) -> dict:
    f = Path(a.sonuclar) / sid(a.paket_tune, a.paketler) / ad / "val" / varyant_adi(t.number) / "params_seed42.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def _egitim_suresi(a, ad: str, t) -> float | None:
    """Denemenin ayar koşusundaki saf eğitim süresi (sn; `fit_seconds`, yalnızca fit_epoch çağrıları): Optuna kaydı,
    yoksa koşunun params dosyası. Duvar saatine (`train_seconds`) geri düşülmez: tanım karışmasın."""
    if t.user_attrs.get("fit_seconds") is not None:
        return float(t.user_attrs["fit_seconds"])
    f = Path(a.sonuclar) / sid(a.paket_tune, a.paketler) / ad / "val" / varyant_adi(t.number) / "params_seed42.json"
    if not f.exists():
        return None
    x = json.loads(f.read_text(encoding="utf-8")).get("fit_seconds")
    return None if x is None else float(x)


def _ort3(a, ad, varyant) -> float | None:
    try:
        return sum(_ozet(a.sonuclar, sid(a.paket_ana, a.paketler), ad, "val", varyant, s)["ndcg"] for s in SEEDLER) / len(SEEDLER)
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


def graf(a) -> None:
    """v1.8 madde 4: zamansal - standart graf karşılaştırması. Baz ayar, tune val, 3 seed, iki kip (6 koşu);
    varyant adları graf_zamansal / graf_standart. Yalnızca BAZ'ında `graf` olan modeller (LightGCN-dikkat, GraphSAGE)."""
    mod, ad, ekstra = model_yukle(a.model, a.kip)
    if "graf" not in mod.BAZ:
        raise SystemExit(f"DUR: {a.model} graf modeli değil")
    for g in ("zamansal", "standart"):
        cfg = {**mod.BAZ, **ekstra, "graf": g, "ayar_yontemi": "graf-karsilastirma"}
        for s in SEEDLER:
            _kos(a, mod, ad, cfg, a.paket_tune, "val", f"graf_{g}", s, a.sure_dk)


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
    for pencere, seedler in ANA_KOSULARI:                  # Aşama 8 (K34); val ilk: val/seed 42 = anket ağırlıkları
        for s in seedler:
            _kos(a, mod, ad, _yapilandirma(mod, ekstra, p, n), a.paket_ana, pencere, v, s, 150)
    e, epochlu, _ = ana_epochlari(a, ad, v)
    print(f"[{ad}] seçilen {v} {p}; K35 (madde 8): e = {sorted(e)} -> sabit_epoch = "
          f"{sabit_epoch_hesapla(e) if epochlu else 'yok (epochsuz model)'} "
          f"(test öncesi Talha'ya gönderilip commit edilmeden test koşulmaz)", flush=True)


ANA_KOSULARI = (("val", SEEDLER), ("cv1", CV_SEEDLER), ("cv2", CV_SEEDLER))


def sabit_epoch_hesapla(e: list[int]) -> int:
    """K35 (madde 8): ana koşularının en iyi epoch'larının alt medyanı."""
    return sorted(e)[(len(e) - 1) // 2]


def ana_epochlari(a, ad: str, v: str) -> tuple[list[int], bool, float]:
    """`ana`'nın bütün koşularını okur (eksikse DUR). Dönüş: en iyi epoch'lar, model epoch'lu mu, en uzun eğitim süresi."""
    e, durma, sure = [], set(), 0.0
    for pencere, seedler in ANA_KOSULARI:
        for s in seedler:
            f = Path(a.sonuclar) / sid(a.paket_ana, a.paketler) / ad / pencere / v / f"params_seed{s}.json"
            if not f.exists():
                raise SystemExit(f"DUR (K35): `ana` bitmemiş, {f} yok. Önce `ana` adımını tamamlayın.")
            p = json.loads(f.read_text(encoding="utf-8"))
            print(f"  {pencere} seed{s}: en iyi epoch {p['best_epoch']} ({p.get('stopped_by')})")
            e.append(int(p["best_epoch"]))
            durma.add(p.get("stopped_by"))
            sure = max(sure, float(p.get("train_seconds") or 0.0))
    return e, durma != {"single_fit"}, sure


def smoke_2019_koruma(sample_id: str) -> None:
    """smoke-2019 paketi gerçek 2019 test haftasını içerir (smoke müşterileri hm-v1'in alt kümesi): testi yalnızca
    çıktıyı gizleyen doğrulama turu (`araclar/dogrula_tur.py`, HM_GIZLI_2019=1) koşabilir; başka her yerde DUR."""
    if "smoke" in sample_id and sample_id.endswith("-2019") and os.environ.get("HM_GIZLI_2019") != "1":
        raise SystemExit(f"DUR (v1.8 madde 2): {sample_id} gerçek 2019 test haftasıdır; testi yalnızca gizli "
                         "doğrulama turu koşar (sonuç görülmez). Birincil test hm-v1-2019 ile koşulur.")


def test(a) -> None:
    """Aşama 9: bir kez. Sabit epoch `ana` sonuçlarından yeniden hesaplanır ve verilenle aynı olmalı; aynı modelin
    başka bir ayarla test sonucu varsa DUR. Kesilen test, aynı ayar ve epoch'la kalan seed'lerden sürer."""
    mod, ad, ekstra = model_yukle(a.model, a.kip)
    n, p = secilen(a, _ayar_adi(a), mod)
    v = varyant_adi(n)
    if not a.test_onay:
        raise SystemExit("DUR (K6): test için --test-onay gerekir")
    e, epochlu, en_uzun = ana_epochlari(a, ad, v)
    beklenen = sabit_epoch_hesapla(e) if epochlu else None
    if a.sabit_epoch != beklenen:
        raise SystemExit(f"DUR (K35, madde 8): verilen sabit epoch {a.sabit_epoch}, `ana` sonuçlarından hesaplanan "
                         f"{beklenen} (e = {sorted(e)}). Talha'nın commit ettiği değeri yazın.")
    paket_test = a.paket_test or a.paket_ana
    smoke_2019_koruma(sid(paket_test, a.paketler))
    kok = Path(a.sonuclar) / sid(paket_test, a.paketler) / ad / "test"
    baskasi = sorted(d.name for d in kok.glob("*") if d.is_dir() and d.name != v and any(d.glob("params_seed*.json")))
    if baskasi:
        raise SystemExit(f"DUR (K6): {kok} altında başka ayarın test sonucu var ({baskasi}); test bir kez koşulur.")
    for s in SEEDLER:
        _kos(a, mod, ad, _yapilandirma(mod, ekstra, p, n), paket_test, "test", v, s, 150,
             gerek_sn=1.25 * en_uzun, test_onay=True, sabit_epoch=a.sabit_epoch)


def main(argv=None) -> None:
    ev = Path.home() / "hm_data"
    ap = argparse.ArgumentParser()
    ap.add_argument("adim", choices=["olcum", "ayar", "dogrula", "ana", "test", "tablo", "graf"])
    ap.add_argument("--model", required=True, help="hm_model altındaki modül: als | lightfm_dikkat | mlp_dikkat | lightgcn_dikkat | "
                    "graphsage_dikkat | sasrec | bert4rec | srgnn | two_tower")
    ap.add_argument("--kip", default=None, help="lightfm_dikkat: hibrit | id; two_tower: featid | feat")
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
    ap.add_argument("--paket-test", default=None,
                    help="test paketi (varsayılan --paket-ana); 2019 testi: hm-v1-2019. Ayar ve sabit epoch her zaman "
                    "--paket-ana'nın `ana` sonuçlarından okunur")
    ap.add_argument("--en-fazla-kosu", type=int, default=None,
                    help="bu oturumda en fazla bu kadar yeni koşu (Kaggle'ın 12 saatlik sınırı için); yoksa sınırsız")
    ap.add_argument("--oturum-saat", type=float, default=None,
                    help="oturum süresi (saat, Kaggle'da 11,5): yeni koşu bütçesi + 30 dk sığmıyorsa başlatılmaz")
    ap.add_argument("--oturum-basi", type=float, default=None,
                    help="oturumun başladığı an (time.time()); yoksa bu betiğin başladığı an")
    a = ap.parse_args(argv)
    a._baslangic = time.time()
    a.tuning = a.tuning or str(Path(a.sonuclar) / "tuning")
    if a.model in KIPLI and a.kip is None:
        a.kip = KIPLI[a.model]
    if a.adim == "tablo":
        mod, ad, _ = model_yukle(a.model, a.kip)
        tablo_yaz(a, ad, mod)
    else:
        try:
            {"olcum": lambda x: ayar(x, olcum=True), "ayar": ayar, "dogrula": dogrula, "ana": ana, "test": test,
             "graf": graf}[a.adim](a)
        except OturumSiniri:
            print(f"OTURUM SINIRI: bu oturumda {getattr(a, '_yeni_kosu', 0)} yeni koşu yapıldı; `{a.adim}` bitmedi. Aynı adımı önceki "
                  "çıktıyı Input olarak ekleyip yeniden çalıştırın, kaldığı yerden sürer.", flush=True)


if __name__ == "__main__":
    main()
