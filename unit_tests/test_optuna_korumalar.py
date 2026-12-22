"""optuna_ayar korumaları (plan B-1a, 1b, 1c, 2b): koşular sahte (S.kos yerine), paket gerekmez."""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

optuna = pytest.importorskip("optuna")

from hm_model import optuna_ayar as O  # noqa: E402

ORTAK = ["--model", "als", "--paketler", ""]


@pytest.fixture(autouse=True)
def _butce_karari(monkeypatch):
    monkeypatch.setattr(O, "BUTCE_KARARI", "test")


def test_butce_karari_yokken_ayar_tune_da_durur(tmp_path, monkeypatch):
    monkeypatch.setattr(O, "BUTCE_KARARI", None)
    monkeypatch.setattr(O.S, "kos", _sahte())
    with pytest.raises(SystemExit, match="bütçe kararı"):
        O.main(["ayar", *ORTAK, "--n-deneme", "4", "--sonuclar", str(tmp_path)])
    satir = {"hm-v1-tune": 100, "hm-v1": 200}                       # olcum kararsız da koşar
    monkeypatch.setattr(O, "_egitim_satiri", lambda paket, paketler, pencere: satir.get(paket))
    O.main(["olcum", *ORTAK, "--paket-ana", "hm-v1", "--sonuclar", str(tmp_path)])


def _sahte(hata=lambda cfg: False, epoch=lambda cfg, pencere, seed: 3):
    def kos(model_kur, *, model_adi, varyant, config, paket, pencere, seed, cikti, sabit_epoch=None, **kw):
        if hata(config):
            raise RuntimeError("sahte hata")
        d = Path(cikti) / O.sid(paket) / model_adi / pencere / varyant
        d.mkdir(parents=True, exist_ok=True)
        x = 0.01 + 1e-5 * config["factors"] + 1e-4 * config["iterations"]
        pl.DataFrame({"task": ["next_distinct"], "scope": ["T1"], "ndcg@10": [x], "recall@10": [2 * x]}) \
            .write_csv(d / f"summary_seed{seed}.csv")
        be = sabit_epoch if pencere == "test" else epoch(config, pencere, seed)
        (d / f"params_seed{seed}.json").write_text(json.dumps(
            {"best_epoch": be, "stopped_by": "fixed_epochs" if pencere == "test" else "patience",
             "train_seconds": 10.0, "fit_seconds": 8.0, "config": config}, default=str))
    return kos


def test_hata_veren_deneme_fail_olur_ve_tekrar_gelmez(tmp_path, monkeypatch):
    from optuna.trial import TrialState
    sayac = {"n": 0}

    def hata(cfg):                                       # deneme 3 bir kez hata verir
        if cfg["optuna_deneme"] == 3 and sayac["n"] == 0:
            sayac["n"] += 1
            return True
        return False

    monkeypatch.setattr(O.S, "kos", _sahte(hata))
    O.main(["ayar", *ORTAK, "--n-deneme", "6", "--sonuclar", str(tmp_path)])
    st = O.calisma(O.argparse.Namespace(sonuclar=str(tmp_path)), "als")
    fail = [t for t in st.trials if t.state == TrialState.FAIL]
    tamam = [t for t in st.trials if t.state == TrialState.COMPLETE]
    assert len(fail) == 1 and len(tamam) == 6 and "sahte hata" in fail[0].user_attrs["hata"]
    assert st.trials[4].params != fail[0].params            # sonraki deneme aynı parametreyi tekrar etmez


def test_ardisik_uc_hata_durur(tmp_path, monkeypatch):
    monkeypatch.setattr(O.S, "kos", _sahte(lambda cfg: cfg["optuna_deneme"] >= 2))
    with pytest.raises(SystemExit, match="ardışık"):
        O.main(["ayar", *ORTAK, "--n-deneme", "6", "--sonuclar", str(tmp_path)])


def test_oturum_suresi_yeni_deneme_baslatmaz(tmp_path, monkeypatch):
    from optuna.trial import TrialState
    monkeypatch.setattr(O.S, "kos", _sahte())
    O.main(["ayar", *ORTAK, "--n-deneme", "4", "--sonuclar", str(tmp_path), "--oturum-saat", "1.0"])  # 90+30 dk > 1 sa
    st = O.calisma(O.argparse.Namespace(sonuclar=str(tmp_path)), "als")
    assert all(t.state != TrialState.FAIL for t in st.trials) and \
        not [t for t in st.trials if t.state == TrialState.COMPLETE]


def _secili_ana(tmp_path, monkeypatch, epochlar):
    """Seçilmiş deneme 0 (baz) + `ana` sonuçları (val × 3 seed, cv1/cv2 × CV_SEEDLER)."""
    from hm_model import als as A
    p = O.baz_params(A)
    t = Path(tmp_path) / "tuning"
    t.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"deneme": [0], "params": [json.dumps(p, sort_keys=True)], "selected": [True]}) \
        .write_csv(t / "als_optuna.csv")
    it = iter(epochlar)
    monkeypatch.setattr(O.S, "kos", _sahte(epoch=lambda cfg, pencere, seed: next(it)))
    O.main(["ana", *ORTAK, "--sonuclar", str(tmp_path)])
    monkeypatch.setattr(O.S, "kos", _sahte())


def test_test_sabit_epoch_ana_alt_medyani_olmali(tmp_path, monkeypatch):
    _secili_ana(tmp_path, monkeypatch, [5, 7, 2, 9, 4, 6, 8, 3, 1])  # alt medyan 5
    with pytest.raises(SystemExit, match="hesaplanan 5"):
        O.main(["test", *ORTAK, "--sonuclar", str(tmp_path), "--test-onay", "--sabit-epoch", "6"])
    O.main(["test", *ORTAK, "--sonuclar", str(tmp_path), "--test-onay", "--sabit-epoch", "5"])
    d = tmp_path / "hm-v1" / "als" / "test" / "optuna_000"
    assert sorted(f.name for f in d.glob("params_seed*.json")) == [f"params_seed{s}.json" for s in (42, 43, 44)]
    O.main(["test", *ORTAK, "--sonuclar", str(tmp_path), "--test-onay", "--sabit-epoch", "5"])   # hepsi ATLA


def test_test_kesilirse_kalan_seedlerden_surer_baska_ayar_durur(tmp_path, monkeypatch):
    _secili_ana(tmp_path, monkeypatch, [5] * 9)
    O.main(["test", *ORTAK, "--sonuclar", str(tmp_path), "--test-onay", "--sabit-epoch", "5", "--en-fazla-kosu", "1"])
    d = tmp_path / "hm-v1" / "als" / "test"
    assert [f.name for f in (d / "optuna_000").glob("params_seed*.json")] == ["params_seed42.json"]
    O.main(["test", *ORTAK, "--sonuclar", str(tmp_path), "--test-onay", "--sabit-epoch", "5"])
    assert len(list((d / "optuna_000").glob("params_seed*.json"))) == 3
    (d / "optuna_007").mkdir()
    (d / "optuna_007" / "params_seed42.json").write_text("{}")
    with pytest.raises(SystemExit, match="başka ayarın test sonucu"):
        O.main(["test", *ORTAK, "--sonuclar", str(tmp_path), "--test-onay", "--sabit-epoch", "5"])


def test_test_ana_eksikse_durur(tmp_path, monkeypatch):
    _secili_ana(tmp_path, monkeypatch, [5] * 9)
    (tmp_path / "hm-v1" / "als" / "cv2" / "optuna_000" / f"params_seed{O.CV_SEEDLER[-1]}.json").unlink()
    with pytest.raises(SystemExit, match="ana. bitmemiş"):
        O.main(["test", *ORTAK, "--sonuclar", str(tmp_path), "--test-onay", "--sabit-epoch", "5"])


def test_girdiler_ust_kumeden_kopyalanir_celiski_durur(tmp_path):
    def yaz(kok, ad, x):
        f = tmp_path / kok / "results" / ad
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(x)
    yaz("o1", "optuna/als.db", "eski")
    yaz("o1", "hm-v1/a.json", "1")
    yaz("o2", "optuna/als.db", "yeni")
    yaz("o2", "hm-v1/a.json", "1")
    yaz("o2", "hm-v1/b.json", "2")
    hedef = tmp_path / "w"
    secilen = O.girdileri_birlestir([str(tmp_path / k / "results") for k in ("o1", "o2")], str(hedef))
    assert secilen == tmp_path / "o2" / "results" and (hedef / "optuna/als.db").read_text() == "yeni"
    yaz("o1", "hm-v1/b.json", "farklı")
    with pytest.raises(SystemExit, match="çelişiyor"):
        O.girdileri_birlestir([str(tmp_path / k / "results") for k in ("o1", "o2")], str(tmp_path / "w2"))


def test_var_olan_kosu_farkli_configse_durur(tmp_path, monkeypatch):
    _secili_ana(tmp_path, monkeypatch, [5] * 9)
    f = tmp_path / "hm-v1" / "als" / "val" / "optuna_000" / "params_seed42.json"
    p = json.loads(f.read_text())
    p["config"]["factors"] = 999
    f.write_text(json.dumps(p))
    with pytest.raises(SystemExit, match="aynı değil.*config"):
        O.main(["ana", *ORTAK, "--sonuclar", str(tmp_path)])


def test_graf_adimi_alti_kosu(monkeypatch, tmp_path):
    """v1.8 madde 4: baz ayar, tune val, iki kip × 3 seed; graf modeli olmayan model DUR."""
    from hm_model import optuna_ayar as O
    kayit = []
    monkeypatch.setattr(O, "_kos", lambda a, mod, ad, cfg, paket, pencere, varyant, seed, sure, **kw:
                        kayit.append((ad, cfg["graf"], paket, pencere, varyant, seed)))
    O.main(["graf", "--model", "lightgcn_dikkat", "--sonuclar", str(tmp_path)])
    assert len(kayit) == 6 and {k[1] for k in kayit} == {"zamansal", "standart"}
    assert all(k[2] == "hm-v1-tune" and k[3] == "val" and k[4] == f"graf_{k[1]}" for k in kayit)
    assert sorted(k[5] for k in kayit) == [42, 42, 43, 43, 44, 44]
    with pytest.raises(SystemExit):
        O.main(["graf", "--model", "mlp_dikkat", "--sonuclar", str(tmp_path)])


def test_olcum_yalniz_iki_baz_denemesi_ve_butce(tmp_path, monkeypatch):
    """Faz 2 (v1.8 madde 6): `olcum` yalnızca deneme 0 ve 1'i (baz) koşar, ayar tablosu yazmaz; bütçe hm-v1 ve 2019
    koşularını eğitim satırı oranıyla ölçekler; sonraki `ayar` deneme 2'den sürer."""
    from optuna.trial import TrialState
    monkeypatch.setattr(O.S, "kos", _sahte())
    satir = {"hm-v1-tune": 100, "hm-v1": 200, "hm-v1-2019": 107}
    monkeypatch.setattr(O, "_egitim_satiri", lambda paket, paketler, pencere: satir.get(paket))
    O.main(["olcum", *ORTAK, "--paket-ana", "hm-v1", "--sonuclar", str(tmp_path)])
    st = O.calisma(O.argparse.Namespace(sonuclar=str(tmp_path)), "als")
    assert [t.number for t in st.trials if t.state == TrialState.COMPLETE] == [0, 1]
    assert not (tmp_path / "tuning" / "als_optuna.csv").exists()          # seçim yok: dogrula/ana başlayamaz
    a = O.argparse.Namespace(sonuclar=str(tmp_path), tuning=str(tmp_path / "tuning"), paket_tune="hm-v1-tune",
                             paket_ana="hm-v1", paket_test=None, paketler="", model="als")
    r = O.olcum_raporu(a, "als", {0: 3600.0, 1: 3600.0})                   # koşu 1 saat
    assert r["oran_hm_v1"] == 2.0 and r["oran_2019"] == 1.07
    s = {x["N"]: x["ihtiyac_saat"] for x in r["secenekler"]}
    assert s[20] == round(20 + 2.0 * (6 + 9 + 3) + 1.07 * 3, 2)            # 59,21
    assert s[12] == round(12 + 2.0 * (6 + 9 + 3) + 1.07 * 3, 2)
    assert s[8] == round(8 + 2.0 * (6 + 5 + 3) + 1.07 * 3, 2)              # cv1/cv2 tek seed: ana 5 koşu
    O.main(["ayar", *ORTAK, "--n-deneme", "4", "--sonuclar", str(tmp_path)])
    st = O.calisma(O.argparse.Namespace(sonuclar=str(tmp_path)), "als")
    assert len([t for t in st.trials if t.state == TrialState.COMPLETE]) == 4
    assert (tmp_path / "tuning" / "als_optuna.csv").exists()


def test_smoke_2019_testi_yalnizca_gizli_turda(monkeypatch):
    """smoke-2019 gerçek 2019 test haftası: test adımı gizli tur dışında DUR."""
    monkeypatch.delenv("HM_GIZLI_2019", raising=False)
    with pytest.raises(SystemExit, match="2019 test haftası"):
        O.smoke_2019_koruma("hm-v1-smoke-2019")
    O.smoke_2019_koruma("hm-v1-2019")            # birincil test paketi
    O.smoke_2019_koruma("hm-v1-smoke")
    monkeypatch.setenv("HM_GIZLI_2019", "1")
    O.smoke_2019_koruma("hm-v1-smoke-2019")
