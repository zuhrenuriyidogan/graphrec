"""Test kilidi (K6) ve sürücünün seçim/koşu bulma testleri. Veri ve torch gerekmez.

    python unit_tests/test_karisim_kilit.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hm_model import karisim_defter as KD
from hm_model import karisim_kos as KK


def _dur(f):
    try:
        f()
    except SystemExit as e:
        return str(e)
    raise AssertionError("DUR beklenirdi")


def _kur(t: Path, **ek):
    yol = t / "karisim_secim_m.json"
    yol.write_text(json.dumps({"beta": 1, "gamma": 2, "sample_id": "hm-v1", "seedler": [42, 43, 44], **ek}))
    return dict(yol=yol, test_onay=True, secim_sha256=KK.sha256(yol), dizinler=[t / "cikti"],
                sample_id="hm-v1-2019", model="m", seeds=[42, 43, 44])


def test_kosullar_saglaninca_gecer():
    with tempfile.TemporaryDirectory() as d:
        k = _kur(Path(d))
        assert KK.test_kilidi(**k) == k["secim_sha256"]


def test_json_yoksa_sha_yanlissa_onay_yoksa_dur():
    with tempfile.TemporaryDirectory() as d:
        k = _kur(Path(d))
        assert "test-onay" in _dur(lambda: KK.test_kilidi(**{**k, "test_onay": False}))
        assert "sha256" in _dur(lambda: KK.test_kilidi(**{**k, "secim_sha256": "0" * 64}))
        assert "sha256" in _dur(lambda: KK.test_kilidi(**{**k, "secim_sha256": None}))
        assert "yok" in _dur(lambda: KK.test_kilidi(**{**k, "yol": Path(d) / "olmayan.json"}))


def test_secim_hm_v1_ve_uc_seed_degilse_dur():
    with tempfile.TemporaryDirectory() as d:
        assert "hm-v1" in _dur(lambda: KK.test_kilidi(**_kur(Path(d), sample_id="hm-v1-tune")))
        assert "42/43/44" in _dur(lambda: KK.test_kilidi(**_kur(Path(d), seedler=[42])))
        assert "tek seferde" in _dur(lambda: KK.test_kilidi(**{**_kur(Path(d)), "seeds": [42]}))


def test_onceki_sonuc_varsa_dur_2019_ve_2020_ayri():
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        k = _kur(t)
        eski = t / "eski_girdi" / "hm-v1-2019" / "m" / "test"
        eski.mkdir(parents=True)
        (eski / "summary_seed42.csv").write_text("x\n")
        assert "zaten var" in _dur(lambda: KK.test_kilidi(**{**k, "dizinler": [t / "cikti", t / "eski_girdi"]}))
        KK.test_kilidi(**{**k, "dizinler": [t / "eski_girdi"], "sample_id": "hm-v1"})      # 2020 ayrı paket


def test_git_deposunda_commit_edilmemis_json_dur():
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        g = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.email=t@t", "-c", "user.name=t", *a],   # noqa: E731
                                      check=True, capture_output=True)
        g("init", "-q")
        k = _kur(t)
        assert "izlenmiyor" in _dur(lambda: KK.test_kilidi(**k))
        g("add", "-A")
        g("commit", "-qm", "secim")
        KK.test_kilidi(**k)
        k = _kur(t, gamma=4)          # commit'ten sonra değişti
        assert "farklı" in _dur(lambda: KK.test_kilidi(**k))


def test_selected_satiri_ve_kosu_bulma():
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        (t / "a" / "tuning").mkdir(parents=True)
        (t / "a" / "tuning" / "m_optuna.csv").write_text("deneme,selected\n0,false\n4,true\n")
        assert KD.secilen_varyant(t, "m") == "optuna_004"
        for kok, w in (("a", b"1"), ("b", b"1")):
            k = t / kok / "results" / "hm-v1" / "m" / "val" / "optuna_004"
            k.mkdir(parents=True)
            (k / "params_seed42.json").write_text("{}")
            (k / "best_seed42.pt").write_bytes(w)
        assert KD.kosu_bul(t, "hm-v1", "m", "val", "optuna_004", 42).name == "optuna_004"
        (t / "b" / "results" / "hm-v1" / "m" / "val" / "optuna_004" / "best_seed42.pt").write_bytes(b"2")
        assert "farklı ağırlıkları" in _dur(lambda: KD.kosu_bul(t, "hm-v1", "m", "val", "optuna_004", 42))
        assert "yok" in _dur(lambda: KD.kosu_bul(t, "hm-v1", "m", "cv1", "optuna_004", 42))


def test_baska_ayarin_secimi_teste_uygulanmaz():
    with tempfile.TemporaryDirectory() as d:
        k = _kur(Path(d), variant="optuna_004")
        assert "ayarıyla" in _dur(lambda: KK.test_kilidi(**k, variant="optuna_000"))
        assert KK.test_kilidi(**k, variant="optuna_004") == k["secim_sha256"]


def test_yanlis_paketle_kosulmaz():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "config_hm_v1.json").write_text(json.dumps({"package": {"sample_id": "hm-v1"}}))
        assert "paketiyle" in _dur(lambda: KK.paket_uyusuyor_mu({"sample_id": "hm-v1-2019"}, Path(d)))
        KK.paket_uyusuyor_mu({"sample_id": "hm-v1"}, Path(d))


def test_karisim_defteri_guncel():
    """Not defterine gömülü kod repodaki hm_model ile aynı olmalı."""
    kok = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        (t / "hm_model").mkdir()
        for f in (kok / "hm_model").glob("*.py"):
            (t / "hm_model" / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
        subprocess.run([sys.executable, str(kok / "kaggle_pasteable" / "uret_karisim_defteri.py"), str(t)],
                       check=True, capture_output=True)
        ad = Path("kaggle_notebooklari") / "HM_Karisim.ipynb"
        assert (t / ad).read_text(encoding="utf-8") == (kok / ad).read_text(encoding="utf-8"), \
            "python kaggle_pasteable/uret_karisim_defteri.py . koşun"

if __name__ == "__main__":
    for ad, f in list(globals().items()):
        if ad.startswith("test_"):
            f()
            print("GEÇTİ", ad)
