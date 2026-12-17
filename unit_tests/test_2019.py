"""2019 birincil test paketi (v1.8, plan B-6): pencereler, puanlayıcı kopyası, ayrı sample_id, cust_static yasağı."""
from __future__ import annotations

import ast
import re
from datetime import date
from pathlib import Path

from hm_pipeline import config as C
from hm_pipeline import package as P
from hm_pipeline import sizinti_denetimi as SD

KOK = Path(__file__).resolve().parent.parent


def test_pencereler_364_gun_geri_ve_ayni_hafta_gunu():
    for w, (c, e) in C.WINDOWS.items():
        c19, e19 = (date.fromisoformat(x) for x in C.WINDOWS_2019[w])
        c20, e20 = date.fromisoformat(c), date.fromisoformat(e)
        assert (c20 - c19).days == 364 and (e20 - e19).days == 364 and c19.weekday() == c20.weekday()
    assert C.WINDOWS_2019["test"] == ("2019-09-18", "2019-09-24")
    assert SD.RULEBOOK_WINDOWS_2019 == C.WINDOWS_2019          # denetimin bağımsız yazdığı tarihler aynı


def test_denetim_donem_secimi_geri_alinir():
    try:
        SD.donem_sec("2019")
        assert SD.RULEBOOK_WINDOWS == C.WINDOWS_2019 and SD.KLASOR_EKI == "-2019"
    finally:
        SD.donem_sec("2020")
    assert SD.RULEBOOK_WINDOWS == C.WINDOWS and SD.KLASOR_EKI == ""


def test_puanlayici_kopyasi_yalnizca_pencereleri_degistirir():
    kok = (KOK / "score_predictions_hm.py").read_text(encoding="utf-8")
    kopya = P.puanlayici_kopyasi(kok, C.WINDOWS_2019)

    def govde(metin):
        out, pen = [], None
        for n in ast.parse(metin).body:
            if isinstance(n, ast.Assign) and [getattr(x, "id", None) for x in n.targets] == ["WINDOWS"]:
                pen = ast.literal_eval(n.value)
            else:
                out.append(ast.dump(n))
        return out, pen
    g0, p0 = govde(kok)
    g1, p1 = govde(kopya)
    assert g0 == g1                                            # WINDOWS dışında bütün kod aynı
    assert {w: tuple(v) for w, v in p0.items()} == C.WINDOWS and {w: tuple(v) for w, v in p1.items()} == C.WINDOWS_2019
    assert "RULES_VERSION = \"1.3\"" in kopya


def test_2019_sample_id_ayri():
    assert {P.SAMPLE_IDS[t] + C.DONEM_EKI["2019"] for t in P.SAMPLE_IDS}.isdisjoint(set(P.SAMPLE_IDS.values()))


def test_hicbir_model_cust_static_kullanmaz():
    """cust_static 2020 sonu anlık görüntüsü: 2019 testi için gelecek bilgisi olurdu (v1.8)."""
    for f in sorted((KOK / "hm_model").glob("*.py")):
        if f.name in ("sablon.py",):                           # şablon yalnızca yükler ve Veri'de taşır
            continue
        assert not re.search(r"cust_static", f.read_text(encoding="utf-8")), f.name


def test_paketlerin_sha256sums_kendi_dosyalarini_dogrular():
    """Her yerel paketin SHA256SUMS'u yalnızca paketin dosyalarını listeler (bayt kodu yok) ve hepsi tutar:
    README'deki `shasum -a 256 -c SHA256SUMS` Kaggle kopyasında da geçer."""
    import hashlib
    import pytest
    paketler = [p for p in (Path.home() / "hm_data" / "packages").glob("hm-v1*") if (p / "SHA256SUMS").is_file()]
    if not paketler:
        pytest.skip("yerel paket yok")
    for p in paketler:
        satirlar = [s.split("  ", 1) for s in (p / "SHA256SUMS").read_text().splitlines()]
        assert not any("__pycache__" in f or f.endswith(".pyc") for _, f in satirlar), p.name
        for h, f in satirlar:
            assert hashlib.sha256((p / f).read_bytes()).hexdigest() == h, f"{p.name}/{f}"
