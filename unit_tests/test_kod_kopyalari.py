"""Kaggle not defterlerindeki gömülü kopyalar ve AGENTS.md'deki sha256 tablosu güncel mi?
(Eski şablon kopyasıyla üretilmiş sonuçların yayılmasını önler.)"""

import hashlib
import json
import re
from pathlib import Path

import pytest

KOK = Path(__file__).resolve().parents[1]
_ORTAK = ["sablon.py", "optuna_ayar.py", "readout.py", "dizi.py"]
IPYNB = {"LightFM_dikkat": ["zaman.py", "cold_s2.py", "lightfm.py", "lightfm_dikkat.py"],
         "MLP_dikkat": ["zaman.py", "mlp.py", "mlp_dikkat.py"],
         "LightGCN_dikkat": ["zaman.py", "cold_s2.py", "lightgcn.py", "lightgcn_dikkat.py"],
         "GraphSAGE_dikkat": ["zaman.py", "graphsage_dikkat.py"], "TwoTower": ["zaman.py", "two_tower.py"],
         "SASRec": ["cold_s2.py", "sasrec.py"], "BERT4Rec": ["cold_s2.py", "bert4rec.py"], "SRGNN": ["cold_s2.py", "srgnn.py"]}
DEFTERLER = {f"HM_{ad}_kaggle.py": _ORTAK + d for ad, d in IPYNB.items()}


@pytest.mark.parametrize("defter,dosyalar", DEFTERLER.items())
def test_defterler_guncel_kodu_gomer(defter, dosyalar):
    metin = (KOK / "kaggle_pasteable" / defter).read_text(encoding="utf-8")
    for f in dosyalar:
        assert repr((KOK / "hm_model" / f).read_text(encoding="utf-8")) in metin, \
            f"{defter} eski {f} kopyası taşıyor: python kaggle_pasteable/uret_model_defterleri.py ."


@pytest.mark.parametrize("ad", IPYNB)
def test_ipynb_kod_hucreleri_py_ile_ayni(ad):
    """Kaggle'a yüklenen .ipynb'nin kod hücreleri üretilen .py ile aynı."""
    nb = json.loads((KOK / "kaggle_notebooklari" / f"HM_{ad}.ipynb").read_text(encoding="utf-8"))
    py = (KOK / "kaggle_pasteable" / f"HM_{ad}_kaggle.py").read_text(encoding="utf-8")
    kod = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(kod) == 4 and all(k in py for k in kod)
    assert sum(len(k.split()) for k in kod) == len(py[py.index("# %% [Hücre 1"):].split())


def test_agents_sha_tablosu_guncel():
    if not (KOK / "AGENTS.md").exists():
        pytest.skip("sha256 tablosu bu kopyada yok")
    metin = (KOK / "AGENTS.md").read_text(encoding="utf-8")
    for f in sorted(p.name for p in (KOK / "hm_model").glob("*.py") if p.name != "__init__.py"):
        m = re.search(rf"\| hm_model/{re.escape(f)} \| `([0-9a-f]{{64}})` \|", metin)
        assert m, f"AGENTS.md sha256 tablosunda {f} yok"
        assert m.group(1) == hashlib.sha256((KOK / "hm_model" / f).read_bytes()).hexdigest(), \
            f"AGENTS.md'deki {f} sha256'sı eski"


def test_fazla_not_defteri_ve_eski_formul_yok():
    assert {p.name for p in (KOK / "kaggle_notebooklari").glob("*.ipynb")} == {f"HM_{ad}.ipynb" for ad in IPYNB} | {"HM_Aciklama.ipynb", "HM_Tablolar.ipynb", "HM_Karisim.ipynb"}
    # kaggle_pasteable: not defterlerinin .py kopyaları + veri hattının (Aşama 1-5) Kaggle kopyaları; eski şablon,
    # ALS (yerel CPU) ve zamansız MLP not defterleri kaldırıldı
    assert {p.name for p in (KOK / "kaggle_pasteable").glob("HM_*_kaggle.py")} == (
        {f"HM_{ad}_kaggle.py" for ad in IPYNB} | {"HM_Aciklama_kaggle.py", "HM_Tablolar_kaggle.py"}
        | {f"HM_Asama{n}_kaggle.py" for n in range(1, 6)})
    for p in (KOK / "hm_model").glob("*.py"):
        assert not re.search(r"havuz_agirligi|gecmis_havuzu|_zaman\b", p.read_text(encoding="utf-8")), p.name


def test_asama5_gomulu_kaynaklar_guncel():
    """Aşama 5 Kaggle kopyası paketlere hm_pipeline/ kodunu gömer: repodakiyle birebir aynı olmalı."""
    import ast
    agac = ast.parse((KOK / "kaggle_pasteable" / "HM_Asama5_kaggle.py").read_text(encoding="utf-8"))
    n = 0
    for d in agac.body:
        if (isinstance(d, ast.Assign) and isinstance(d.targets[0], ast.Subscript)
                and getattr(d.targets[0].value, "id", None) == "_SOURCES"):
            yol = ast.literal_eval(d.targets[0].slice)
            assert ast.literal_eval(d.value) == (KOK / yol).read_text(encoding="utf-8"), f"eski kopya: {yol}"
            n += 1
    assert n >= 15


def test_aciklama_defteri_guncel_kodu_gomer():
    metin = (KOK / "kaggle_pasteable" / "HM_Aciklama_kaggle.py").read_text(encoding="utf-8")
    for f in ["sablon", "cold_s2", "readout", "dizi", "zaman", "lightgcn", "lightgcn_dikkat", "graphsage_dikkat", "aciklama"]:
        assert repr((KOK / "hm_model" / f"{f}.py").read_text(encoding="utf-8")) in metin, f
    nb = json.loads((KOK / "kaggle_notebooklari" / "HM_Aciklama.ipynb").read_text(encoding="utf-8"))
    kod = "\n\n".join("".join(h["source"]) for h in nb["cells"] if h["cell_type"] == "code")
    assert "ADIM = " in kod and "secilen_kosu" in kod


def test_tablolar_defteri_guncel_kodu_gomer():
    metin = (KOK / "kaggle_pasteable" / "HM_Tablolar_kaggle.py").read_text(encoding="utf-8")
    for f in ["sablon", "optuna_ayar", "tablolar"]:
        assert repr((KOK / "hm_model" / f"{f}.py").read_text(encoding="utf-8")) in metin, f
