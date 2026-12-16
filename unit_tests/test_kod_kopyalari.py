"""Kaggle not defterlerindeki gömülü kopyalar ve AGENTS.md'deki sha256 tablosu güncel mi?
(Eski şablon kopyasıyla üretilmiş sonuçların yayılmasını önler.)"""

import hashlib
import json
import re
from pathlib import Path

import pytest

KOK = Path(__file__).resolve().parents[1]
_ORTAK = ["sablon.py", "optuna_ayar.py", "readout.py", "dizi.py"]
IPYNB = {"LightFM_dikkat": ["zaman.py", "lightfm.py", "lightfm_dikkat.py"], "MLP_dikkat": ["zaman.py", "mlp.py", "mlp_dikkat.py"],
         "LightGCN_dikkat": ["zaman.py", "lightgcn.py", "lightgcn_dikkat.py"],
         "GraphSAGE_dikkat": ["zaman.py", "graphsage_dikkat.py"], "TwoTower": ["zaman.py", "two_tower.py"],
         "SASRec": ["sasrec.py"], "BERT4Rec": ["bert4rec.py"], "SRGNN": ["srgnn.py"]}
DEFTERLER = {"HM_Model_Sablonu_kaggle.py": ["sablon.py"], "HM_ALS_kaggle.py": ["sablon.py", "optuna_ayar.py", "als.py"],
             "HM_MLP_kaggle.py": ["sablon.py", "optuna_ayar.py", "mlp.py"],
             **{f"HM_{ad}_kaggle.py": _ORTAK + d for ad, d in IPYNB.items()}}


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
    metin = (KOK / "AGENTS.md").read_text(encoding="utf-8")
    for f in sorted(p.name for p in (KOK / "hm_model").glob("*.py") if p.name != "__init__.py"):
        m = re.search(rf"\| hm_model/{re.escape(f)} \| `([0-9a-f]{{64}})` \|", metin)
        assert m, f"AGENTS.md sha256 tablosunda {f} yok"
        assert m.group(1) == hashlib.sha256((KOK / "hm_model" / f).read_bytes()).hexdigest(), \
            f"AGENTS.md'deki {f} sha256'sı eski"


def test_fazla_not_defteri_ve_eski_formul_yok():
    assert {p.name for p in (KOK / "kaggle_notebooklari").iterdir() if not p.name.startswith(".")} == {f"HM_{ad}.ipynb" for ad in IPYNB}
    for p in (KOK / "hm_model").glob("*.py"):
        assert not re.search(r"havuz_agirligi|gecmis_havuzu|_zaman\b", p.read_text(encoding="utf-8")), p.name
