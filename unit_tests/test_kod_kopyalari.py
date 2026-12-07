"""Kaggle not defterlerindeki gömülü kopyalar ve AGENTS.md'deki sha256 tablosu güncel mi?
(Eski şablon kopyasıyla üretilmiş sonuçların yayılmasını önler.)"""

import hashlib
import re
from pathlib import Path

import pytest

KOK = Path(__file__).resolve().parents[1]
DEFTERLER = {
    "HM_Model_Sablonu_kaggle.py": ["sablon.py"],
    "HM_LightGCN_kaggle.py": ["sablon.py", "optuna_ayar.py", "lightgcn.py"],
    "HM_ALS_kaggle.py": ["sablon.py", "optuna_ayar.py", "als.py"],
    "HM_LightFM_kaggle.py": ["sablon.py", "optuna_ayar.py", "lightfm.py"],
    "HM_MLP_kaggle.py": ["sablon.py", "optuna_ayar.py", "mlp.py"],
    "HM_LightFM_zaman_kaggle.py": ["sablon.py", "optuna_ayar.py", "lightfm.py", "zaman.py", "lightfm_zaman.py"],
    "HM_MLP_zaman_kaggle.py": ["sablon.py", "optuna_ayar.py", "mlp.py", "zaman.py", "mlp_zaman.py"],
    "HM_LightGCN_zaman_kaggle.py": ["sablon.py", "optuna_ayar.py", "lightgcn.py", "zaman.py", "lightgcn_zaman.py"],
    "HM_SASRec_kaggle.py": ["sablon.py", "optuna_ayar.py", "zaman.py", "dizi.py", "sasrec.py"],
    "HM_BERT4Rec_kaggle.py": ["sablon.py", "optuna_ayar.py", "zaman.py", "dizi.py", "bert4rec.py"],
    "HM_SRGNN_kaggle.py": ["sablon.py", "optuna_ayar.py", "zaman.py", "dizi.py", "srgnn.py"],
    "HM_GraphSAGE_kaggle.py": ["sablon.py", "optuna_ayar.py", "zaman.py", "graphsage.py"],
    "HM_TwoTower_kaggle.py": ["sablon.py", "optuna_ayar.py", "dizi.py", "zaman.py", "two_tower.py"],
}


@pytest.mark.parametrize("defter,dosyalar", DEFTERLER.items())
def test_defterler_guncel_kodu_gomer(defter, dosyalar):
    metin = (KOK / "kaggle_pasteable" / defter).read_text(encoding="utf-8")
    for f in dosyalar:
        assert repr((KOK / "hm_model" / f).read_text(encoding="utf-8")) in metin, \
            f"{defter} eski {f} kopyası taşıyor: python kaggle_pasteable/uret_model_defterleri.py ."


def test_agents_sha_tablosu_guncel():
    metin = (KOK / "AGENTS.md").read_text(encoding="utf-8")
    for f in ("sablon.py", "lightgcn.py", "als.py", "lightfm.py", "mlp.py", "optuna_ayar.py",
              "zaman.py", "lightfm_zaman.py", "mlp_zaman.py", "lightgcn_zaman.py", "dizi.py", "sasrec.py",
              "bert4rec.py", "srgnn.py", "graphsage.py", "two_tower.py"):
        m = re.search(rf"\| hm_model/{re.escape(f)} \| `([0-9a-f]{{64}})` \|", metin)
        assert m, f"AGENTS.md sha256 tablosunda {f} yok"
        assert m.group(1) == hashlib.sha256((KOK / "hm_model" / f).read_bytes()).hexdigest(), \
            f"AGENTS.md'deki {f} sha256'sı eski"
