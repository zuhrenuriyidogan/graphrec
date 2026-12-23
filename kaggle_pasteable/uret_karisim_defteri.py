"""Karışım not defterini repodaki hm_model/ koduyla üretir. hm_model değişirse yeniden koşun.

    python kaggle_pasteable/uret_karisim_defteri.py .
"""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
kodlar = {f.name: f.read_text(encoding="utf-8") for f in sorted((R / "hm_model").glob("*.py"))}
for gerek in ("karisim_defter.py", "karisim_kos.py", "gecmis_karisim.py", "karisim_tablo.py", "sablon.py", "aciklama.py"):
    assert gerek in kodlar, gerek


def kod(metin):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": metin.strip("\n").splitlines(keepends=True)}


hucreler = [
    {"cell_type": "markdown", "metadata": {}, "source": [
        "# HM karışım (eğitimsiz)\n",
        "Add Input: `hm-v1-ana` paketi ve modelin `ana` çıktısı (results/ ve results/tuning/). ",
        "Accelerator: None (CPU). Yalnız MODEL'i yazın, sonra **Save & Run All**."]},
    kod('''
MODEL = "lightfm_dikkat"      # als | funksvd | mlp_dikkat | lightfm_dikkat | lightgcn_dikkat | graphsage_dikkat | sasrec | bert4rec | srgnn
KIP = None                    # yalnız LightFM id için "id"
VARYANT = None                # boş bırakın: tuning CSV'sindeki `selected` satırı okunur

# Yalnız planlanan test günü doldurulur (o gün yalnız test koşar):
TEST_PAKET = None             # "hm-v1-2019" ya da "hm-v1-ana"
TEST_ONAY = False
SECIM_SHA256 = None           # commit edilen config/karisim_secim_{model}.json
MODELSIZ_SHA256 = None        # commit edilen config/karisim_secim_modelsiz.json
'''),
    kod(f'''
from pathlib import Path
KODLAR = {kodlar!r}
Path("/kaggle/working/hm_model").mkdir(parents=True, exist_ok=True)
for ad, metin in KODLAR.items():
    Path("/kaggle/working/hm_model", ad).write_text(metin, encoding="utf-8", newline="\\n")
'''),
    kod('''
import os, subprocess, sys
if MODEL == "als":
    try:
        import implicit  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "implicit==0.7.3"], check=True)
arg = [sys.executable, "-u", "-m", "hm_model.karisim_defter", "--model", MODEL]
for bayrak, deger in (("--kip", KIP), ("--varyant", VARYANT), ("--test-paket", TEST_PAKET),
                      ("--secim-sha256", SECIM_SHA256), ("--modelsiz-sha256", MODELSIZ_SHA256)):
    if deger:
        arg += [bayrak, deger]
if TEST_ONAY:
    arg.append("--test-onay")
subprocess.run(arg, cwd="/kaggle/working", check=True, env={**os.environ, "PYTHONPATH": "/kaggle/working"})
'''),
]
nb = {"cells": hucreler, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"h{i}"
hedef = R / "kaggle_notebooklari" / "HM_Karisim.ipynb"
hedef.parent.mkdir(exist_ok=True)
hedef.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(hedef)
