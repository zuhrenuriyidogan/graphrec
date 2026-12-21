"""Zamansal graf teşhisi (v1.8, salt okunur): LightGCN-dikkat ve GraphSAGE-dikkat'in eğitimde kullandığı
`zaman.HaftalikGraf`'ı modelin kendi koduyla kurar ve hafta başına sayıları yazar. Model dosyalarına ve koşu
kayıtlarına dokunmaz (sha256'lar değişmez); eğitim yapmaz.

Her H_k haftası için:
    birim      : o haftanın eğitim birimleri (tekil müşteri, ürün, hafta)
    kenar      : H_k başlangıcından önce var olan graf kenarları (ilk alım günü > 7k)
    kenar_payi : kenar / tahmin grafının (k = 0) kenar sayısı
    musteri    : en az bir kenarı olan müşteri; ort_derece = kenar / musteri
    urun       : H_k'den önce satılmış ürün (negatiflerin havuzu)
    tekrar_payi: birimlerin kenarı H_k'den önce zaten var olan payı (tekrar alım)
Denetimler (biri tutmazsa DUR): kenarlarda ilk alım günü > 7k; kenar sayısı k büyüdükçe artmaz; her birimin müşterisi
ve ürünü H_k'den önce görülmüş.

Kullanım (repo kökünden; Windows'ta önüne PYTHONUTF8=1):
    python3 araclar/graf_teshis.py --paket ~/hm_data/packages/hm-v1-smoke --pencere val [--csv cikti.csv]
Test penceresinde ve 2019 paketlerinde çalışmaz (v1.8 madde 2: test haftası görülmez).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hm_model import sablon as S  # noqa: E402
from hm_model import zaman as Z  # noqa: E402

PENCERELER = ("cv1", "cv2", "val")


def teshis(veri) -> pl.DataFrame:
    g = Z.HaftalikGraf(veri)
    n0 = g.ku.size
    satirlar = []
    onceki = None
    for h in np.unique(g.hafta):
        h = int(h)
        ku, ki = g.kenarlar(h)
        if ku.size and not np.all(g.kilk[:ku.size] > 7 * h):
            raise SystemExit(f"DUR: H_{h} grafında ilk alımı H_{h} başlangıcından sonra olan kenar var (sızıntı)")
        if onceki is not None and ku.size > onceki:
            raise SystemExit(f"DUR: H_{h} kenar sayısı ({ku.size}) bir sonraki haftanınkinden ({onceki}) büyük")
        onceki = ku.size
        sec = g.hafta == h
        bu, bi = g.u[sec], g.i[sec]
        anahtar = np.sort(ku * g.n_i + ki)
        bk = bu * g.n_i + bi
        var = anahtar[np.clip(np.searchsorted(anahtar, bk), 0, max(anahtar.size - 1, 0))] == bk if anahtar.size \
            else np.zeros(bk.size, dtype=bool)
        musteri = np.unique(ku).size
        urun = int(np.searchsorted(-g.urun_ilk, -7 * h, side="left"))
        # birim yalnızca müşterinin geçmişi varsa ve ürün H_k'den önce satılmışsa girer: ikisi de bir kenar demektir
        if bu.size and not (np.all(np.isin(bu, ku)) and np.all(np.isin(bi, ki))):
            raise SystemExit(f"DUR: H_{h} biriminin müşterisinin ya da ürününün H_{h}'den önce kenarı yok")
        satirlar.append({"hafta": h, "birim": int(sec.sum()), "kenar": int(ku.size),
                         "kenar_payi": round(ku.size / n0, 4) if n0 else 0.0, "musteri": int(musteri),
                         "ort_derece": round(ku.size / musteri, 2) if musteri else 0.0, "urun": urun,
                         "tekrar_payi": round(float(var.mean()), 4) if var.size else 0.0})
    return pl.DataFrame(satirlar)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paket", required=True, help="paket klasörü (ör. ~/hm_data/packages/hm-v1-smoke)")
    ap.add_argument("--pencere", default="val", choices=PENCERELER)
    ap.add_argument("--csv", default=None, help="tabloyu bu dosyaya da yaz")
    a = ap.parse_args()
    pkg = S.paket_bul(str(Path(a.paket).expanduser()))
    if "2019" in Path(pkg).name:
        raise SystemExit("DUR (v1.8 madde 2): 2019 paketleri test haftasıdır; teşhis yalnızca 2020 paketlerinde.")
    _re, _tk, sp, _ = S.puanlayici_yukle(pkg)
    veri = S.veri_yukle(pkg, a.pencere, sp)
    t = teshis(veri)
    print(f"[graf_teshis] {Path(pkg).name} / {a.pencere}: {t.height} hafta, {int(t['birim'].sum())} birim, "
          f"tahmin grafında (k = 0) {veri.train.select('cust_idx', 'item_idx').unique().height} kenar; "
          "denetimler geçti")
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        print(t)
    if a.csv:
        t.write_csv(a.csv)
        print(f"[graf_teshis] yazıldı: {a.csv}")


if __name__ == "__main__":
    main()
