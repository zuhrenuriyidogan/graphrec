"""K27 (sorgu anı değişmezliği), karışım sarmalayıcısı için. Kesim sonrası olaylar ve hedefler bozulunca
top-20 değişmemeli. Taban model olarak şablonun popülerlik modeli kullanılır: sınanan yeni koddur.

    python -m unit_tests.k27_karisim --paket hm-v1-tune
"""
import argparse

from hm_model import gecmis_karisim as GK
from hm_model import sablon as S


def fabrika(veri, config, seed):
    return GK.GecmisKarisim(S.PopulerlikModeli(veri, {"kolon": "n_last14"}, seed), veri,
                            beta=1.0, gamma=8.0, bicim="yakinlik14")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paket", required=True)
    a = p.parse_args()
    raise SystemExit(0 if S.sorgu_ani_testi(fabrika, {}, a.paket) else 1)
