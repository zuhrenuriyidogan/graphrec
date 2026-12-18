"""Faz 1 smoke doğrulama turu: Kaggle not defterlerini (kaggle_notebooklari/HM_*.ipynb) yerelde, smoke paketlerinde,
Kaggle'daki adım sırasıyla koşar. Her adım ayrı bir "oturum"dur (ayrı Python süreci); önceki adımın results klasörü
Kaggle'daki gibi Input olarak eklenir. Not defterinin kodu değiştirilmez; yalnızca şunlar yerine konur:
  - /kaggle/ yolu -> grubun sabit bağlantı yolu (gömülü kaynakların metni, dolayısıyla sha256 oturumdan oturuma aynı);
  - MAX_EPOCHS 200 -> 2, deneme sayısı küçük;
  - paketler: hm-v1-tune -> hm-v1-smoke, hm-v1-ana -> hm-v1-smoke-ana, hm-v1-2019 -> hm-v1-smoke-2019.
hm-v1-smoke-ana, hm-v1-smoke'un yalnızca sample_id'si farklı kopyasıdır (çalışma klasöründe kurulur, paketler
klasörüne yazılmaz): Kaggle'da ayar (hm-v1-tune) ve ana (hm-v1) ayrı klasörlere yazdığı için smoke'ta da öyle olmalı.

Denetlenen senaryolar: K26/K27/Hücre 2b, ayar, oturum sınırı (11 sa geçmiş oturum deneme başlatmaz) ve kaldığı yerden
devam, graf karşılaştırması (LightGCN), dogrula (LightGCN'de K33 dalı zorlanır: aşan deneme + baz 3 seed), ana'nın
dogrula koşularını yeniden kullanması, ayar tablosunun sonradan değişmemesi, 2019 ve 2020 testleri, ikinci kip,
CPU modelleri (komut satırı), HM_Aciklama (anket, sadakat, demo), HM_Tablolar (2019, 2020).

Gerekenler: ~/hm_data/packages altında hm-v1-smoke ve hm-v1-smoke-2019; articles.csv (anket/demo için).
Kullanım (repo kökünden):
  python3 araclar/dogrula_tur.py <grup> [--calisma ~/hm_dogrula] [--paketler ~/hm_data/packages] [--articles yol]
Gruplar: lightgcn graphsage mlp lightfm twotower SASRec BERT4Rec SRGNN cpu olcum aciklama tablolar
(aciklama, lightgcn ve graphsage bittikten sonra; tablolar en son). Her oturumun çıktısı {calisma}/<etiket>.log;
grup bitince {calisma}/<Grup>_SON dosyası son sonuç klasörünü gösterir. Hata olursa süreç 1 ile çıkar.
2019 test oturumları (ve CPU 2019 testi) ile tablolar_2019'un stdout'u ne loga ne ekrana yazılır: smoke müşterileri
hm-v1'in alt kümesidir ve smoke-2019 gerçek 2019 test haftasıdır (v1.8: 2019 haftasının skoru görülmez).
tablolar_2019'da yalnızca hatasız koştuğu ve üç çıktı dosyasını yazdığı denetlenir; dosyalar açılmadan silinir.
Windows: sembolik bağlantı izni yoksa dizin junction'ı kullanılır; yollar not defterine düz eğik çizgiyle yazılır;
alt süreçler UTF-8 kipindedir (PYTHONUTF8=1) ve oturum betiği Path.write_text'i "\\n" satır sonuyla çalıştırır
(gömülü kod dosyalarının baytları, dolayısıyla sha256'ları Mac/Linux/Kaggle'dakiyle aynı kalır).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SP = Path.home() / "hm_dogrula"
PK = Path.home() / "hm_data/packages"
ART = Path.home() / "hm_data/raw/data/raw/articles.csv"
GRUP = "x"
PAKETLER = ("hm-v1-smoke", "hm-v1-smoke-ana", "hm-v1-smoke-2019")
WINDOWS = os.name == "nt"
# Windows'ta oturum betiğinin başına eklenir: Path.write_text varsayılan olarak "\n" yazar (Linux/Kaggle'daki gibi).
# Not defterleri model kodunu write_text ile diske yazar ve sha256 dosya baytlarından hesaplanır.
LF_ONSOZ = (
    "import pathlib as _pl\n"
    "_wt = _pl.Path.write_text\n"
    "def _write_text_lf(self, data, encoding=None, errors=None, newline=None):\n"
    "    return _wt(self, data, encoding, errors, '\\n' if newline is None else newline)\n"
    "_pl.Path.write_text = _write_text_lf\n"
    "del _pl\n"
)


def baglanti_kur(link: Path, hedef: Path) -> None:
    """Dizin bağlantısı: sembolik bağlantı; Windows'ta izin yoksa (Geliştirici Modu kapalı) dizin junction'ı."""
    try:
        link.symlink_to(hedef, target_is_directory=True)
    except OSError:
        if not WINDOWS:
            raise
        import _winapi
        _winapi.CreateJunction(str(Path(hedef).resolve()), str(link.absolute()))


def baglanti_kaldir(link: Path) -> None:
    """baglanti_kur'un kurduğu bağlantıyı kaldırır; hedefe dokunmaz."""
    if WINDOWS and link.is_junction():
        os.rmdir(link)
    else:
        link.unlink()


def paketleri_kur() -> Path:
    """{calisma}/paketler: smoke ve smoke-2019'a bağlantı, smoke-ana kopyası (sample_id farklı)."""
    d = SP / "paketler"
    d.mkdir(parents=True, exist_ok=True)
    for p in ("hm-v1-smoke", "hm-v1-smoke-2019"):
        if not (PK / p / "SHA256SUMS").exists():
            raise SystemExit(f"DUR: {PK / p} yok")
        if not (d / p).exists():
            baglanti_kur(d / p, PK / p)
    ana = d / "hm-v1-smoke-ana"
    if not (ana / "SHA256SUMS").exists():
        shutil.rmtree(ana, ignore_errors=True)
        shutil.copytree(PK / "hm-v1-smoke", ana)
        f = ana / "config_hm_v1.json"
        s = f.read_text(encoding="utf-8")
        assert s.count('"sample_id": "hm-v1-smoke"') == 2, "config'te iki sample_id bekleniyordu"
        f.write_text(s.replace('"sample_id": "hm-v1-smoke"', '"sample_id": "hm-v1-smoke-ana"'), encoding="utf-8",
                     newline="\n")
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        sums = ana / "SHA256SUMS"
        satir = [(f"{h}  config_hm_v1.json" if l.endswith("  config_hm_v1.json") else l)
                 for l in sums.read_text().splitlines()]
        sums.write_text("\n".join(satir) + "\n", newline="\n")
    return d


def bag() -> Path:
    """Gruptaki her oturumun gördüğü sabit yol (Kaggle'daki /kaggle/ gibi)."""
    return SP / f"kg_{GRUP}"


def hucreler(ad):
    nb = json.load(open(REPO / f"kaggle_notebooklari/HM_{ad}.ipynb", encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def oturum(etiket, ad, ayar: dict, girdiler: list[Path], degisim=(), gizli=False):
    """Bir not defterini bir 'oturum' olarak koşar. ayar: izinli ayar satırlarının değerleri ('_n': deneme sayısı).
    degisim: (eski, yeni) metin çiftleri; her eski metin not defterinde bulunmalı.
    gizli: 2019 test haftasına dokunan oturumlar. smoke müşterileri hm-v1'in alt kümesi ve smoke-2019 gerçek 2019 test
    haftasıdır; stdout (skor satırları) ne loga ne ekrana yazılır, dönen çıktı boştur. stderr yalnızca loga yazılır."""
    bos = shutil.disk_usage(SP).free / 2**30
    if bos < 3:
        raise SystemExit(f"DUR: diskte {bos:.1f} GB boş alan kaldı (en az 3 GB gerekli); yer açıp grubu yeniden başlatın")
    K = SP / etiket
    shutil.rmtree(K, ignore_errors=True)
    (K / "working").mkdir(parents=True)
    for p in PAKETLER:
        shutil.copytree(SP / "paketler" / p, K / "input" / p)
    for n, g in enumerate(girdiler):                                   # Kaggle'ın derin bağlama yolu
        shutil.copytree(g, K / "input" / "notebooks" / "ekip" / f"hm-onceki{n}" / "results")
    if ART.exists():
        (K / "input" / "hm").mkdir()
        shutil.copy(ART, K / "input" / "hm" / "articles.csv")
    L = bag()
    if L.is_symlink() or L.exists() or (WINDOWS and L.is_junction()):
        baglanti_kaldir(L)
    baglanti_kur(L, K)
    bulunan = {a: False for a, _ in degisim}
    kod = []
    for s in hucreler(ad):
        s = s.replace("/kaggle/", f"{L.as_posix()}/")       # Windows: ters eğik çizgi Python string'inde kaçış olur
        s = s.replace("MAX_EPOCHS = 200", "MAX_EPOCHS = 2")
        s = s.replace('"hm-v1-ana"', '"hm-v1-smoke-ana"').replace('"hm-v1-2019"', '"hm-v1-smoke-2019"')
        s = s.replace('"--paket-ana", "hm-v1-smoke-ana",',
                      '"--paket-ana", "hm-v1-smoke-ana", "--paket-tune", "hm-v1-smoke", "--n-deneme", '
                      f'"{ayar.get("_n", 3)}",')
        for k, v in ayar.items():
            if not k.startswith("_"):
                s = re.sub(rf"^{k} = [^\n#]*", f"{k} = {v!r} ", s, count=1, flags=re.M)
        for a, b in degisim:
            if a in s:
                bulunan[a] = True
                s = s.replace(a, b)
        kod.append(s)
    eksik = [a for a, v in bulunan.items() if not v]
    assert not eksik, f"değişim metni not defterinde yok: {eksik}"
    betik = K / "kos.py"
    betik.write_text((LF_ONSOZ if WINDOWS else "")
                     + "\n\n".join(f"print('=== hücre {n + 1}', flush=True)\n" + c for n, c in enumerate(kod)),
                     encoding="utf-8")
    r = subprocess.run([sys.executable, str(betik)], cwd=K, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    stdout = "(gizli: 2019 test haftası, stdout yazılmadı)\n" if gizli else r.stdout
    (SP / f"{etiket}.log").write_text(stdout + "\n--- STDERR ---\n" + r.stderr, encoding="utf-8")
    shutil.rmtree(K / "input", ignore_errors=True)       # disk: girdi kopyası artık gerekmez (çıktı working'de)
    print(f"[{etiket}] {'OK' if r.returncode == 0 else f'HATA rc={r.returncode}'}", flush=True)
    if r.returncode:
        print(f"stderr: {SP / f'{etiket}.log'}" if gizli else r.stderr[-3000:], flush=True)
        raise SystemExit(1)
    return K / "working" / "results", ("" if gizli else r.stdout)


def sabit_epoch(results: Path, model, kip):
    sys.path.insert(0, str(REPO))
    from hm_model import optuna_ayar as O
    a = types.SimpleNamespace(sonuclar=str(results), paket_ana=str(SP / "paketler" / "hm-v1-smoke-ana"), paketler="",
                              model=model, kip=kip or O.KIPLI.get(model), tuning=str(results / "tuning"))
    mod, ad, _ = O.model_yukle(model, a.kip)
    n, _p = O.secilen(a, O._ayar_adi(a), mod)
    e, epochlu, _ = O.ana_epochlari(a, ad, O.varyant_adi(n))
    return O.sabit_epoch_hesapla(e) if epochlu else None


def temizle(*sonuclar: Path) -> None:
    """Sonraki oturumun girdi olarak kopyaladığı önceki oturum klasörlerini siler (disk; her oturumun çıktısı bir
    öncekini içerdiği için birikir). Yalnızca grubun son çıktısı (_SON) kalır."""
    for r in sonuclar:
        K = r.parent.parent
        if K.parent == SP:
            shutil.rmtree(K, ignore_errors=True)


def _tablolar(r: Path) -> dict:
    return {f.name: f.read_bytes() for f in (r / "tuning").glob("*_optuna.csv")}


# K33 dalını zorlar (yalnızca LightGCN turu, yalnızca dogrula oturumu; optuna_ayar.py'de: şablon/model sha'sı değişmez)
K33_ZORLA = [("asanlar = [t for t in adaylar if t.value - b0.value > esik]", "asanlar = list(adaylar)")]


def defter_turu(ad, model, kip=None, ikinci_kip=None, graf=False, k33=False):
    e = ad
    r0, out = oturum(f"{e}_0_duman", ad, {"OPTUNA_ADIM": None, "SORGU_ANI_TESTI": True,
                                         "GPU_AYNI_SEED_KONTROLU": True}, [])
    assert "K26 kontrolleri geçti" in out
    m = re.search(r"kayıplar aynı=(\w+)\s+skor en büyük fark=(\S+)", out)
    print(f"[{e}] Hücre 2b: {m.group(0) if m else 'çıktı yok'}", flush=True)
    assert m and m.group(1) == "True" and float(m.group(2)) == 0.0, "Hücre 2b: aynı seed birebir aynı değil (CPU)"
    temizle(r0)
    r1, _ = oturum(f"{e}_1a_ayar", ad, {"OPTUNA_ADIM": "ayar", "_n": 2}, [])
    # Oturum sınırı: 11 saati geçmiş oturum yeni deneme başlatmaz, hatasız çıkar; çıktısı bir sonrakine girdi olur
    rs, out = oturum(f"{e}_1a2_oturum_siniri", ad, {"OPTUNA_ADIM": "ayar"}, [r1],
                     degisim=[("OTURUM_BASI = time.time()", "OTURUM_BASI = time.time() - 11.0 * 3600")])
    temizle(r1)
    assert "OTURUM SINIRI: bu oturumda 0 deneme koşuldu" in out and "en iyi epoch=" not in out, "oturum sınırı"
    assert len(list(rs.glob("hm-v1-smoke/*/val/optuna_*/params_seed42.json"))) == 2
    r2, out = oturum(f"{e}_1b_ayar_devam", ad, {"OPTUNA_ADIM": "ayar"}, [rs])
    temizle(rs)
    n_yeni = out.count("en iyi epoch=")
    n_klasor = len(list(r2.glob("hm-v1-smoke/*/val/optuna_*/params_seed42.json")))
    assert n_yeni == 1 and n_klasor == 3, f"devam senaryosu: yeni koşu {n_yeni}, deneme klasörü {n_klasor}"
    son = r2
    if graf:
        onceki = son
        son, out = oturum(f"{e}_1c_graf", ad, {"OPTUNA_ADIM": "graf"}, [son])
        temizle(onceki)
        assert out.count("en iyi epoch=") == 6, "graf: 6 koşu"
    onceki = son
    son, out = oturum(f"{e}_2_dogrula", ad, {"OPTUNA_ADIM": "dogrula"}, [son], degisim=K33_ZORLA if k33 else ())
    temizle(onceki)
    asti = "'asti': True" in out                       # smoke'ta kendiliğinden de aşılabilir
    if k33:
        assert asti, "K33 zorlandı ama asti False"
    n_dog = out.count("en iyi epoch=")
    assert n_dog == (6 if asti else 0), f"dogrula koşu sayısı {n_dog} (asti={asti})"
    tablo = _tablolar(son)
    assert tablo, "dogrula tuning tablosu yazmadı"
    onceki = son
    son, out = oturum(f"{e}_3_ana", ad, {"OPTUNA_ADIM": "ana"}, [son])
    temizle(onceki)
    n_atla = out.count("ATLA (var): hm-v1-smoke-ana/")
    assert n_atla == (3 if asti else 0), f"ana: dogrula'nın val koşularını yeniden kullanmalı, ATLA {n_atla}"
    assert out.count("en iyi epoch=") == (6 if asti else 9), "ana koşu sayısı"
    assert _tablolar(son) == tablo, "ayar tablosu ana'da değişti"
    se = sabit_epoch(son, model, kip)
    print(f"[{e}] sabit epoch = {se}", flush=True)
    onceki = son
    son, _ = oturum(f"{e}_4_test2019", ad, {"OPTUNA_ADIM": "test_2019", "OPTUNA_SABIT_EPOCH": se}, [son], gizli=True)
    temizle(onceki)
    assert len(list(son.glob("hm-v1-smoke-2019/*/test/*/params_seed*.json"))) == 3, "2019 testi: 3 seed"
    assert _tablolar(son) == tablo, "ayar tablosu testte değişti"
    onceki = son
    son, out = oturum(f"{e}_5_test2020", ad, {"OPTUNA_ADIM": "test", "OPTUNA_SABIT_EPOCH": se}, [son])
    temizle(onceki)
    assert len(list(son.glob("hm-v1-smoke-ana/*/test/*/params_seed*.json"))) == 3, "2020 testi: 3 seed"
    if ikinci_kip:
        k2 = f"{e}_{ikinci_kip}"
        onceki = son
        son, _ = oturum(f"{k2}_3_ana", ad, {"OPTUNA_ADIM": "ana", "KIP": ikinci_kip}, [son])
        temizle(onceki)
        se2 = sabit_epoch(son, model, ikinci_kip)
        print(f"[{k2}] sabit epoch = {se2}", flush=True)
        onceki = son
        son, _ = oturum(f"{k2}_4_test2019", ad, {"OPTUNA_ADIM": "test_2019", "KIP": ikinci_kip,
                                                 "OPTUNA_SABIT_EPOCH": se2}, [son], gizli=True)
        temizle(onceki)
    (SP / f"{e}_SON").write_text(str(son), encoding="utf-8")
    print(f"[{e}] TAMAM -> {son}", flush=True)


def cpu_turu(model):
    out = SP / f"cpu_{model}" / "results"
    shutil.rmtree(out.parent, ignore_errors=True)
    base = [sys.executable, "-m", "hm_model.optuna_ayar"]
    ortak = ["--model", model, "--paketler", str(SP / "paketler"), "--paket-tune", "hm-v1-smoke",
             "--paket-ana", "hm-v1-smoke-ana", "--sonuclar", str(out), "--n-deneme", "3"]

    def k(adim, *ek, etiket=None, gizli=False):
        r = subprocess.run(base + [adim] + ortak + list(ek), cwd=REPO, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        log = SP / f"cpu_{model}_{etiket or adim}.log"
        stdout = "(gizli: 2019 test haftası, stdout yazılmadı)\n" if gizli else r.stdout
        log.write_text(stdout + "\n--- STDERR ---\n" + r.stderr, encoding="utf-8")
        print(f"[cpu {model} {etiket or adim}] rc={r.returncode}", flush=True)
        if r.returncode:
            print(f"stderr: {log}" if gizli else r.stderr[-3000:], flush=True)
            raise SystemExit(1)
    for adim in ("ayar", "dogrula", "ana"):
        k(adim)
    se = sabit_epoch(out, model, None)
    ek = ["--test-onay"] + ([] if se is None else ["--sabit-epoch", str(se)])
    k("test", *ek, "--paket-test", "hm-v1-smoke-2019", etiket="test2019", gizli=True)
    k("test", *ek, etiket="test2020")
    (SP / f"cpu_{model}_SON").write_text(str(out), encoding="utf-8")
    print(f"[cpu {model}] TAMAM sabit epoch={se}", flush=True)


def main() -> None:
    global SP, PK, ART, GRUP
    ap = argparse.ArgumentParser()
    ap.add_argument("grup")
    ap.add_argument("--calisma", default=str(SP))
    ap.add_argument("--paketler", default=str(PK))
    ap.add_argument("--articles", default=str(ART))
    a = ap.parse_args()
    SP, PK, ART, GRUP = Path(a.calisma).expanduser(), Path(a.paketler).expanduser(), Path(a.articles).expanduser(), a.grup
    SP.mkdir(parents=True, exist_ok=True)
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["PYTHONUTF8"] = "1"                       # alt süreçler: Windows'ta da UTF-8
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    paketleri_kur()
    g = a.grup
    if g == "lightgcn":
        defter_turu("LightGCN_dikkat", "lightgcn_dikkat", graf=True, k33=True)
    elif g == "graphsage":
        defter_turu("GraphSAGE_dikkat", "graphsage_dikkat")
    elif g == "lightfm":
        defter_turu("LightFM_dikkat", "lightfm_dikkat", "hibrit", ikinci_kip="id")
    elif g == "mlp":
        defter_turu("MLP_dikkat", "mlp_dikkat")
    elif g == "twotower":
        defter_turu("TwoTower", "two_tower", "featid", ikinci_kip="feat")
    elif g in ("SASRec", "BERT4Rec", "SRGNN"):
        defter_turu(g, g.lower())
    elif g == "olcum":                                    # Faz 2: olcum (baz ×2, bütçe raporu) -> ayar deneme 2'den
        r0, out = oturum("MLP_olcum_0", "MLP_dikkat", {"OPTUNA_ADIM": "olcum"}, [])
        assert "FAZ 2 ÖLÇÜM" in out and out.count("en iyi epoch=") == 2, "olcum: iki baz denemesi ve rapor"
        assert not list(r0.glob("tuning/*_optuna.csv")) and list(r0.glob("tuning/olcum_*.json"))
        r1, out = oturum("MLP_olcum_1_ayar", "MLP_dikkat", {"OPTUNA_ADIM": "ayar"}, [r0])
        assert out.count("en iyi epoch=") == 1 and "deneme 2" in out, "ayar deneme 2'den sürmeli"
        temizle(r0, r1)
        print("[olcum] TAMAM", flush=True)
    elif g == "cpu":
        for m in ("als", "funksvd", "itemknn"):
            cpu_turu(m)
    elif g == "aciklama":
        if not ART.exists():
            raise SystemExit(f"DUR: articles.csv yok ({ART})")
        girdi = [Path((SP / f"{d}_SON").read_text(encoding="utf-8")) for d in ("LightGCN_dikkat", "GraphSAGE_dikkat")]
        for adim in ("anket", "sadakat", "demo"):
            res, out = oturum(f"aciklama_{adim}", "Aciklama", {"ADIM": adim, "N_SADAKAT": 15, "N_MADDE": 6}, girdi,
                              degisim=[(f'A.secilen_kosu("{bag().as_posix()}/input", model)',
                                        f'A.secilen_kosu("{bag().as_posix()}/input", model, "hm-v1-smoke-ana")')])
            print(out[-1500:], flush=True)
            assert any(res.parent.rglob("*.json")) or any(res.parent.rglob("*.csv")), f"aciklama {adim}: çıktı yok"
    elif g == "tablolar":
        girdi = [Path(p.read_text(encoding="utf-8")) for p in sorted(SP.glob("*_SON"))]
        modeller = [m for m, d in (("als", "cpu_als"), ("funksvd", "cpu_funksvd"), ("itemknn", "cpu_itemknn"),
                                   ("lightfm_dikkat_hibrit", "LightFM_dikkat"), ("lightfm_dikkat_id", "LightFM_dikkat"),
                                   ("mlp_dikkat", "MLP_dikkat"), ("lightgcn_dikkat", "LightGCN_dikkat"),
                                   ("graphsage_dikkat", "GraphSAGE_dikkat")) if (SP / f"{d}_SON").exists()]
        assert len(modeller) == 8, f"tablolar için 8 modelin turu bitmeli: {modeller}"
        for donem in ("2019", "2020"):
            gizli = donem == "2019"           # 2019: R1-R4 eğitimsiz, yani gerçek 2019 test skorları; çıktı açılmaz
            res, out = oturum(f"tablolar_{donem}", "Tablolar", {"DONEM": donem, "MODELLER": modeller}, girdi,
                              degisim=[('("hm-v1-smoke-ana", "hm-v1")', '("hm-v1-smoke-ana", "hm-v1-smoke-ana")'),
                                       ("T.graf_karsilastirmasi(KOK)",
                                        "T.graf_karsilastirmasi(KOK, sample_id='hm-v1-smoke')")], gizli=gizli)
            if gizli:
                d = res.parent / "tablolar"
                eksik = [f for f in ("karsilastirma", "ortalamalar", "kosular") if not (d / f"{f}_2019.csv").exists()]
                shutil.rmtree(d, ignore_errors=True)
                assert not eksik, f"tablolar_2019: çıktı yok: {eksik}"
                print("[tablolar_2019] hatasız koştu, üç çıktı dosyası yazıldı ve açılmadan silindi", flush=True)
            else:
                print(out[-3000:], flush=True)
    else:
        raise SystemExit(f"bilinmeyen grup: {g}")


if __name__ == "__main__":
    main()
