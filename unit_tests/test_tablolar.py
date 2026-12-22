"""Sonuç tabloları (v1.8 madde 5, K37): Holm, eşlenik bootstrap, referansların paketteki refs ile aynılığı, seed ortalaması."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hm_model import tablolar as T

SMOKE = Path.home() / "hm_data" / "packages" / "hm-v1-smoke"


def test_holm_elle():
    assert np.allclose(T.holm([0.01, 0.04, 0.03, 0.2]), [0.04, 0.09, 0.09, 0.2])
    assert T.holm([0.5, 0.6]) == [1.0, 1.0]


def test_bootstrap_taban_ve_aralik():
    rng = np.random.default_rng(1)
    c = pl.Series("cust_idx", np.arange(500))
    a = pl.DataFrame([c, pl.Series("deger", rng.random(500) + 1.0)])
    b = pl.DataFrame([c, pl.Series("deger", rng.random(500))])
    r = T.eslenik_bootstrap({"a": a, "b": b}, [("a", "b"), ("b", "b")], b=300).row(0, named=True)
    assert r["p_boot"] == pytest.approx(2 / 301) and r["ci_alt"] > 0.9 and r["ci_alt"] <= r["fark"] <= r["ci_ust"]
    z = T.eslenik_bootstrap({"a": a, "b": b}, [("b", "b")], b=300).row(0, named=True)
    assert z["fark"] == 0 and z["p_boot"] == 1.0


def test_bootstrap_eslenik_degilse_dur():
    a = pl.DataFrame({"cust_idx": [1, 2], "deger": [0.1, 0.2]})
    b = pl.DataFrame({"cust_idx": [1, 3], "deger": [0.1, 0.2]})
    with pytest.raises(SystemExit):
        T.eslenik_bootstrap({"a": a, "b": b}, [("a", "b")])


def test_onaylayici_aile():
    assert T.onaylayici_aile(["als", "lightgcn_dikkat", "mlp_dikkat"]) == [
        ("als", "R4"), ("lightgcn_dikkat", "R4"), ("mlp_dikkat", "R4"), ("lightgcn_dikkat", "als")]


@pytest.mark.skipif(not (SMOKE / "SHA256SUMS").exists(), reason="smoke paketi yok")
def test_referanslar_paketteki_refs_ile_ayni():
    per = T.referans_kullanici(str(SMOKE), "val")
    ref = pl.read_csv(SMOKE / "refs" / "refs_val.csv").filter(
        (pl.col("task") == T.GOREV) & (pl.col("scope") == T.KAPSAM))
    for r in T.REFERANSLAR:
        beklenen = float(ref.filter(pl.col("ref") == r)["ndcg@10"][0])
        assert abs(float(per[r]["deger"].mean()) - beklenen) < 1e-9, r
    assert all(per[r]["cust_idx"].equals(per["R1"]["cust_idx"]) for r in T.REFERANSLAR)


def test_seed_ortalamasi(tmp_path):
    d = tmp_path / "res" / "hm-v1" / "m" / "test" / "v"
    d.mkdir(parents=True)
    for s, k in ((42, 0.0), (43, 1.0), (44, 2.0)):
        pl.DataFrame({"cust_idx": [3, 1], "task": [T.GOREV] * 2, "scope": [T.KAPSAM] * 2,
                      "ndcg@10": [k, k + 0.5]}).write_parquet(d / f"per_user_metrics_seed{s}.parquet")
    df, seedler = T.model_kullanici(tmp_path, "hm-v1", "m", "test", "v")
    assert seedler == [42, 43, 44] and df["cust_idx"].to_list() == [1, 3]
    assert df["deger"].to_list() == [1.5, 1.0]


def test_kod_tutarliligi(tmp_path):
    """Bir hesap eski kodla sıfırdan başlarsa (farklı şablon ya da model sha256) DUR; hepsi aynıysa geçer."""
    import json

    def yaz(hesap, model, pencere, seed, t, m):
        d = tmp_path / hesap / "results" / "hm-v1" / model / pencere / "v0"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"params_seed{seed}.json").write_text(json.dumps({"code": {"template_sha256": t, "model_sha256": m}}))

    yaz("a", "lightgcn_dikkat", "val", 42, "T1", "M1")
    yaz("a", "lightgcn_dikkat", "test", 42, "T1", "M1")
    yaz("b", "als", "val", 42, "T1", "A1")
    yaz("b", "baska_model", "val", 42, "T9", "X")                  # listede olmayan model sayılmaz
    r = T.kod_tutarliligi(tmp_path, ["lightgcn_dikkat", "als"])
    assert r["n_kosu"] == 3 and r["template_sha256"] == "T1" and r["model_sha256"]["als"] == "A1"
    yaz("c", "als", "test", 43, "T2", "A1")                        # eski şablonla sıfırdan
    with pytest.raises(SystemExit, match="şablon sha256"):
        T.kod_tutarliligi(tmp_path, ["lightgcn_dikkat", "als"])
    import shutil
    shutil.rmtree(tmp_path / "c")
    yaz("d", "lightgcn_dikkat", "cv1", 42, "T1", "M2")             # eski model dosyasıyla
    with pytest.raises(SystemExit, match="lightgcn_dikkat model sha256"):
        T.kod_tutarliligi(tmp_path, ["lightgcn_dikkat", "als"])


def test_kod_tutarliligi_hic_kosu_yok(tmp_path):
    """Kökte MODELLER'den hiç koşu yoksa DUR (boş denetim geçmez)."""
    (tmp_path / "bos").mkdir()
    with pytest.raises(SystemExit, match="hiç koşusu"):
        T.kod_tutarliligi(tmp_path, ["als"])


def test_kod_tutarliligi_kosusuz_model(tmp_path):
    """MODELLER'deki bir modelin hiç koşusu yoksa (ör. klasör adı eşleşmiyor) DUR."""
    import json
    d = tmp_path / "a" / "results" / "hm-v1" / "als" / "val" / "v0"
    d.mkdir(parents=True)
    (d / "params_seed42.json").write_text(json.dumps({"code": {"template_sha256": "T1", "model_sha256": "A1"}}))
    with pytest.raises(SystemExit, match=r"koşusu olmayan model\(ler\): \['lightgcn_dikkat'\]"):
        T.kod_tutarliligi(tmp_path, ["als", "lightgcn_dikkat"])


@pytest.mark.parametrize("code", [None, {}, {"model_sha256": "A1"}, {"template_sha256": "T1"}])
def test_kod_tutarliligi_eksik_sha(tmp_path, code):
    """code alanı ya da sha'lardan biri eksikse DUR; bütün koşularda eksik olsa bile 'tek sürüm' sayılmaz."""
    import json
    d = tmp_path / "a" / "results" / "hm-v1" / "als" / "val" / "v0"
    d.mkdir(parents=True)
    (d / "params_seed42.json").write_text(json.dumps({} if code is None else {"code": code}))
    with pytest.raises(SystemExit, match="alanı eksik 1 koşu"):
        T.kod_tutarliligi(tmp_path, ["als"])


def test_smoke_2019_tablosu_yalnizca_gizli_turda(monkeypatch, tmp_path):
    monkeypatch.delenv("HM_GIZLI_2019", raising=False)
    with pytest.raises(SystemExit, match="2019 test haftası"):
        T.model_kullanici(tmp_path, "hm-v1-smoke-2019", "als", "test", "baz")
    with pytest.raises(SystemExit, match="koşusu yok"):          # val ve birincil paket korumaya takılmaz
        T.model_kullanici(tmp_path, "hm-v1-smoke-2019", "als", "val", "baz")
    with pytest.raises(SystemExit, match="koşusu yok"):
        T.model_kullanici(tmp_path, "hm-v1-2019", "als", "test", "baz")


def test_eksik_seed_dur(tmp_path):
    d = tmp_path / "res" / "hm-v1" / "m" / "test" / "v"
    d.mkdir(parents=True)
    for s in (42, 43):
        pl.DataFrame({"cust_idx": [1], "task": [T.GOREV], "scope": [T.KAPSAM],
                      "ndcg@10": [0.1]}).write_parquet(d / f"per_user_metrics_seed{s}.parquet")
    with pytest.raises(SystemExit, match="seed"):
        T.model_kullanici(tmp_path, "hm-v1", "m", "test", "v")
