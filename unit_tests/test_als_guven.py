"""ALS güven ağırlığı kural kitabındaki gibi 1 + α·w olmalı (Bölüm 3)."""
import numpy as np
import polars as pl
import pytest

pytest.importorskip("implicit")


class _Veri:
    n_customers, n_items = 2, 3
    train = pl.DataFrame({"cust_idx": [0, 0, 1], "item_idx": [0, 1, 1], "day_idx": [1, 29, 57]})
    item_static = None


@pytest.mark.parametrize("tau", [28.0, None])
def test_guven_bir_arti_alfa_w(monkeypatch, tau):
    from hm_model import als as A
    monkeypatch.setattr(A.S2, "S2", lambda *a: None)
    m = A.ALS(_Veri(), {"alpha": 10.0, "tau": tau}, seed=42)
    yas = np.array([1.0, 29.0, 57.0])
    w = np.ones(3) if tau is None else np.exp(-yas / tau)
    # implicit'in uyguladığı güven = verilen değer * modelin alpha'sı
    assert np.allclose(m.ui.data * m.model.alpha, 1.0 + 10.0 * w, rtol=1e-6)
