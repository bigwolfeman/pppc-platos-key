import numpy as np
import pytest

from lab.portable_rehearsal.lexical import vector
from lab.rehearsal_transfer import lexical_control as c
from lab.rehearsal_transfer import study


def test_hashing():
    a = vector("ONE   request!")
    np.testing.assert_array_equal(a, vector(" one request!\n"))
    np.testing.assert_allclose(np.linalg.norm(a), 1, atol=1.0e-6)
    assert a.shape == (4096,) and a.dtype == np.float32
    assert not np.array_equal(a, vector("another request"))
    with pytest.raises(ValueError):
        vector(" ")


def test_loader_injection(tmp_path):
    assert c.loader("practice", True).shape == (32, 4096)
    assert study.features("practice", True).shape == (32, 64)
    s = tmp_path / "fit"
    s.mkdir()
    (tmp_path / "predict").mkdir()
    c.training((s, 0, True))
    c.forecasting((tmp_path, 0, True))
    assert np.load(tmp_path / "predict/0.npy").shape == (2, 5, 16, 32)
