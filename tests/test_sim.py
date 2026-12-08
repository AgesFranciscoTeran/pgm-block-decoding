import numpy as np
import pytest

from decoding.codes import get_code
from decoding.sim import build_decoders, run_point, snr_at_bler


def test_snr_at_bler_interpolates_in_log_domain():
    # BLER 1e-2 a 2 dB y 1e-4 a 4 dB: 1e-3 está justo a la mitad, 3 dB.
    assert snr_at_bler([2, 4], [1e-2, 1e-4]) == pytest.approx(3.0)
    assert snr_at_bler([0, 1, 2], [0.5, 0.2, 0.1]) is None       # nunca llega


def test_run_point_stopping_rules_and_common_noise():
    code = get_code("hamming74")
    dec = build_decoders(code, bp_T=(5,))
    maxb = {"dura": 4000, "exacto": 2000, "BP": 4000}
    res = run_point(code, 0.0, dec, maxb, 1000, np.random.default_rng(0), min_block_errors=50)
    # A 0 dB hay muchos errores: todos paran por errores después de un solo lote.
    for r in res.values():
        assert r["stopped_by"] == "errors" and r["blocks"] == 1000
    res = run_point(code, 8.0, dec, maxb, 1000, np.random.default_rng(0), min_block_errors=50)
    # A 8 dB hay pocos errores: paran por el máximo, cada grupo con el suyo.
    assert res["ML"]["blocks"] == 2000 and res["dura"]["blocks"] == 4000
    assert all(r["stopped_by"] == "max_blocks" for r in res.values())
    assert 0 <= res["BP-sistematica-T5"]["mae_p_vs_map"] < 0.05
