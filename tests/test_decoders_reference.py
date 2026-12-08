"""Pruebas de las referencias: decisión dura con síndrome, ML por bloque y MAP por bit."""

from itertools import combinations

import numpy as np
import pytest

from decoding.channel import bpsk, transmit
from decoding.codes import codewords, get_code
from decoding.exact import ExactDecoder
from decoding.hard import SyndromeDecoder


def _llr_from_bits(z, scale=1.0):
    """LLR 'dura' a partir de bits recibidos: +scale si 0, -scale si 1."""
    return scale * bpsk(z)


# ------------------------------------------------------------ decisión dura

@pytest.mark.parametrize("name", ["hamming74", "hamming1511"])
def test_syndrome_corrects_every_single_error(name):
    code = get_code(name)
    dec = SyndromeDecoder(code.H["sistematica"])
    C = codewords(code.G)
    for i in range(code.n):
        z = C.copy()
        z[:, i] ^= 1
        assert np.array_equal(dec.decode(_llr_from_bits(z))["c_hat"], C)
    assert dec.covering_radius == 1          # Hamming es perfecto


def test_syndrome_bch_corrects_up_to_three_errors():
    code = get_code("bch3116")
    dec = SyndromeDecoder(code.H["sistematica"])
    rng = np.random.default_rng(0)
    C = codewords(code.G)[rng.integers(0, 2**16, 3000)]
    for w in (1, 2, 3):
        E = np.zeros_like(C)
        for row in range(len(C)):
            E[row, rng.choice(31, w, replace=False)] = 1
        assert np.array_equal(dec.decode(_llr_from_bits(C ^ E))["c_hat"], C)


def test_syndrome_table_is_complete_and_consistent():
    code = get_code("hamming1511")
    H = code.H["sistematica"]
    dec = SyndromeDecoder(H)
    assert (dec.table != 255).all()
    # Cada líder produce exactamente el síndrome de su fila.
    idx = ((dec.table.astype(int) @ H.T) % 2) @ (1 << np.arange(H.shape[0]))
    assert np.array_equal(idx, np.arange(2 ** H.shape[0]))


# ------------------------------------------------------------ inferencia exacta

def _brute_force_posteriors(code, y, sigma2):
    """Ec. (2) literal, con densidades gaussianas y sin el atajo de las LLR."""
    C = codewords(code.G)
    X = bpsk(C)
    lik = np.exp(-((y[None, :] - X) ** 2).sum(axis=1) / (2 * sigma2))   # p(y | c)
    post = lik / lik.sum()                                               # p(c | y)
    p1 = post @ C
    return C[post.argmax()], p1


def test_exact_matches_brute_force_on_hamming74():
    code = get_code("hamming74")
    dec = ExactDecoder(code.G)
    t = transmit(code, 200, 1.0, np.random.default_rng(5))
    out = dec.decode(t["llr"])
    for b in range(200):
        c_ml, p1 = _brute_force_posteriors(code, t["y"][b], t["sigma2"])
        assert np.array_equal(out["c_ml"][b], c_ml)
        assert np.allclose(out["p1"][b], p1, atol=1e-12)


def test_exact_noiseless_returns_sent_codeword():
    code = get_code("bch3116")
    dec = ExactDecoder(code.G)
    C = codewords(code.G)[::4096]
    out = dec.decode(_llr_from_bits(C, scale=4.0))
    assert np.array_equal(out["c_ml"], C) and np.array_equal(out["c_hat"], C)


def test_ml_beats_hard_decision_and_map_bit_beats_ml_on_bits():
    """En promedio: BLER(ML) <= BLER(síndrome) y BER(MAP bit) <= BER(ML)."""
    code = get_code("hamming1511")
    t = transmit(code, 20_000, 2.0, np.random.default_rng(7))
    ex = ExactDecoder(code.G).decode(t["llr"])
    hd = SyndromeDecoder(code.H["sistematica"]).decode(t["llr"])
    bler = lambda c_hat: np.any(c_hat != t["c"], axis=1).mean()
    ber = lambda c_hat: (c_hat != t["c"]).mean()
    assert bler(ex["c_ml"]) < bler(hd["c_hat"])
    assert ber(ex["c_hat"]) <= ber(ex["c_ml"]) * 1.02    # margen por ruido de simulación


def test_map_posteriors_are_calibrated():
    """Si MAP dice p(c_i=1|y) ≈ p, la frecuencia real de c_i=1 debe ser ≈ p."""
    code = get_code("hamming74")
    t = transmit(code, 50_000, 0.0, np.random.default_rng(9))
    p1 = ExactDecoder(code.G).decode(t["llr"])["p1"].ravel()
    c = t["c"].ravel()
    for lo, hi in [(0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9)]:
        sel = (p1 >= lo) & (p1 < hi)
        assert c[sel].mean() == pytest.approx(p1[sel].mean(), abs=0.02)
