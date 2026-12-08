import math

import numpy as np
import pytest

from decoding.channel import ber_bpsk_uncoded, bpsk, ebn0_to_sigma2, transmit
from decoding.codes import get_code


def test_sigma2_formula():
    # R = 1, 0 dB: σ² = 1/2.  R = 1/2, 0 dB: σ² = 1.  +3 dB divide σ² por ~2.
    assert ebn0_to_sigma2(0.0, 1.0) == pytest.approx(0.5)
    assert ebn0_to_sigma2(0.0, 0.5) == pytest.approx(1.0)
    assert ebn0_to_sigma2(10 * math.log10(2), 1.0) == pytest.approx(0.25)


def test_bpsk_mapping():
    assert np.array_equal(bpsk(np.array([0, 1])), np.array([1.0, -1.0]))


def test_transmit_shapes_codewords_and_noise_variance():
    code = get_code("hamming74")
    rng = np.random.default_rng(0)
    t = transmit(code, 50_000, 2.0, rng)
    assert t["c"].shape == (50_000, 7) and t["m"].shape == (50_000, 4)
    assert np.array_equal(t["c"][:, :4], t["m"])                    # G sistemática
    assert not ((t["c"].astype(int) @ code.H["sistematica"].T) % 2).any()
    noise = t["y"] - bpsk(t["c"])
    assert noise.var() == pytest.approx(t["sigma2"], rel=0.02)
    assert np.allclose(t["llr"], 2 * t["y"] / t["sigma2"])


def test_reproducible_with_seed():
    code = get_code("hamming74")
    a = transmit(code, 10, 1.0, np.random.default_rng(123))
    b = transmit(code, 10, 1.0, np.random.default_rng(123))
    assert np.array_equal(a["y"], b["y"])


@pytest.mark.parametrize("ebn0_db", [0.0, 4.0])
def test_uncoded_ber_matches_theory(ebn0_db):
    """Con un 'código' trivial (R = 1) la BER de decisión dura debe ser Q(sqrt(2 Eb/N0))."""
    rng = np.random.default_rng(1)
    N = 400_000
    sigma = math.sqrt(ebn0_to_sigma2(ebn0_db, 1.0))
    c = rng.integers(0, 2, N)
    y = bpsk(c) + sigma * rng.standard_normal(N)
    ber = np.mean((y < 0) != c)
    assert ber == pytest.approx(float(ber_bpsk_uncoded(ebn0_db)), rel=0.05)


def test_systematic_hard_baseline_matches_simulation():
    """Copiar los bits sistemáticos de la transmisión codificada: BER = Q(sqrt(2 R Eb/N0))."""
    from decoding.channel import ber_systematic_hard
    code = get_code("bch3116")
    t = transmit(code, 40_000, 2.0, np.random.default_rng(4))
    ber = ((t["llr"][:, : code.k] < 0) != t["m"]).mean()
    assert ber == pytest.approx(float(ber_systematic_hard(2.0, code.rate)), rel=0.03)
