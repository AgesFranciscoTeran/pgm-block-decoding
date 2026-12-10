"""La red bayesiana del README y el campo de Markov de la ec. (1) son el mismo modelo."""

from itertools import product

import numpy as np

from decoding.channel import bpsk, transmit
from decoding.codes import get_code


def _bayes_net_posterior(code, y, sigma2):
    """p(m | y) multiplicando las distribuciones locales de la red bayesiana:
    p(m_j) = 1/2, c_i = XOR de sus padres (determinista) y p(y_i | c_i) gaussiana."""
    M = np.array(list(product([0, 1], repeat=code.k)))
    joint = np.full(len(M), 0.5**code.k)
    for i in range(code.n):
        parents = np.nonzero(code.G[:, i])[0]
        c_i = M[:, parents].sum(axis=1) % 2
        joint *= np.exp(-((y[i] - bpsk(c_i)) ** 2) / (2 * sigma2))
    return M, joint / joint.sum()


def _mrf_posterior(code, y, sigma2):
    """Ec. (1) sobre las 2^n configuraciones: factores de paridad por evidencia del canal."""
    C = np.array(list(product([0, 1], repeat=code.n)))
    checks = ~((C @ code.H["sistematica"].T.astype(int)) % 2).any(axis=1)
    w = checks * np.exp(-((y - bpsk(C)) ** 2).sum(axis=1) / (2 * sigma2))
    return C, w / w.sum()


def test_bayes_net_and_mrf_give_the_same_posterior():
    code = get_code("hamming74")
    t = transmit(code, 20, 1.0, np.random.default_rng(0))
    for y in t["y"]:
        M, p_bn = _bayes_net_posterior(code, y, t["sigma2"])
        C, p_mrf = _mrf_posterior(code, y, t["sigma2"])
        for i in range(code.k):              # G sistemática: c_i = m_i para i < k
            assert np.isclose(p_bn[M[:, i] == 1].sum(), p_mrf[C[:, i] == 1].sum())


def test_observing_y_couples_information_bits():
    """Los bits de información son independientes a priori; al observar y dejan de serlo
    (los bits de paridad son colisionadores con un descendiente observado)."""
    code = get_code("hamming74")
    y = np.array([0.1, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0])       # paridades claras, mensaje dudoso
    M, p = _bayes_net_posterior(code, y, 0.5)

    def dependence(p):
        a, b = M[:, 0] == 1, M[:, 1] == 1
        return abs(p[a & b].sum() - p[a].sum() * p[b].sum())

    assert dependence(np.full(len(M), 1 / len(M))) < 1e-12
    assert dependence(p) > 0.01
