"""Pruebas de BP.

1. En grafos SIN ciclos BP es exacto: debe coincidir con MAP por enumeración.
2. La implementación vectorizada coincide con una implementación literal (bucles) de las
   ecs. (3) y (4) en un grafo CON ciclos.
3. Propiedades básicas: sin ruido devuelve la palabra enviada; 'valid' es coherente.
"""

import math
from itertools import product

import numpy as np
import pytest
import torch

from decoding.bp import BPDecoder, TannerGraph, bp_iterations
from decoding.channel import transmit
from decoding.codes import Code, get_code, gf2_rref
from decoding.exact import ExactDecoder
from decoding.graph import girth


def _code_from_h(H):
    """Código definido por H (n pequeño): base del espacio nulo por enumeración."""
    n = H.shape[1]
    words = np.array([v for v in product([0, 1], repeat=n)
                      if not (H @ np.array(v) % 2).any()], dtype=np.uint8)
    G, _ = gf2_rref(words)
    return Code(name="arbol", G=G, H={"h": H})


TREE_HS = {
    # Paridad simple: una restricción sobre 5 bits.
    "paridad": np.array([[1, 1, 1, 1, 1]], dtype=np.uint8),
    # Repetición en cadena: c1 = c2 = c3 = c4.
    "repeticion": np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8),
    # Dos restricciones que comparten un bit, y una tercera colgando: un árbol.
    "arbol": np.array([[1, 1, 1, 0, 0, 0, 0],
                       [0, 0, 1, 1, 1, 0, 0],
                       [0, 0, 0, 0, 1, 1, 1]], dtype=np.uint8),
}


@pytest.mark.parametrize("name", list(TREE_HS))
def test_bp_is_exact_on_trees(name):
    H = TREE_HS[name]
    assert girth(H) == math.inf
    code = _code_from_h(H)
    llr = np.random.default_rng(0).normal(1.0, 2.0, size=(500, code.n))
    exact = ExactDecoder(code.G).decode(llr)["llr_post"]
    bp = BPDecoder(H, T=10).decode(llr)["llr_post"]
    assert np.allclose(bp, exact, atol=1e-8)


def _bp_literal(H, L, T):
    """Ecs. (3) y (4) tal cual, con diccionarios y bucles (un solo bloque)."""
    m, n = H.shape
    Nv = {i: [a for a in range(m) if H[a, i]] for i in range(n)}
    Nc = {a: [i for i in range(n) if H[a, i]] for a in range(m)}
    m_ca = {(a, i): 0.0 for a in range(m) for i in Nc[a]}
    for _ in range(T):
        m_va = {(i, a): L[i] + sum(m_ca[(b, i)] for b in Nv[i] if b != a)
                for i in range(n) for a in Nv[i]}
        # Mismo recorte que la implementación: atanh(±(1 - 1e-15)) para mensajes finitos.
        clip = lambda p: max(-1 + 1e-15, min(1 - 1e-15, p))
        m_ca = {(a, i): 2 * math.atanh(clip(math.prod(math.tanh(m_va[(j, a)] / 2)
                                                      for j in Nc[a] if j != i)))
                for a in range(m) for i in Nc[a]}
    return np.array([L[i] + sum(m_ca[(a, i)] for a in Nv[i]) for i in range(n)])


@pytest.mark.parametrize("variant", ["sistematica", "sobrecompleta"])
def test_vectorized_matches_literal_equations(variant):
    H = get_code("hamming74").H[variant]
    L = np.random.default_rng(1).normal(1.0, 1.5, size=(20, 7))
    bp = BPDecoder(H, T=4).decode(L)["llr_post"]
    for b in range(20):
        assert np.allclose(bp[b], _bp_literal(H, L[b], 4), atol=1e-9)


def test_unit_weights_equal_classic_bp():
    """Ec. (5) con todos los pesos en 1 es la ec. (3): base del BP neuronal."""
    H = get_code("hamming1511").H["sistematica"]
    g = TannerGraph(H)
    L = torch.randn(30, 15, dtype=torch.float64)
    a = bp_iterations(L, g, 5)
    b = bp_iterations(L, g, 5, w_ch=torch.ones(5, 15, dtype=torch.float64),
                      w_edge=torch.ones(5, g.P, dtype=torch.float64))
    assert all(torch.allclose(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("name", ["hamming74", "hamming1511", "bch3116"])
def test_noiseless_returns_codeword_and_valid(name):
    code = get_code(name)
    t = transmit(code, 200, 20.0, np.random.default_rng(2))    # prácticamente sin ruido
    for H in code.H.values():
        out = BPDecoder(H, T=5).decode(t["llr"])
        assert np.array_equal(out["c_hat"], t["c"])
        assert out["valid"].all() and (out["first_valid"] == 1).all()


def test_valid_flag_matches_syndrome():
    code = get_code("bch3116")
    H = code.H["sistematica"]
    t = transmit(code, 2000, 1.0, np.random.default_rng(3))
    out = BPDecoder(H, T=5).decode(t["llr"])
    syn_zero = ~((out["c_hat"].astype(int) @ H.T) % 2).any(axis=1)
    assert np.array_equal(out["valid"], syn_zero)
    assert (~out["valid"]).any()          # a 1 dB alguna decisión no es palabra código
