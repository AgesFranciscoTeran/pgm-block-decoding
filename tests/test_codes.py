import numpy as np
import pytest

from decoding.codes import CODES, codewords, dmin, get_code, gf2_rank
from decoding.graph import count_4cycles, girth

EXPECTED = {"hamming74": (7, 4, 3), "hamming1511": (15, 11, 3), "bch3116": (31, 16, 7)}


@pytest.fixture(scope="module", params=CODES)
def code(request):
    return request.param, get_code(request.param)


def test_dimensions_and_dmin(code):
    name, c = code
    n, k, d = EXPECTED[name]
    assert (c.n, c.k) == (n, k)
    assert dmin(c.G) == d


def test_g_is_systematic(code):
    _, c = code
    assert np.array_equal(c.G[:, : c.k], np.eye(c.k, dtype=np.uint8))


@pytest.mark.parametrize("variant", ["sistematica", "ciclica", "combinada", "sobrecompleta"])
def test_every_h_defines_the_same_code(code, variant):
    """Mismo código <=> G H^T = 0 y rango(H) = n - k."""
    _, c = code
    if variant not in c.H:
        pytest.skip("variante no definida para este código")
    H = c.H[variant]
    assert H.shape[1] == c.n
    assert not ((c.G.astype(int) @ H.T.astype(int)) % 2).any()
    assert gf2_rank(H) == c.n - c.k


def test_codewords_satisfy_all_checks(code):
    _, c = code
    C = codewords(c.G)
    assert len(np.unique(C, axis=0)) == 2**c.k
    for H in c.H.values():
        assert not ((C.astype(int) @ H.T.astype(int)) % 2).any()


def test_graph_metrics_on_known_graphs():
    # Dos restricciones sobre los mismos dos bits: un ciclo de longitud 4.
    H = np.array([[1, 1, 0], [1, 1, 1]], dtype=np.uint8)
    assert count_4cycles(H) == 1 and girth(H) == 4
    # Cadena (árbol): sin ciclos.
    H = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)
    assert count_4cycles(H) == 0 and girth(H) == np.inf
    # Ciclo de longitud 6: tres restricciones en anillo sobre tres bits.
    H = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.uint8)
    assert count_4cycles(H) == 0 and girth(H) == 6
