from decoding.bp import TannerGraph
from decoding.codes import CODES, get_code
from decoding.complexity import _edges_and_pairs, bp_ops, exact_ops, mlp_ops


def test_edges_and_pairs_match_the_graph_used_by_bp():
    for key in CODES:
        for H in get_code(key).H.values():
            g = TannerGraph(H)
            assert _edges_and_pairs(H) == (g.E, g.P)


def test_counts_by_hand_on_hamming74():
    # H sistemática: 12 aristas; grados 2, 2, 2, 3, 1, 1, 1 -> P = 2 + 2 + 2 + 6 = 12.
    H = get_code("hamming74").H["sistematica"]
    assert bp_ops(H, T=1) == (12 + 5 * 12, 4 * 12)
    assert bp_ops(H, T=5, weighted=True) == (5 * (72 + 24), 5 * 48)
    assert exact_ops(7, 4) == (6 * 7 * 16, 16)
    assert mlp_ops(7, 4, (3,)) == (2 * (7 * 3 + 3 * 4), 0)
