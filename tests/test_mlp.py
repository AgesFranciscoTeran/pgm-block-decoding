import numpy as np
import torch

from decoding.codes import codewords, get_code
from decoding.mlp import MLP, MLPDecoder, int_to_bits, make_batch, message_split, train


def test_message_split_is_a_partition():
    seen, unseen = message_split(11, seed=0)
    assert len(seen) == len(unseen) == 1024
    assert len(np.intersect1d(seen, unseen)) == 0
    assert np.array_equal(np.sort(np.concatenate([seen, unseen])), np.arange(2048))


def test_int_to_bits_matches_codewords_order():
    code = get_code("hamming74")
    m = int_to_bits(np.arange(16), 4)
    assert np.array_equal(codewords(code.G)[:, :4], m)    # G sistemática


def test_batch_only_uses_pool_messages():
    code = get_code("hamming1511")
    seen, _ = message_split(code.k, seed=1)
    _, m = make_batch(code, 2000, 3.0, np.random.default_rng(0), msg_pool=seen)
    idx = m.numpy().astype(np.int64) @ (1 << np.arange(code.k - 1, -1, -1))
    assert np.isin(idx, seen).all()


def test_training_learns_hamming74():
    code = get_code("hamming74")
    model = MLP(code.n, code.k)
    assert model.num_params() == 7 * 128 + 128 + 128 * 64 + 64 + 64 * 32 + 32 + 32 * 4 + 4
    hist = train(model, code, steps=1500, batch=500, ebn0_db=(1.0, 6.0), seed=0, log_every=500)
    assert hist[-1][1] < hist[0][1]
    llr, m = make_batch(code, 20_000, 4.0, np.random.default_rng(1))
    out = MLPDecoder(model).decode(llr.numpy())
    assert out["c_hat"].shape == (20_000, 4)
    assert (out["c_hat"] != m.numpy()).mean() < 0.02        # MAP ~5e-3 a 4 dB
