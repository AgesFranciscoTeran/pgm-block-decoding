import numpy as np
import torch

from decoding.bp import BPDecoder
from decoding.channel import transmit
from decoding.codes import codewords, get_code
from decoding.neural_bp import NeuralBP, make_batch, multiloss, train


def test_untrained_model_is_classic_bp():
    """Pesos iniciales = 1: el BP neuronal sin entrenar es exactamente BP."""
    code = get_code("hamming1511")
    H = code.H["sistematica"]
    t = transmit(code, 100, 2.0, np.random.default_rng(0))
    model = NeuralBP(H, T=5).double()
    with torch.no_grad():
        nbp = model(torch.as_tensor(t["llr"]))[-1].numpy()
    assert np.allclose(nbp, BPDecoder(H, T=5).decode(t["llr"])["llr_post"])


def test_symmetry_justifies_zero_codeword_training():
    """Con pesos CUALQUIERA: si se envía c, L' = L ⊙ x_c  =>  L̂(L') = L̂(L) ⊙ x_c.
    Por eso el desempeño no depende de la palabra enviada."""
    code = get_code("bch3116")
    model = NeuralBP(code.H["ciclica"], T=4).double()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        model.w_ch.copy_(torch.rand(model.w_ch.shape, generator=g) * 2)
        model.w_edge.copy_(torch.rand(model.w_edge.shape, generator=g) * 2)
        L = torch.randn(50, code.n, dtype=torch.float64, generator=g) * 3 + 2
        C = codewords(code.G)[np.random.default_rng(1).integers(0, 2**16, 50)]
        x = torch.as_tensor(1.0 - 2.0 * C, dtype=torch.float64)
        out_zero = model(L)[-1]
        out_c = model(L * x)[-1]
    assert torch.allclose(out_c, out_zero * x, atol=1e-9)


def test_parameter_count():
    code = get_code("hamming74")
    H = code.H["sistematica"]
    model = NeuralBP(H, T=5)
    # P = sum_i deg(i) (deg(i) - 1): pares de aristas que comparten el bit i.
    deg = H.sum(axis=0)
    assert model.num_params() == 5 * (code.n + int((deg * (deg - 1)).sum()))


def test_training_reduces_loss_and_gradients_flow():
    code = get_code("hamming74")
    model = NeuralBP(code.H["sistematica"], T=5)
    rng = np.random.default_rng(0)
    llr, c = make_batch(code, 4000, 2.0, rng, zero_codeword=True)
    before = multiloss(model(llr), c).item()
    train(model, code, steps=150, batch=500, ebn0_db=(1.0, 6.0), seed=0, log_every=50)
    after = multiloss(model(llr), c).item()
    assert after < before
    assert not torch.allclose(model.w_edge, torch.ones_like(model.w_edge))
