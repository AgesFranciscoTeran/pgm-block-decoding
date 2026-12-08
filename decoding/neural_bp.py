"""BP neuronal (Nachmani, Be'ery y Burshtein, 2016): BP con pesos aprendidos (propuesta, ec. 5).

    m_{i->a}^(t) = w_i^(t) L_i + sum_{a' in N(i) \\ a} w_{a'i->a}^(t) m_{a'->i}^(t-1)

Parámetros: por cada iteración t, un peso por bit (w_ch, forma (T, n)) y un peso por par de
aristas (w_edge, forma (T, P)). Se inicializan en 1, así que antes de entrenar el modelo ES
el BP clásico (decoding/bp.py) y el entrenamiento solo puede corregirlo a partir de ahí.
La actualización restricción -> bit (ec. 4) no tiene pesos.

Entrenamiento (propuesta: entropía cruzada binaria = máxima verosimilitud de los pesos):
    p_i^(t) = sigmoid(-L̂_i^(t)) = p(c_i = 1 | y) estimada en la iteración t
    pérdida = (1/T) sum_t BCE(p^(t), c)          ("multiloss" de Nachmani)
Promediar sobre las iteraciones da gradiente directo a los pesos de las primeras iteraciones.

Simetría y palabra cero
-----------------------
Si se transmite c en vez de 0, las LLR cambian como L' = L ⊙ x_c (x_c = 1 - 2c en BPSK) y
BP, con o sin pesos, cumple L̂(L') = L̂(L) ⊙ x_c: el producto de signos en una restricción
vale 1 porque c cumple la paridad. Entonces el error de BP neuronal no depende de la palabra
enviada, y basta entrenar con la palabra cero (Nachmani et al.). Esto se prueba en
tests/test_neural_bp.py y es la base de la comparación con el MLP en palabras no vistas.
"""

import math

import numpy as np
import torch

from decoding.bp import TannerGraph, bp_iterations
from decoding.channel import ebn0_to_sigma2


class NeuralBP(torch.nn.Module):
    def __init__(self, H, T=5):
        super().__init__()
        self.H = np.asarray(H, dtype=np.uint8)
        self.graph = TannerGraph(self.H)
        self.T = T
        self.w_ch = torch.nn.Parameter(torch.ones(T, self.graph.n))
        self.w_edge = torch.nn.Parameter(torch.ones(T, self.graph.P))

    def forward(self, llr):
        """Lista de T tensores (B, n) con la creencia L̂ en cada iteración."""
        return bp_iterations(llr, self.graph, self.T, self.w_ch, self.w_edge)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def weights(self):
        return self.w_ch.detach().numpy().copy(), self.w_edge.detach().numpy().copy()


def multiloss(outputs, c):
    """BCE promedio sobre iteraciones. p(c_i = 1) = sigmoid(-L̂_i), así que el logit de c_i=1
    es -L̂_i."""
    target = c.to(outputs[0].dtype)
    return sum(torch.nn.functional.binary_cross_entropy_with_logits(-o, target)
               for o in outputs) / len(outputs)


def make_batch(code, batch, ebn0_db, rng, zero_codeword):
    """Lote de entrenamiento. ebn0_db: un valor o un intervalo (lo, hi) del que se sortea
    un Eb/N0 por bloque. Devuelve (llr, c) como tensores float32."""
    if np.ndim(ebn0_db) == 0:
        db = np.full(batch, float(ebn0_db))
    else:
        db = rng.uniform(ebn0_db[0], ebn0_db[1], size=batch)
    sigma2 = ebn0_to_sigma2(db, code.rate)[:, None]
    if zero_codeword:
        c = np.zeros((batch, code.n), dtype=np.uint8)
    else:
        m = rng.integers(0, 2, size=(batch, code.k))
        c = ((m @ code.G.astype(np.int64)) % 2).astype(np.uint8)
    y = (1.0 - 2.0 * c) + np.sqrt(sigma2) * rng.standard_normal((batch, code.n))
    llr = 2.0 * y / sigma2
    return torch.as_tensor(llr, dtype=torch.float32), torch.as_tensor(c, dtype=torch.float32)


def train(model, code, steps, batch, ebn0_db, seed, lr=1e-2, zero_codeword=True,
          log_every=100):
    """Adam sobre la multiloss. Devuelve el historial [(paso, pérdida media del tramo)]."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history, acc = [], 0.0
    for step in range(1, steps + 1):
        llr, c = make_batch(code, batch, ebn0_db, rng, zero_codeword)
        loss = multiloss(model(llr), c)
        opt.zero_grad()
        loss.backward()
        opt.step()
        acc += loss.item()
        if step % log_every == 0:
            history.append((step, acc / log_every))
            acc = 0.0
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"pérdida no finita en el paso {step}")
    return history
