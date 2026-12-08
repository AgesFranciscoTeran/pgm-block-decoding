"""Receptor MLP (Gruber, Cammerer, Hoydis y ten Brink, 2017): método de contraste sin grafo.

Entrada: las n LLR del canal. Salida: k logits, uno por bit de información
(p(m_j = 1 | y) = sigmoid(logit_j)). Capas ocultas 128-64-32 con ReLU, como en Gruber et al.
No usa H: todo lo que sabe del código lo aprende de los ejemplos.

Como G es sistemática, los k bits de información son c[:, :k] y la BER del MLP se compara
directamente con la de MAP, BP y BP neuronal sobre esos mismos bits (retroalimentación).

Palabras vistas y no vistas (pregunta 3)
----------------------------------------
A diferencia de BP neuronal, el MLP no tiene la simetría que permite entrenar con la palabra
cero: tiene que ver las palabras. Para medir cuánto generaliza, un modelo "half" se entrena
solo con la mitad de los 2^k mensajes (elegidos al azar con semilla fija) y se evalúa por
separado en mensajes vistos y no vistos. El modelo "full" se entrena con todos.
"""

import json
from pathlib import Path

import numpy as np
import torch

from decoding.channel import ebn0_to_sigma2

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = (128, 64, 32)


class MLP(torch.nn.Module):
    def __init__(self, n, k, hidden=HIDDEN):
        super().__init__()
        layers, d = [], n
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.ReLU()]
            d = h
        layers.append(torch.nn.Linear(d, k))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, llr):
        return self.net(llr)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def message_split(k, seed):
    """Divide los 2^k mensajes (como enteros) en dos mitades al azar: (vistos, no vistos)."""
    perm = np.random.default_rng(seed).permutation(2**k)
    return np.sort(perm[: 2 ** (k - 1)]), np.sort(perm[2 ** (k - 1):])


def int_to_bits(idx, k):
    """Entero -> k bits, el más significativo primero (mismo orden que codes.codewords)."""
    return ((idx[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.uint8)


def make_batch(code, batch, ebn0_db, rng, msg_pool=None):
    """Lote (llr, m) con mensajes aleatorios; si msg_pool (enteros) se da, solo de ese conjunto."""
    if msg_pool is None:
        m = rng.integers(0, 2, size=(batch, code.k)).astype(np.uint8)
    else:
        m = int_to_bits(rng.choice(msg_pool, size=batch), code.k)
    db = (np.full(batch, float(ebn0_db)) if np.ndim(ebn0_db) == 0
          else rng.uniform(ebn0_db[0], ebn0_db[1], size=batch))
    sigma2 = ebn0_to_sigma2(db, code.rate)[:, None]
    c = (m.astype(np.int64) @ code.G.astype(np.int64)) % 2
    y = (1.0 - 2.0 * c) + np.sqrt(sigma2) * rng.standard_normal((batch, code.n))
    llr = 2.0 * y / sigma2
    return (torch.as_tensor(llr, dtype=torch.float32), torch.as_tensor(m, dtype=torch.float32))


def train(model, code, steps, batch, ebn0_db, seed, lr=1e-3, msg_pool=None, log_every=500):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history, acc = [], 0.0
    for step in range(1, steps + 1):
        llr, m = make_batch(code, batch, ebn0_db, rng, msg_pool)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(llr), m)
        opt.zero_grad()
        loss.backward()
        opt.step()
        acc += loss.item()
        if step % log_every == 0:
            history.append((step, acc / log_every))
            acc = 0.0
    return history


class MLPDecoder:
    """Interfaz de decodificador para sim.run_point: c_hat y p1 con k columnas."""

    def __init__(self, model):
        self.model = model.eval()

    @torch.no_grad()
    def decode(self, llr):
        logits = self.model(torch.as_tensor(llr, dtype=torch.float32)).double().numpy()
        return {"c_hat": (logits > 0).astype(np.uint8), "p1": 1.0 / (1.0 + np.exp(-logits))}


def model_path(code_key, tag):
    return ROOT / "results" / "models" / f"mlp_{code_key}_{tag}.pt"


def save(model, path, config):
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load(path):
    ckpt = torch.load(path, weights_only=False)
    cfg = ckpt["config"]
    model = MLP(cfg["n"], cfg["k"], tuple(cfg["hidden"]))
    model.load_state_dict(ckpt["state_dict"])
    return model, cfg


def load_mlp_decoders(code_key, code):
    """Para scripts/evaluate_learned.py: todos los MLP guardados de este código."""
    out = {}
    for p in sorted((ROOT / "results" / "models").glob(f"mlp_{code_key}_*.pt")):
        model, cfg = load(p)
        out[f"MLP-{cfg['tag']}"] = MLPDecoder(model)
    return out
