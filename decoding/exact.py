"""Inferencia exacta por enumeración de las 2^k palabras código (propuesta, ec. 2).

Verosimilitud de una palabra c (AWGN, bits independientes):

    log p(y | c) = sum_j log p(y_j | c_j) = const + (1/2) sum_j (1 - 2 c_j) L_j

porque log p(y_j|0) - log p(y_j|1) = L_j. Con prior uniforme sobre los mensajes,
p(c | y) ∝ exp( (1/2) x_c · L ), con x_c = 1 - 2c la palabra en BPSK.

- ML por bloque: argmax_c x_c · L (la palabra más probable).
- MAP por bit:   p(c_i = 1 | y) = sum_{c: c_i = 1} p(c | y)   (marginal de la ec. 2).
  Se reporta como LLR a posteriori  L̂_i = log p(c_i=0|y) / p(c_i=1|y).

Esta es la referencia para BP: con la ec. (1), BP intenta calcular exactamente estas
marginales. Solo usa G (el conjunto de palabras), así que es la misma para cualquier H.
El costo es O(2^k · n) por bloque: viable hasta k = 16.
"""

import numpy as np

from decoding.codes import codewords

LLR_CLIP = 50.0   # |L̂| máximo: p = 1/(1+e^50) ~ 2e-22, ya indistinguible de 0


class ExactDecoder:
    def __init__(self, G, chunk=256):
        self.C = codewords(G)                         # (2^k, n)
        self.X = 1.0 - 2.0 * self.C.astype(np.float64)
        self.Cf = self.C.astype(np.float64)
        self.chunk = chunk                            # bloques por lote (memoria: chunk·2^k)

    def decode(self, llr):
        """Devuelve c_ml (ML por bloque), c_hat (MAP por bit), llr_post y p1 = p(c_i=1|y)."""
        out_ml, out_p1, out_llr = [], [], []
        for s in range(0, len(llr), self.chunk):
            L = llr[s : s + self.chunk]
            score = 0.5 * L @ self.X.T                 # log p(y|c) + const, (B, 2^k)
            best = score.argmax(axis=1)
            out_ml.append(self.C[best])
            w = np.exp(score - score.max(axis=1, keepdims=True))   # estable numéricamente
            w /= w.sum(axis=1, keepdims=True)                      # p(c | y)
            p1 = w @ self.Cf                                       # (B, n)
            p0 = (w @ (1.0 - self.Cf))
            out_p1.append(p1)
            with np.errstate(divide="ignore"):
                out_llr.append(np.clip(np.log(p0) - np.log(p1), -LLR_CLIP, LLR_CLIP))
        llr_post = np.concatenate(out_llr)
        return {
            "c_hat": (llr_post < 0).astype(np.uint8),
            "c_ml": np.concatenate(out_ml),
            "llr_post": llr_post,
            "p1": np.concatenate(out_p1),
        }
