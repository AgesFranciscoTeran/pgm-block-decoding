"""Decodificación por síndrome con decisión dura (línea base clásica, notas §3.3).

1. Decisión dura: z_i = 1 si L_i < 0, si no 0 (se descarta la confiabilidad |L_i|).
2. Síndrome: s = H z^T (mod 2). Si z = c + e con c palabra código, s = H e^T:
   el síndrome depende solo del error, no de la palabra enviada.
3. Se corrige con el líder de clase: el error de menor peso con ese síndrome
   (el más probable cuando cada bit se invierte independientemente con prob. < 1/2).

La tabla síndrome -> líder se construye recorriendo errores de peso 0, 1, 2, ...
hasta cubrir los 2^(n-k) síndromes. Con BCH(31,16) son 32768 síndromes.
"""

from itertools import combinations

import numpy as np


def _syndrome_index(S):
    """Convierte cada síndrome (fila de bits) en un entero para indexar la tabla."""
    weights = 1 << np.arange(S.shape[1], dtype=np.int64)
    return S.astype(np.int64) @ weights


class SyndromeDecoder:
    def __init__(self, H):
        """H debe tener rango completo n-k (p. ej. la sistemática)."""
        self.H = H.astype(np.int64)
        m, n = H.shape
        self.n = n
        self.table = np.full((2**m, n), 255, dtype=np.uint8)   # 255 = sin llenar
        filled = np.zeros(2**m, dtype=bool)
        w = 0
        while not filled.all():
            if w > n:
                raise ValueError("H no tiene rango completo")
            for pos in _chunks(combinations(range(n), w), 50_000):
                E = np.zeros((len(pos), n), dtype=np.uint8)
                for row, p in enumerate(pos):
                    E[row, list(p)] = 1
                idx = _syndrome_index((E @ self.H.T) % 2)
                # El primer error que llega a un síndrome tiene peso mínimo (w creciente).
                idx_u, first = np.unique(idx, return_index=True)
                new = ~filled[idx_u]
                self.table[idx_u[new]] = E[first[new]]
                filled[idx_u[new]] = True
            w += 1
        self.covering_radius = w - 1   # peso máximo de un líder de clase

    def decode(self, llr):
        z = (llr < 0).astype(np.uint8)
        idx = _syndrome_index((z.astype(np.int64) @ self.H.T) % 2)
        return {"c_hat": z ^ self.table[idx]}


def _chunks(it, size):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf
