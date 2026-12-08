"""Códigos de bloque: G sistemática y varias matrices H para el mismo código.

Convenciones
------------
- Todo es binario (0/1) en arrays de numpy; la aritmética es módulo 2.
- G es sistemática, G = [I_k | P]: los bits de información son c[:, :k].
  Así la BER se mide sobre los mismos k bits en todos los métodos (incluido el MLP).
- Un código tiene UNA G pero VARIAS H. Cualquier H con G H^T = 0 y rango n-k
  define el mismo código (mismo MAP), pero un grafo de Tanner distinto (distinto BP).
"""

from dataclasses import dataclass, field
from itertools import product

import numpy as np


# ---------------------------------------------------------------- álgebra en GF(2)

def gf2_rref(A):
    """Forma escalonada reducida en GF(2). Devuelve (filas no nulas, columnas pivote)."""
    A = np.array(A, dtype=np.uint8) % 2
    rows, cols = A.shape
    r, pivots = 0, []
    for c in range(cols):
        p = next((i for i in range(r, rows) if A[i, c]), None)
        if p is None:
            continue
        A[[r, p]] = A[[p, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    return A[:r], pivots


def gf2_rank(A):
    return len(gf2_rref(A)[1])


def systematic(G):
    """Lleva una G cualquiera a la forma [I_k | P] mediante operaciones de fila."""
    R, piv = gf2_rref(G)
    k = R.shape[0]
    if piv != list(range(k)):
        raise ValueError("las primeras k columnas no son un conjunto de información")
    return R


def h_from_systematic_g(G):
    """G = [I_k | P]  ->  H = [P^T | I_{n-k}]   (porque G H^T = P + P = 0 mod 2)."""
    k, n = G.shape
    P = G[:, k:]
    return np.hstack([P.T, np.eye(n - k, dtype=np.uint8)]).astype(np.uint8)


def codewords(G):
    """Las 2^k palabras código, una por fila (fila m = mensaje m en binario)."""
    k = G.shape[0]
    M = np.array(list(product([0, 1], repeat=k)), dtype=np.int64)
    return ((M @ G.astype(np.int64)) % 2).astype(np.uint8)


def dmin(G):
    """Distancia mínima = peso mínimo de las palabras no nulas (el código es lineal:
    d(a, b) = peso(a + b), y a + b también es palabra código)."""
    w = codewords(G).sum(axis=1)
    return int(w[w > 0].min())


# ---------------------------------------------------------------- polinomios en GF(2)
# Un polinomio es un entero: el bit i es el coeficiente de x^i.

def poly_divmod(a, b):
    q = 0
    db = b.bit_length() - 1
    while a and a.bit_length() - 1 >= db:
        s = a.bit_length() - 1 - db
        q ^= 1 << s
        a ^= b << s
    return q, a


def poly_to_vec(p, n):
    return np.array([(p >> i) & 1 for i in range(n)], dtype=np.uint8)


# ---------------------------------------------------------------- variantes de H

def h_combined(H):
    """Misma H, pero cada fila i se reemplaza por fila_i + fila_{i+1} (mod 2).
    La transformación es triangular e invertible: mismo código, grafo distinto."""
    m = H.shape[0]
    A = np.eye(m, dtype=np.int64) + np.eye(m, k=1, dtype=np.int64)
    return ((A @ H.astype(np.int64)) % 2).astype(np.uint8)


def h_dual_codewords(H):
    """Sobrecompleta: todas las palabras no nulas del código dual (2^(n-k) - 1 filas).
    Solo es práctico si n-k es pequeño (Hamming)."""
    D = codewords(H)
    return D[D.sum(axis=1) > 0]


def h_cyclic_shifts(h_row, rows):
    """Filas = desplazamientos cíclicos de h_row."""
    return np.stack([np.roll(h_row, j) for j in range(rows)]).astype(np.uint8)


# ---------------------------------------------------------------- códigos

@dataclass
class Code:
    name: str
    G: np.ndarray                      # k x n, sistemática [I_k | P]
    H: dict = field(default_factory=dict)  # nombre de variante -> matriz H
    dmin: int = 0                      # valor esperado (de la teoría)

    @property
    def n(self):
        return self.G.shape[1]

    @property
    def k(self):
        return self.G.shape[0]

    @property
    def rate(self):
        return self.k / self.n


def hamming(r):
    """Hamming(2^r - 1, 2^r - 1 - r). Las columnas de H son todos los vectores no nulos
    de r bits; los de peso 1 van al final para que H = [P^T | I]."""
    cols = [np.array(v, dtype=np.uint8) for v in product([0, 1], repeat=r) if any(v)]
    cols.sort(key=lambda v: (v.sum() == 1, tuple(v)))       # peso 1 al final
    PT = np.stack([c for c in cols if c.sum() > 1], axis=1)  # r x k
    n, k = 2**r - 1, 2**r - 1 - r
    G = np.hstack([np.eye(k, dtype=np.uint8), PT.T])
    Hs = h_from_systematic_g(G)
    # No hay variante "combinada": el dual de Hamming (código simplex) es equidistante,
    # todas sus palabras no nulas pesan 2^(r-1) y dos de ellas comparten 2^(r-2) bits.
    # Por eso TODA H mínima de Hamming tiene el mismo número de ciclos de longitud 4.
    return Code(
        name=f"Hamming({n},{k})",
        G=G,
        H={
            "sistematica": Hs,
            "sobrecompleta": h_dual_codewords(Hs),
        },
        dmin=3,
    )


BCH_31_16_G_OCTAL = "107657"   # polinomio generador, Lin & Costello (2004), tabla de BCH


def bch_31_16():
    n, k = 31, 16
    g = int(BCH_31_16_G_OCTAL, 8)                  # grado 15 = n - k
    q, rem = poly_divmod((1 << n) | 1, g)          # h(x) = (x^n + 1) / g(x)
    assert rem == 0, "g(x) no divide x^n + 1"
    # G cíclica: filas = x^i g(x); luego se lleva a forma sistemática.
    g_vec = poly_to_vec(g, n)
    G = systematic(np.stack([np.roll(g_vec, i) for i in range(k)]))
    # H cíclica: filas = desplazamientos del recíproco de h(x), x^k h(1/x).
    h_rev = poly_to_vec(q, n)[: k + 1][::-1]
    h_row = np.concatenate([h_rev, np.zeros(n - k - 1, dtype=np.uint8)])
    Hs = h_from_systematic_g(G)
    return Code(
        name="BCH(31,16)",
        G=G,
        H={
            "sistematica": Hs,
            "ciclica": h_cyclic_shifts(h_row, n - k),
            "combinada": h_combined(Hs),
            "sobrecompleta": h_cyclic_shifts(h_row, n),   # los n desplazamientos
        },
        dmin=7,
    )


def get_code(name):
    return {
        "hamming74": lambda: hamming(3),
        "hamming1511": lambda: hamming(4),
        "bch3116": bch_31_16,
    }[name]()


CODES = ["hamming74", "hamming1511", "bch3116"]
