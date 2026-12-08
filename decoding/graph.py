"""Medidas de estructura del grafo de Tanner de una H (pregunta 1).

El grafo de Tanner tiene n nodos variable (bits) y m nodos de restricción (filas de H);
hay una arista (a, i) si H[a, i] = 1. Es bipartito, así que todo ciclo tiene longitud par
y el más corto posible es 4.
"""

from collections import deque

import numpy as np


def count_4cycles(H):
    """Un ciclo de longitud 4 = dos restricciones que comparten dos bits.
    Si las filas a y b comparten s columnas, forman C(s, 2) ciclos de longitud 4."""
    H = H.astype(np.int64)
    S = H @ H.T                                 # S[a, b] = número de bits compartidos
    iu = np.triu_indices(H.shape[0], k=1)       # cada par de filas una sola vez
    s = S[iu]
    return int((s * (s - 1) // 2).sum())


def girth(H):
    """Cintura = longitud del ciclo más corto (inf si el grafo es un árbol/bosque).
    BFS desde cada nodo: una arista que cierra hacia un nodo ya visitado (que no es
    el padre) cierra un ciclo de longitud d[u] + d[v] + 1."""
    m, n = H.shape
    adj = [[] for _ in range(n + m)]            # nodos 0..n-1 bits, n..n+m-1 restricciones
    for a, i in zip(*np.nonzero(H)):
        adj[i].append(n + a)
        adj[n + a].append(i)
    best = np.inf
    for s in range(n + m):
        dist, parent = {s: 0}, {s: -1}
        q = deque([s])
        while q:
            u = q.popleft()
            if 2 * dist[u] + 1 >= best:
                break
            for v in adj[u]:
                if v not in dist:
                    dist[v], parent[v] = dist[u] + 1, u
                    q.append(v)
                elif parent[u] != v:
                    best = min(best, dist[u] + dist[v] + 1)
    return best


def summary(H):
    """Resumen para tablas: tamaño, aristas, grados, cintura y ciclos de longitud 4."""
    col_deg = H.sum(axis=0)
    row_deg = H.sum(axis=1)
    return {
        "filas": H.shape[0],
        "aristas": int(H.sum()),
        "grado_bit_medio": float(col_deg.mean()),
        "grado_restr_medio": float(row_deg.mean()),
        "cintura": girth(H),
        "ciclos4": count_4cycles(H),
    }
