"""Operaciones por palabra de cada decodificador (métrica de costo de la propuesta).

El tiempo medido depende de la máquina y de la biblioteca; contar operaciones no. Se cuentan
las de las ecuaciones tal como están implementadas, en dos columnas:

- aritméticas: sumas y multiplicaciones;
- no lineales: exp, log, tanh y atanh, que cuestan varias veces más.

Se omiten los términos que no crecen con el código: escalar por 2 o 1/2, recortes, comparaciones.

Con E aristas en el grafo de Tanner y P = sum_i g_i (g_i - 1) pares de aristas que comparten
el bit i (g_i = grado del bit), una iteración de BP cuesta:

    bit -> restricción (ec. 3):  P sumas
    restricción -> bit (ec. 4):  4E sumas (total menos el propio, en log-magnitud y en signo)
                                 y 4E no lineales (tanh, log, exp, atanh)
    creencia:                    E sumas

El BP neuronal (ec. 5) agrega E + P multiplicaciones por los pesos.
"""


def _edges_and_pairs(H):
    deg = H.sum(axis=0).astype(int)
    return int(deg.sum()), int((deg * (deg - 1)).sum())


def bp_ops(H, T, weighted=False):
    """(aritméticas, no lineales) de T iteraciones de BP, o de BP neuronal si weighted."""
    E, P = _edges_and_pairs(H)
    arithmetic = P + 5 * E + (E + P if weighted else 0)
    return T * arithmetic, T * 4 * E


def exact_ops(n, k):
    """Enumeración: tres productos con las 2^k palabras (log-verosimilitud, p(c_i=0|y) y
    p(c_i=1|y)), cada uno con n sumas y n multiplicaciones, y una exponencial por palabra."""
    return 3 * 2 * n * 2**k, 2**k


def mlp_ops(n, k, hidden):
    """Una suma y una multiplicación por cada peso de las capas lineales."""
    dims = [n, *hidden, k]
    return 2 * sum(a * b for a, b in zip(dims, dims[1:])), 0
