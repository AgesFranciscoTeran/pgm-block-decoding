"""Propagación de creencias (sum-product) en el dominio de LLR (propuesta, ecs. 3-5).

Grafo de Tanner de H: una arista e = (a, i) por cada H[a, i] = 1. Los mensajes viven en
las aristas; en cada iteración t = 1..T:

  bit -> restricción  (ec. 3, y ec. 5 con pesos):
      m_{i->a} = w_i L_i + sum_{a' in N(i) \\ a} w_{a'i->a} m_{a'->i}

  restricción -> bit  (ec. 4):
      m_{a->i} = 2 atanh( prod_{j in N(a) \\ i} tanh(m_{j->a} / 2) )

  creencia final:
      L̂_i = L_i + sum_{a in N(i)} m_{a->i}

Con todos los pesos w = 1 es BP clásico; con pesos aprendidos es el BP neuronal de
Nachmani et al. (2016). Los pesos pueden cambiar en cada iteración: w_ch tiene forma
(T, n) y w_edge (T, P), donde P es el número de pares (a'->i, i->a) con a' != a.

Detalles numéricos
- El producto "de todos menos uno" se calcula como suma de log|tanh| total menos la
  propia, y el signo como paridad del número de negativos. Evita dividir por tanh ~ 0.
- El argumento de atanh se recorta a ±(1 - eps) para que el mensaje sea finito.
- La implementación está en torch para que el BP neuronal derive a través de ella.
"""

import numpy as np
import torch


class TannerGraph:
    """Índices de aristas de H, precalculados una vez."""

    def __init__(self, H):
        H = np.asarray(H, dtype=np.uint8)
        self.m, self.n = H.shape
        chk, var = np.nonzero(H)                  # aristas e = (chk[e], var[e])
        self.E = len(chk)
        self.edge_chk = torch.as_tensor(chk, dtype=torch.long)
        self.edge_var = torch.as_tensor(var, dtype=torch.long)
        # Pares (e_src -> e_dst) que comparten el bit i y tienen restricción distinta:
        # m_{a'->i} (arista src) entra en m_{i->a} (arista dst).
        src, dst = [], []
        for i in range(self.n):
            edges_i = np.nonzero(var == i)[0]
            for e_dst in edges_i:
                for e_src in edges_i:
                    if e_src != e_dst:
                        src.append(e_src)
                        dst.append(e_dst)
        self.pair_src = torch.as_tensor(src, dtype=torch.long)
        self.pair_dst = torch.as_tensor(dst, dtype=torch.long)
        self.P = len(src)


def bp_iterations(llr, graph, T, w_ch=None, w_edge=None):
    """Corre T iteraciones de BP (o BP neuronal si se dan pesos).

    llr: tensor (B, n) con las LLR del canal.
    Devuelve una lista de T tensores (B, n): la creencia L̂ después de cada iteración.
    """
    B = llr.shape[0]
    dtype = llr.dtype
    eps = 1e-15 if dtype == torch.float64 else 1e-7
    tiny = torch.finfo(dtype).tiny
    g = graph
    msg_c = llr.new_zeros(B, g.E)                 # m_{a->i}, empieza en 0
    L_edge = llr[:, g.edge_var]                   # L_i copiado en cada arista (a, i)
    outputs = []
    for t in range(T):
        # ---- bit -> restricción (ec. 3 / ec. 5)
        wc = 1.0 if w_ch is None else w_ch[t][g.edge_var]
        we = 1.0 if w_edge is None else w_edge[t]
        incoming = msg_c[:, g.pair_src] * we
        msg_v = wc * L_edge + llr.new_zeros(B, g.E).index_add(1, g.pair_dst, incoming)

        # ---- restricción -> bit (ec. 4), producto de todos menos el propio
        th = torch.tanh(msg_v / 2)
        log_abs = torch.log(th.abs().clamp_min(tiny))
        neg = (th < 0).to(dtype)
        sum_log = llr.new_zeros(B, g.m).index_add(1, g.edge_chk, log_abs)
        sum_neg = llr.new_zeros(B, g.m).index_add(1, g.edge_chk, neg)
        log_excl = sum_log[:, g.edge_chk] - log_abs
        neg_excl = sum_neg[:, g.edge_chk] - neg
        sign = 1.0 - 2.0 * torch.remainder(neg_excl, 2)
        prod = (sign * torch.exp(log_excl)).clamp(-1 + eps, 1 - eps)
        msg_c = 2 * torch.atanh(prod)

        # ---- creencia
        outputs.append(llr + llr.new_zeros(B, g.n).index_add(1, g.edge_var, msg_c))
    return outputs


class BPDecoder:
    """BP con T iteraciones fijas sobre una H dada (interfaz como ExactDecoder).
    Sin pesos es BP clásico; con w_ch (T, n) y w_edge (T, P) es BP neuronal ya entrenado."""

    def __init__(self, H, T=5, chunk=4096, w_ch=None, w_edge=None):
        self.H = np.asarray(H, dtype=np.uint8)
        self.graph = TannerGraph(self.H)
        self.T = T
        self.chunk = chunk
        to64 = lambda w: None if w is None else torch.as_tensor(w, dtype=torch.float64)
        self.w_ch, self.w_edge = to64(w_ch), to64(w_edge)

    @torch.no_grad()
    def decode(self, llr, keep_all_iterations=False):
        """Devuelve c_hat, llr_post, p1 y:
        valid       la decisión final cumple todas las restricciones (H ĉ = 0),
        first_valid primera iteración (1..T) en que la decisión fue palabra código, 0 si nunca.
        Con keep_all_iterations=True agrega llr_iters (T, B, n)."""
        parts = []
        for s in range(0, len(llr), self.chunk):
            L = torch.as_tensor(llr[s : s + self.chunk], dtype=torch.float64)
            its = bp_iterations(L, self.graph, self.T, self.w_ch, self.w_edge)
            parts.append(torch.stack(its).numpy())
        iters = np.concatenate(parts, axis=1)                     # (T, B, n)
        decisions = (iters < 0).astype(np.int64)
        valid_t = ~(((decisions @ self.H.T.astype(np.int64)) % 2).any(axis=2))   # (T, B)
        first_valid = np.where(valid_t.any(axis=0), valid_t.argmax(axis=0) + 1, 0)
        llr_post = iters[-1]
        out = {
            "c_hat": decisions[-1].astype(np.uint8),
            "llr_post": llr_post,
            "p1": 1.0 / (1.0 + np.exp(np.clip(llr_post, -700, 700))),
            "valid": valid_t[-1],
            "first_valid": first_valid,
        }
        if keep_all_iterations:
            out["llr_iters"] = iters
        return out
