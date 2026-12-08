"""Simulación Monte Carlo de BER/BLER con parada por errores o por máximo de bloques.

Reglas (decisión 4 del README, retroalimentación de la propuesta):
- Todos los decodificadores ven las MISMAS realizaciones de ruido en cada lote (números
  aleatorios comunes), así las diferencias entre métodos no se deben al azar del canal.
- Cada decodificador deja de simular un punto de Eb/N0 cuando llega a `min_block_errors`
  errores de bloque o a su `max_blocks`, lo que ocurra primero. Se guarda cuál de las dos
  condiciones lo detuvo.
- BER y BLER se miden sobre los k bits de información (G sistemática: c[:, :k]).
  Un "error de bloque" es que al menos uno de esos k bits esté mal.
- Si un punto termina sin errores, la BLER se reporta como cota superior 3/N
  ("regla de tres": 95 % de confianza).
"""

import time

import numpy as np

from decoding.bp import BPDecoder
from decoding.channel import transmit
from decoding.exact import ExactDecoder
from decoding.hard import SyndromeDecoder


class _Stat:
    def __init__(self, max_blocks):
        self.max_blocks = max_blocks
        self.blocks = self.bit_err = self.blk_err = 0
        self.seconds = 0.0
        self.extra = {}

    def update(self, c_hat_info, m, seconds):
        wrong = c_hat_info != m
        self.blocks += len(m)
        self.bit_err += int(wrong.sum())
        self.blk_err += int(wrong.any(axis=1).sum())
        self.seconds += seconds

    def add(self, key, value):
        self.extra[key] = self.extra.get(key, 0.0) + float(value)

    def to_dict(self, k, min_block_errors):
        d = {
            "blocks": self.blocks,
            "bit_errors": self.bit_err,
            "block_errors": self.blk_err,
            "ber": self.bit_err / (self.blocks * k),
            "bler": self.blk_err / self.blocks,
            "stopped_by": "errors" if self.blk_err >= min_block_errors else "max_blocks",
            "bler_upper_95": 3.0 / self.blocks if self.blk_err == 0 else None,
            "ms_per_block": 1e3 * self.seconds / self.blocks,
        }
        d.update(self.extra)
        return d


def build_decoders(code, bp_T=(5, 20)):
    """Devuelve {grupo: (decodificador, [nombres de salida])}."""
    dec = {
        "dura": SyndromeDecoder(code.H["sistematica"]),
        "exacto": ExactDecoder(code.G),
    }
    for v, H in code.H.items():
        for T in bp_T:
            dec[f"BP-{v}-T{T}"] = BPDecoder(H, T=T)
    return dec


def run_point(code, ebn0_db, decoders, max_blocks, batch, rng, min_block_errors=100):
    """Simula un punto de Eb/N0.

    decoders: {nombre: objeto con decode(llr) -> dict con "c_hat"}. El nombre "exacto" es
      especial: produce dos salidas, "MAP-bit" y "ML", y sus p(c_i=1|y) sirven de
      referencia para el error de probabilidades de los demás (si están en el mismo lote).
      "c_hat" puede tener n columnas o solo las k de información (MLP).
    max_blocks: {nombre: máximo}; los nombres que no aparecen usan max_blocks["BP"].
    """
    k = code.k
    limit = lambda g: max_blocks.get(g, max_blocks["BP"])
    stats = {}
    for g in decoders:
        if g == "exacto":
            stats["MAP-bit"] = _Stat(limit("exacto"))
            stats["ML"] = _Stat(limit("exacto"))
        else:
            stats[g] = _Stat(limit(g))

    def active(name):
        s = stats[name]
        return s.blk_err < min_block_errors and s.blocks < s.max_blocks

    while True:
        groups = [g for g in decoders
                  if (g == "exacto" and (active("MAP-bit") or active("ML")))
                  or (g != "exacto" and active(g))]
        if not groups:
            break
        t = transmit(code, batch, ebn0_db, rng)
        m = t["m"]
        p1_map = None
        if "exacto" in groups:
            t0 = time.perf_counter()
            out = decoders["exacto"].decode(t["llr"])
            dt = time.perf_counter() - t0
            stats["MAP-bit"].update(out["c_hat"][:, :k], m, dt)
            stats["ML"].update(out["c_ml"][:, :k], m, dt)
            p1_map = out["p1"]
        for g in groups:
            if g == "exacto":
                continue
            t0 = time.perf_counter()
            out = decoders[g].decode(t["llr"])
            dt = time.perf_counter() - t0
            stats[g].update(out["c_hat"][:, :k], m, dt)
            if "valid" in out:                       # decodificadores tipo BP
                stats[g].add("valid_count", out["valid"].sum())
                stats[g].add("first_valid_sum", out["first_valid"][out["valid"]].sum())
            if "p1" in out and out["p1"].shape[1] == code.n:
                if p1_map is not None:
                    # Error absoluto de p(c_i = 1 | y) frente a MAP, sobre los n bits.
                    stats[g].add("abs_err_p_sum", np.abs(out["p1"] - p1_map).sum())
                    stats[g].add("abs_err_p_count", p1_map.size)

    res = {}
    for name, s in stats.items():
        d = s.to_dict(k, min_block_errors)
        if "valid_count" in d:
            vc = d.pop("valid_count")
            d["valid_rate"] = vc / d["blocks"]
            d["mean_first_valid"] = d.pop("first_valid_sum") / vc if vc else None
        if "abs_err_p_count" in d:
            d["mae_p_vs_map"] = d.pop("abs_err_p_sum") / d.pop("abs_err_p_count")
        res[name] = d
    return res


def snr_at_bler(ebn0_db, bler, target=1e-3):
    """Eb/N0 en que la curva cruza `target`, interpolando log10(BLER) linealmente.
    None si la curva no llega a `target` en el rango simulado."""
    x = np.asarray(ebn0_db, dtype=float)
    y = np.log10(np.maximum(np.asarray(bler, dtype=float), 1e-12))
    lt = np.log10(target)
    for j in range(len(x) - 1):
        if y[j] >= lt >= y[j + 1] and y[j] != y[j + 1]:
            return float(x[j] + (lt - y[j]) * (x[j + 1] - x[j]) / (y[j + 1] - y[j]))
    return None
