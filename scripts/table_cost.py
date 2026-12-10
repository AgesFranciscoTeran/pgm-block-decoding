"""Tabla de costo por palabra: parámetros, iteraciones, operaciones y tiempo medido.

Uso:  python scripts/table_cost.py

Las operaciones salen de decoding/complexity.py; los tiempos, de las simulaciones guardadas
en results/sim_<code>.json y results/learned_<code>.json. Genera results/tabla_costo.md.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from decoding.codes import CODES, get_code  # noqa: E402
from decoding.complexity import bp_ops, exact_ops, mlp_ops  # noqa: E402
from decoding.mlp import load, model_path  # noqa: E402
from plot_learned import load as load_results  # noqa: E402
from plot_sim import H_STYLE, RES  # noqa: E402


def mean_ms(data, name):
    return np.mean([p["decoders"][name]["ms_per_block"] for p in data["points"]])


def row(code, method, params, iters, ops, ms):
    arithmetic, nonlinear = (f"{x:,}".replace(",", " ") for x in ops)
    return f"| {code.name} | {method} | {params} | {iters} | {arithmetic} | {nonlinear} | {ms:.3f} |"


def main():
    lines = [
        "# Costo por palabra", "",
        "Operaciones aritméticas = sumas y multiplicaciones; no lineales = exp, log, tanh y atanh.",
        "El conteo está explicado en `decoding/complexity.py`. Los ms por bloque son el promedio en",
        "CPU durante las simulaciones; dependen de la máquina y del tamaño de lote.", "",
        "| Código | Método | Parámetros | Iteraciones | Op. aritméticas | Op. no lineales | ms/bloque |",
        "|---|---|---|---|---|---|---|",
    ]
    for key in CODES:
        code = get_code(key)
        sim, learned = load_results(f"sim_{key}.json"), load_results(f"learned_{key}.json")
        lines.append(row(code, "MAP / ML (enumeración)", 0, "–", exact_ops(code.n, code.k),
                         mean_ms(sim, "MAP-bit")))
        for v, H in code.H.items():
            lab = H_STYLE[v][2]
            for T in (5, 20):
                lines.append(row(code, f"BP {lab}", 0, T, bp_ops(H, T), mean_ms(sim, f"BP-{v}-T{T}")))
            z = np.load(RES / "models" / f"nbp_{key}_{v}_mix.npz")
            T = z["w_ch"].shape[0]
            lines.append(row(code, f"BP neuronal {lab}", z["w_ch"].size + z["w_edge"].size, T,
                             bp_ops(H, T, weighted=True), mean_ms(learned, f"NBP-{v}-mix")))
        for tag in ("full", "full-grande"):
            if not model_path(key, tag).exists():
                continue
            _, cfg = load(model_path(key, tag))
            lines.append(row(code, "MLP " + "-".join(map(str, cfg["hidden"])), cfg["params"], "–",
                             mlp_ops(code.n, code.k, cfg["hidden"]), mean_ms(learned, f"MLP-{tag}")))
    out = RES / "tabla_costo.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
