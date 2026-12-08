"""Curvas BER/BLER vs Eb/N0 de: decisión dura, MAP por bit, ML por bloque y BP (cada H, T=5 y 20).

Uso:
    python scripts/simulate.py --code hamming74
    python scripts/simulate.py --code bch3116
    python scripts/simulate.py --code hamming74 --quick      # prueba rápida

Guarda results/sim_<code>.json, actualizado después de cada punto (si se interrumpe,
los puntos ya terminados quedan guardados).

Configuración por código (retroalimentación: máximo de bloques y rango de dB por código).
Los máximos salen del costo medido de MAP: ~0.001 ms/bloque en Hamming(7,4),
~0.05 ms en Hamming(15,11) y ~1.3 ms en BCH(31,16).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decoding.codes import CODES, get_code  # noqa: E402
from decoding.channel import ber_bpsk_uncoded  # noqa: E402
from decoding.sim import build_decoders, run_point  # noqa: E402

CONFIG = {
    "hamming74": dict(ebn0=np.arange(0, 8.5, 1.0), batch=50_000,
                      max_blocks={"dura": 5_000_000, "exacto": 5_000_000, "BP": 5_000_000}),
    "hamming1511": dict(ebn0=np.arange(0, 8.5, 1.0), batch=20_000,
                        max_blocks={"dura": 2_000_000, "exacto": 2_000_000, "BP": 2_000_000}),
    # BCH: a 6-8 dB la BLER de MAP es tan baja que no se juntan 100 errores con
    # enumeración de 2^16 palabras. Rango 0-6 dB y máximo de 200 000 bloques para MAP
    # (~4.5 min por punto); BP y decisión dura son baratos y llegan a 1 000 000.
    "bch3116": dict(ebn0=np.arange(0, 6.5, 1.0), batch=5_000,
                    max_blocks={"dura": 1_000_000, "exacto": 200_000, "BP": 1_000_000}),
}

SEED = 2026


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", choices=CODES, required=True)
    ap.add_argument("--quick", action="store_true", help="pocos bloques, para probar")
    args = ap.parse_args()

    code = get_code(args.code)
    cfg = CONFIG[args.code]
    max_blocks = dict(cfg["max_blocks"])
    min_err = 100
    if args.quick:
        max_blocks = {k: 2 * cfg["batch"] for k in max_blocks}
        min_err = 20
    decoders = build_decoders(code)
    out_path = Path(__file__).resolve().parents[1] / "results" / f"sim_{args.code}{'_quick' if args.quick else ''}.json"
    result = {
        "code": code.name, "n": code.n, "k": code.k, "rate": code.rate,
        "seed": SEED, "min_block_errors": min_err, "max_blocks": max_blocks,
        "batch": cfg["batch"], "points": [],
    }
    for j, db in enumerate(cfg["ebn0"]):
        # Una semilla por punto: cada punto es reproducible por sí solo.
        rng = np.random.default_rng([SEED, CODES.index(args.code), j])
        t0 = time.time()
        res = run_point(code, float(db), decoders, max_blocks, cfg["batch"], rng, min_err)
        result["points"].append({"ebn0_db": float(db),
                                 "uncoded_ber_theory": float(ber_bpsk_uncoded(db)),
                                 "decoders": res})
        out_path.write_text(json.dumps(result, indent=1))
        line = "  ".join(f"{n}={r['bler']:.1e}" for n, r in res.items()
                         if n in ("dura", "ML") or n.endswith("T20"))
        print(f"{code.name} {db:.1f} dB ({time.time() - t0:.0f}s)  BLER: {line}", flush=True)


if __name__ == "__main__":
    main()
