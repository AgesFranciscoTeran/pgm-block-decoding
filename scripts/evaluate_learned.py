"""Evalúa los decodificadores entrenados (BP neuronal y, si existe, MLP) frente a BP clásico.

Uso:
    python scripts/evaluate_learned.py --code hamming74

Mismo rango de Eb/N0, misma regla de parada y mismos máximos de bloques que
scripts/simulate.py (pero semillas distintas). En cada lote todos los decodificadores
ven el mismo ruido:
- BP-<H>-T5           BP clásico, T=5 (el punto de partida del BP neuronal)
- NBP-<H>-<snr>       BP neuronal, T=5, pesos de results/models/
- MLP-*               (paso 8) si hay modelos MLP en results/models/
- exacto              solo hasta 20 000 bloques por punto: referencia para el error de
                      probabilidades (MAE p). Las curvas de MAP/ML salen de sim_<code>.json.
Las palabras enviadas son aleatorias: para el BP neuronal (entrenado con la palabra cero)
son palabras no vistas.

Salida: results/learned_<code>.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from decoding.bp import BPDecoder  # noqa: E402
from decoding.codes import CODES, get_code  # noqa: E402
from decoding.exact import ExactDecoder  # noqa: E402
from decoding.sim import run_point  # noqa: E402
from simulate import CONFIG  # noqa: E402

SEED = 4040
EXACT_MAX_BLOCKS = 20_000


def load_learned(code_key, code):
    decoders = {}
    for p in sorted((ROOT / "results" / "models").glob(f"nbp_{code_key}_*.npz")):
        z = np.load(p)
        cfg = json.loads(str(z["config"]))
        decoders[f"NBP-{cfg['H']}-{cfg['snr']}"] = BPDecoder(
            code.H[cfg["H"]], T=cfg["T"], w_ch=z["w_ch"], w_edge=z["w_edge"])
    try:
        from decoding.mlp import load_mlp_decoders   # paso 8
        decoders.update(load_mlp_decoders(code_key, code))
    except ImportError:
        pass
    return decoders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", choices=CODES, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    code = get_code(args.code)
    cfg = CONFIG[args.code]
    decoders = {"exacto": ExactDecoder(code.G)}
    decoders.update({f"BP-{v}-T5": BPDecoder(H, T=5) for v, H in code.H.items()})
    decoders.update(load_learned(args.code, code))
    max_blocks = {"exacto": EXACT_MAX_BLOCKS, "BP": cfg["max_blocks"]["BP"]}

    out_path = ROOT / "results" / f"learned_{args.code}.json"
    result = {"code": code.name, "n": code.n, "k": code.k, "seed": SEED,
              "max_blocks": max_blocks, "batch": cfg["batch"], "points": []}
    for j, db in enumerate(cfg["ebn0"]):
        rng = np.random.default_rng([SEED, CODES.index(args.code), j])
        t0 = time.time()
        res = run_point(code, float(db), decoders, max_blocks, cfg["batch"], rng)
        result["points"].append({"ebn0_db": float(db), "decoders": res})
        out_path.write_text(json.dumps(result, indent=1))
        line = "  ".join(f"{n}={r['ber']:.1e}" for n, r in res.items()
                         if n.startswith(("BP-sist", "NBP-sist")))
        print(f"{code.name} {db:.1f} dB ({time.time() - t0:.0f}s)  BER: {line}", flush=True)


if __name__ == "__main__":
    main()
