"""Entrena los modelos de BP neuronal (paso 7).

Uso:
    python scripts/train_nbp.py                  # todos los modelos
    python scripts/train_nbp.py --code hamming74 # solo un código

Modelos (todos con T = 5 iteraciones, palabra cero, Adam lr = 0.01, 3000 pasos de 500 bloques):
- "mix":  Eb/N0 sorteado uniforme en [1, 6] dB por bloque, uno por cada H del código.
          Es el modelo principal (como Nachmani et al., 2016).
- "1dB" y "6dB": entrenados a un solo Eb/N0, solo con la H sistemática. Sirven para la
          pregunta 2: robustez cuando el ruido de prueba difiere del de entrenamiento.

Se entrena solo con la palabra cero: por la simetría de BP (ver decoding/neural_bp.py)
el desempeño no depende de la palabra enviada. La evaluación usa palabras aleatorias,
así que TODAS las palabras de la evaluación (salvo la cero) son no vistas.

Salida: results/models/nbp_<code>_<H>_<snr>.npz con w_ch, w_edge, historial y configuración.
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

from decoding.codes import CODES, get_code  # noqa: E402
from decoding.neural_bp import NeuralBP, train  # noqa: E402

T = 5
STEPS = 3000
BATCH = 500
LR = 1e-2
SEED = 2026
SNR_SETTINGS = {"mix": (1.0, 6.0), "1dB": 1.0, "6dB": 6.0}


def model_list(code_key):
    code = get_code(code_key)
    jobs = [(v, "mix") for v in code.H]
    jobs += [("sistematica", "1dB"), ("sistematica", "6dB")]
    return jobs


def model_path(code_key, variant, snr_tag):
    return ROOT / "results" / "models" / f"nbp_{code_key}_{variant}_{snr_tag}.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", choices=CODES)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=STEPS)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    (ROOT / "results" / "models").mkdir(parents=True, exist_ok=True)

    for code_key in [args.code] if args.code else CODES:
        code = get_code(code_key)
        for variant, snr_tag in model_list(code_key):
            model = NeuralBP(code.H[variant], T=T)
            t0 = time.time()
            seed = SEED + CODES.index(code_key)
            hist = train(model, code, steps=args.steps, batch=BATCH,
                         ebn0_db=SNR_SETTINGS[snr_tag], seed=seed, lr=LR)
            w_ch, w_edge = model.weights()
            cfg = dict(code=code_key, H=variant, snr=snr_tag, T=T, steps=args.steps,
                       batch=BATCH, lr=LR, seed=seed, params=model.num_params(),
                       train_seconds=time.time() - t0)
            np.savez(model_path(code_key, variant, snr_tag), w_ch=w_ch, w_edge=w_edge,
                     history=np.array(hist), config=json.dumps(cfg))
            print(f"{code.name:15s} {variant:14s} {snr_tag:4s} params={cfg['params']:5d} "
                  f"pérdida {hist[0][1]:.4f} -> {hist[-1][1]:.4f} ({cfg['train_seconds']:.0f}s)",
                  flush=True)


if __name__ == "__main__":
    main()
