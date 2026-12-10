"""Entrena los receptores MLP (paso 8).

Uso:
    python scripts/train_mlp.py                   # todos
    python scripts/train_mlp.py --code hamming74

Por código, dos modelos (128-64-32, ReLU; Adam lr = 1e-3; 20 000 pasos de 1000 bloques;
Eb/N0 uniforme en [1, 6] dB, igual que el BP neuronal principal):
- "full": mensajes de los 2^k posibles.
- "half": solo la mitad de los mensajes (decoding.mlp.message_split con semilla fija),
          para medir generalización a palabras no vistas.
Con --big, en lugar de los anteriores, entrena "full-grande" (512-256-128, 12-15 veces más
parámetros) con todos los mensajes: comprueba si el estancamiento del MLP en
Hamming(15,11) y BCH(31,16) se debe al tamaño de la red.

Salida: results/models/mlp_<code>_<tag>.pt (pesos y configuración).
"""

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decoding.codes import CODES, get_code  # noqa: E402
from decoding.mlp import HIDDEN, MLP, message_split, model_path, save, train  # noqa: E402

STEPS = 20_000
BATCH = 1000
LR = 1e-3
SNR = (1.0, 6.0)
SEED = 7070
BIG = (512, 256, 128)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", choices=CODES)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--big", action="store_true", help="entrena solo MLP full-grande")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    (ROOT / "results" / "models").mkdir(parents=True, exist_ok=True)

    for code_key in [args.code] if args.code else CODES:
        code = get_code(code_key)
        seed = SEED + CODES.index(code_key)
        seen, _ = message_split(code.k, seed)
        jobs = ([("full-grande", None, BIG)] if args.big
                else [("full", None, HIDDEN), ("half", seen, HIDDEN)])
        for tag, pool, hidden in jobs:
            torch.manual_seed(seed)      # antes de crear la red: fija los pesos iniciales
            model = MLP(code.n, code.k, hidden)
            t0 = time.time()
            hist = train(model, code, args.steps, BATCH, SNR, seed, lr=LR, msg_pool=pool)
            cfg = dict(code=code_key, tag=tag, n=code.n, k=code.k, hidden=list(hidden),
                       steps=args.steps, batch=BATCH, lr=LR, snr=list(SNR), seed=seed,
                       split_seed=seed, params=model.num_params(),
                       train_seconds=time.time() - t0, history=hist)
            save(model, model_path(code_key, tag), cfg)
            print(f"{code.name:15s} MLP-{tag:11s} params={cfg['params']:6d} "
                  f"pérdida {hist[0][1]:.4f} -> {hist[-1][1]:.4f} ({cfg['train_seconds']:.0f}s)",
                  flush=True)


if __name__ == "__main__":
    main()
