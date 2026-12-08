"""Pregunta 3: generalización a palabras no vistas (MLP-half frente a BP neuronal).

Uso:
    python scripts/eval_generalization.py

Para cada código y cada Eb/N0 en {1, 2, 3, 4, 5} dB se simulan N bloques con mensajes
VISTOS (la mitad usada para entrenar MLP-half) y N con mensajes NO VISTOS (la otra mitad).
Los mismos bloques se decodifican con MLP-half, MLP-full y el BP neuronal principal de la
H sistemática (entrenado solo con la palabra cero). BER sobre los k bits de información.

Salida: results/generalization.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decoding.bp import BPDecoder  # noqa: E402
from decoding.channel import bpsk, channel_llr, ebn0_to_sigma2  # noqa: E402
from decoding.codes import CODES, get_code  # noqa: E402
from decoding.mlp import MLPDecoder, int_to_bits, load, message_split, model_path  # noqa: E402

EBN0 = [1.0, 2.0, 3.0, 4.0, 5.0]
N = 200_000
SEED = 9090


def main():
    torch.set_num_threads(4)
    out = {"N_per_split": N, "seed": SEED, "codes": {}}
    for ci, key in enumerate(CODES):
        code = get_code(key)
        mlp_half, cfg = load(model_path(key, "half"))
        mlp_full, _ = load(model_path(key, "full"))
        seen, unseen = message_split(code.k, cfg["split_seed"])
        z = np.load(ROOT / "results" / "models" / f"nbp_{key}_sistematica_mix.npz")
        decs = {"MLP-half": MLPDecoder(mlp_half), "MLP-full": MLPDecoder(mlp_full),
                "NBP-sistematica-mix": BPDecoder(code.H["sistematica"], T=5,
                                                 w_ch=z["w_ch"], w_edge=z["w_edge"])}
        rows = []
        for j, db in enumerate(EBN0):
            rng = np.random.default_rng([SEED, ci, j])
            sigma2 = ebn0_to_sigma2(db, code.rate)
            row = {"ebn0_db": db}
            for split, pool in [("vistos", seen), ("no_vistos", unseen)]:
                m = int_to_bits(rng.choice(pool, size=N), code.k)
                c = ((m.astype(np.int64) @ code.G.astype(np.int64)) % 2).astype(np.uint8)
                y = bpsk(c) + np.sqrt(sigma2) * rng.standard_normal(c.shape)
                llr = channel_llr(y, sigma2)
                for name, d in decs.items():
                    ber = float((d.decode(llr)["c_hat"][:, : code.k] != m).mean())
                    row[f"{name}/{split}"] = ber
            rows.append(row)
            print(code.name, db, {k: f"{v:.2e}" for k, v in row.items() if k != "ebn0_db"},
                  flush=True)
        out["codes"][key] = {"name": code.name, "k": code.k, "n_seen": len(seen),
                             "params": {"MLP": cfg["params"]}, "rows": rows}
        (ROOT / "results" / "generalization.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
