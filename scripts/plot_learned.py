"""Figuras y tablas de las preguntas 2 y 3.

Uso:  python scripts/plot_learned.py

Lee results/sim_<code>.json (MAP), results/learned_<code>.json (BP T=5, BP neuronal, MLP)
y results/generalization.json. Genera en results/:
  fig_q2_nbp_<code>.png     BER: BP (T=5) vs BP neuronal por H, MAP y MLP-full
  fig_q2_robustez.png       BER de BP neuronal / BER de MAP según el Eb/N0 de entrenamiento
  fig_q3_generalizacion.png BER en mensajes vistos vs no vistos: MLP-half vs BP neuronal
  tabla_q2q3.md             brecha cerrada por BP neuronal, parámetros, costo, generalización
"""

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.patches

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from decoding.codes import CODES, get_code  # noqa: E402
from decoding.channel import ber_systematic_hard  # noqa: E402
from decoding.sim import snr_at_bler  # noqa: E402
from plot_sim import H_STYLE, RES, gap_text  # noqa: E402  (mismo estilo y colores por H)

MLP_COLOR = "#ee7fac"      # slot 5 de la paleta categórica: entidad nueva, no reutiliza un color de H
ROBUST = {"BP-sistematica-T5": ("#8a8a8a", "x", "BP clásico (T=5)"),
          "NBP-sistematica-mix": ("#257de0", "o", "BP neuronal, entrenado 1–6 dB"),
          "NBP-sistematica-1dB": ("#f47230", "s", "BP neuronal, entrenado a 1 dB"),
          "NBP-sistematica-6dB": ("#00b894", "D", "BP neuronal, entrenado a 6 dB")}


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def curve(data, name, metric="ber"):
    x, y = [], []
    for p in data["points"]:
        d = p["decoders"].get(name)
        if d and d["bit_errors"] > 0:
            x.append(p["ebn0_db"])
            y.append(d[metric])
    return np.array(x), np.array(y)


def map_ber(sim, db):
    for p in sim["points"]:
        if abs(p["ebn0_db"] - db) < 1e-9:
            return p["decoders"]["MAP-bit"]["ber"]
    return None


def fig_nbp(key, sim, lrn):
    code = get_code(key)
    fig, ax = plt.subplots(figsize=(8.6, 4.4), constrained_layout=True)
    for v in code.H:
        c, mk, lab = H_STYLE[v]
        x, y = curve(lrn, f"BP-{v}-T5")
        ax.plot(x, y, ":", color=c, lw=1.5, marker=mk, ms=6, mfc="white", label=f"BP {lab} (T=5)")
        x, y = curve(lrn, f"NBP-{v}-mix")
        ax.plot(x, y, "-", color=c, lw=2, marker=mk, ms=8, mec="white", label=f"BP neuronal {lab}")
    x, y = curve(lrn, "MLP-full")
    ax.plot(x, y, "-", color=MLP_COLOR, lw=2, marker="P", ms=9, mec="white", label="MLP 128-64-32")
    x, y = curve(lrn, "MLP-full-grande")
    if len(x):
        ax.plot(x, y, "--", color=MLP_COLOR, lw=2, marker="P", ms=9, mfc="white",
                label="MLP 512-256-128")
    xs = np.array([p["ebn0_db"] for p in lrn["points"]])
    ax.plot(xs, ber_systematic_hard(xs, code.rate), "--", color="#b0b0b0", lw=1.5,
            label="copiar bits sistemáticos (sin decodificar)")
    x, y = curve(sim, "MAP-bit")
    ax.plot(x, y, "-", color="#111111", lw=2, marker="*", ms=10, label="MAP por bit (exacto)")
    ax.set_yscale("log")
    ax.set_xlabel("$E_b/N_0$ (dB)")
    ax.set_ylabel("BER (bits de información)")
    ax.set_title(f"{code.name}: BP vs BP neuronal (T=5) vs MLP", loc="left")
    ax.grid(True)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside right center", fontsize=9)
    out = RES / f"fig_q2_nbp_{key}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_robustness(sims, lrns):
    keys = [k for k in CODES if k in lrns]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.9),
                             constrained_layout=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, keys):
        for name, (c, mk, lab) in ROBUST.items():
            xs, rs = [], []
            for p in lrns[key]["points"]:
                d = p["decoders"].get(name)
                mb = map_ber(sims[key], p["ebn0_db"])
                if d and mb and d["bit_errors"] > 0:
                    xs.append(p["ebn0_db"])
                    rs.append(d["ber"] / mb)
            ax.plot(xs, rs, "-", color=c, marker=mk, ms=7, lw=2,
                    mec=c if mk == "x" else "white", label=lab)
        ax.axhline(1, color="#111111", lw=1, ls="--")
        ax.set_yscale("log")     # BCH llega a miles; en escala lineal Hamming no se ve
        ax.axvspan(1, 6, color="#f2f2f2", zorder=0)
        ax.set_title(get_code(key).name, loc="left")
        ax.set_xlabel("$E_b/N_0$ de prueba (dB)")
        ax.grid(True)
    axes[0].set_ylabel("BER / BER de MAP  (H sistemática)")
    h, l = axes[0].get_legend_handles_labels()
    h.append(matplotlib.patches.Patch(color="#f2f2f2"))
    l.append("rango de entrenamiento del modelo 1–6 dB")
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=9)
    out = RES / "fig_q2_robustez.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_generalization(gen):
    keys = [k for k in CODES if k in gen["codes"]]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.9), constrained_layout=True)
    axes = np.atleast_1d(axes)
    series = [("MLP-half", MLP_COLOR, "P", "MLP entrenado con la mitad"),
              ("NBP-sistematica-mix", "#257de0", "o", "BP neuronal (solo palabra cero)")]
    for ax, key in zip(axes, keys):
        rows = gen["codes"][key]["rows"]
        x = [r["ebn0_db"] for r in rows]
        for name, c, mk, lab in series:
            ax.plot(x, [max(r[f"{name}/vistos"], 1e-7) for r in rows], "-", color=c, marker=mk,
                    ms=8, lw=2, mec="white", label=f"{lab}: vistos")
            ax.plot(x, [max(r[f"{name}/no_vistos"], 1e-7) for r in rows], "--", color=c,
                    marker=mk, ms=8, lw=2, mfc="white", label=f"{lab}: no vistos")
        ax.plot(x, ber_systematic_hard(np.array(x), get_code(key).rate), "--", color="#b0b0b0",
                lw=1.5, label="copiar bits sistemáticos (sin decodificar)")
        ax.set_yscale("log")
        ax.set_title(f"{gen['codes'][key]['name']}  ({gen['codes'][key]['n_seen']} mensajes vistos)",
                     loc="left", fontsize=10)
        ax.set_xlabel("$E_b/N_0$ (dB)")
        ax.grid(True)
    axes[0].set_ylabel("BER (bits de información)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, fontsize=9)
    out = RES / "fig_q3_generalizacion.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def tables(sims, lrns, gen):
    L = ["# Preguntas 2 y 3", "",
         "## BP neuronal frente a BP y MAP (T = 5, entrenado con Eb/N0 en [1, 6] dB)", "",
         "Brecha cerrada = (BER_BP − BER_NBP) / (BER_BP − BER_MAP), al Eb/N0 indicado.",
         "100 % = BP neuronal alcanza a MAP; 0 % = no mejora a BP; negativo = empeora.", "",
         "| Código | H | Parámetros NBP | BER/MAP de BP (T=5) @3 dB | BER/MAP del método @3 dB | Brecha cerrada @3 dB "
         "| Brecha cerrada @5 dB | MAE p BP | MAE p NBP | ms/bloque NBP |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for key in CODES:
        if key not in lrns:
            continue
        code = get_code(key)
        for v in code.H:
            nb = f"NBP-{v}-mix"
            z = np.load(ROOT / "results" / "models" / f"nbp_{key}_{v}_mix.npz")
            params = json.loads(str(z["config"]))["params"]
            cells = []
            for db in (3.0, 5.0):
                p = next(p for p in lrns[key]["points"] if p["ebn0_db"] == db)
                b, nn, m = p["decoders"][f"BP-{v}-T5"]["ber"], p["decoders"][nb]["ber"], map_ber(sims[key], db)
                cells.append((b / m, nn / m, (b - nn) / (b - m) if b > m else float("nan")))
            mae = lambda n: np.mean([p["decoders"][n]["mae_p_vs_map"] for p in lrns[key]["points"]
                                     if "mae_p_vs_map" in p["decoders"][n]])
            ms = np.mean([p["decoders"][nb]["ms_per_block"] for p in lrns[key]["points"]])
            L.append(f"| {code.name} | {H_STYLE[v][2]} | {params} | ×{cells[0][0]:.2f} | ×{cells[0][1]:.2f} | "
                     f"{100 * cells[0][2]:.0f} % | {100 * cells[1][2]:.0f} % | {mae(f'BP-{v}-T5'):.3f} | "
                     f"{mae(nb):.3f} | {ms:.3f} |")
        p3 = next(p for p in lrns[key]["points"] if p["ebn0_db"] == 3.0)
        triv = float(ber_systematic_hard(3.0, code.rate)) / map_ber(sims[key], 3.0)
        L.append(f"| {code.name} | copiar bits sistemáticos | 0 | – | ×{triv:.2f} | – | – | – | – | – |")
        for tag in ("full", "full-grande"):
            name = f"MLP-{tag}"
            if name not in p3["decoders"]:
                continue
            ck = torch.load(ROOT / "results" / "models" / f"mlp_{key}_{tag}.pt", weights_only=False)
            L.append(f"| {code.name} | {name} (sin H) | {ck['config']['params']} | – | "
                     f"×{p3['decoders'][name]['ber'] / map_ber(sims[key], 3.0):.2f} | – | – | – | – | "
                     f"{np.mean([p['decoders'][name]['ms_per_block'] for p in lrns[key]['points']]):.3f} |")
    L += ["", "## Brecha frente a ML en dB (T = 5)", "",
          "Eb/N0 del método − Eb/N0 de ML para llegar a la misma BLER. “> d” = no llega a esa BLER",
          "en el rango simulado (cota inferior).", "",
          "| Código | H | BP a 1e-2 | BP neuronal a 1e-2 | BP a 1e-3 | BP neuronal a 1e-3 |",
          "|---|---|---|---|---|---|"]
    for key in lrns:
        bler = lambda data, name: [p["decoders"][name]["bler"] for p in data["points"]]
        x_ml = [p["ebn0_db"] for p in sims[key]["points"]]
        x = [p["ebn0_db"] for p in lrns[key]["points"]]
        for v in get_code(key).H:
            cells = []
            for target in (1e-2, 1e-3):
                ml = snr_at_bler(x_ml, bler(sims[key], "ML"), target)
                for name in (f"BP-{v}-T5", f"NBP-{v}-mix"):
                    cells.append(gap_text(snr_at_bler(x, bler(lrns[key], name), target), ml, x[-1]))
            L.append(f"| {get_code(key).name} | {H_STYLE[v][2]} | " + " | ".join(cells) + " |")
    if gen:
        L += ["", "## Generalización a mensajes no vistos (pregunta 3)", "",
              "BER en mensajes no vistos / BER en mensajes vistos (1 = generaliza perfecto).", "",
              "| Código | k | Mensajes vistos | Eb/N0 | MLP-half vistos | MLP-half no vistos | Razón MLP "
              "| NBP vistos | NBP no vistos | Razón NBP |", "|---|---|---|---|---|---|---|---|---|---|"]
        for key, g in gen["codes"].items():
            for r in g["rows"]:
                if r["ebn0_db"] not in (2.0, 4.0):
                    continue
                a, b = r["MLP-half/vistos"], r["MLP-half/no_vistos"]
                c, d = r["NBP-sistematica-mix/vistos"], r["NBP-sistematica-mix/no_vistos"]
                L.append(f"| {g['name']} | {g['k']} | {g['n_seen']} | {r['ebn0_db']:.0f} dB | {a:.2e} | {b:.2e} | "
                         f"×{b / a if a else float('nan'):.2f} | {c:.2e} | {d:.2e} | ×{d / c if c else float('nan'):.2f} |")
    (RES / "tabla_q2q3.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return RES / "tabla_q2q3.md"


def main():
    sims = {k: d for k in CODES if (d := load(f"sim_{k}.json"))}
    lrns = {k: d for k in CODES if (d := load(f"learned_{k}.json")) and k in sims}
    gen = load("generalization.json")
    for key in lrns:
        print(fig_nbp(key, sims[key], lrns[key]))
    if lrns:
        print(fig_robustness(sims, lrns))
    if gen:
        print(fig_generalization(gen))
    print(tables(sims, lrns, gen))


if __name__ == "__main__":
    main()
