"""Figuras del reporte (formato IEEE), con los mismos datos que plot_sim.py y plot_learned.py.

Uso:  python scripts/plot_report.py

Las figuras de results/ están pensadas para el README; estas tienen el ancho de una columna
(3.5 in) o de dos (7.16 in) y letra de 8 puntos. Genera docs/reporte/figuras/*.png.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from decoding.channel import ber_systematic_hard  # noqa: E402
from decoding.codes import CODES, get_code  # noqa: E402
from decoding.graph import count_4cycles  # noqa: E402
from plot_learned import MLP_COLOR, ROBUST, curve, load, map_ber  # noqa: E402
from plot_sim import H_STYLE, plt, ratio_at  # noqa: E402

OUT = ROOT / "docs" / "reporte" / "figuras"
COL, PAGE = 3.5, 7.16
EBN0 = "$E_b/N_0$ (dB)"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=400)
    plt.close(fig)
    print(OUT / f"{name}.png")


def panels(width, height, n):
    fig, axes = plt.subplots(1, n, figsize=(width, height), constrained_layout=True)
    for ax in np.atleast_1d(axes):
        ax.grid(True)
        ax.set_xlabel(EBN0)
    return fig, axes


def tanner():
    """Grafo de Tanner de Hamming(7,4) con la H sistemática y un ciclo de longitud 4."""
    H = get_code("hamming74").H["sistematica"]
    m, n = H.shape
    a, b = next((a, b) for a in range(m) for b in range(a + 1, m) if (H[a] & H[b]).sum() >= 2)
    i, j = np.nonzero(H[a] & H[b])[0][:2]
    cycle = {(a, i), (a, j), (b, i), (b, j)}
    xc = np.linspace(1, n - 2, m)
    fig, ax = plt.subplots(figsize=(COL, 1.75), constrained_layout=True)
    for r, c in zip(*np.nonzero(H)):
        hot = (r, c) in cycle
        ax.plot([c, xc[r]], [1, 0], color="#d62728" if hot else "#9a9a9a",
                lw=1.8 if hot else 0.8, zorder=2 if hot else 1)
    for c in range(n):
        ax.plot([c, c], [1, 1.55], color="#9a9a9a", lw=0.8, zorder=1)
        ax.text(c, 1.68, f"$L_{c + 1}$", ha="center", va="center", fontsize=8)
        ax.plot(c, 1, "o", ms=15, mfc="white", mec="#333333", zorder=3)
        ax.text(c, 0.99, f"$c_{c + 1}$", ha="center", va="center", fontsize=8, zorder=4)
    for r in range(m):
        ax.plot(xc[r], 0, "s", ms=14, mfc="#e9eef5", mec="#333333", zorder=3)
        ax.text(xc[r], -0.01, f"$f_{r + 1}$", ha="center", va="center", fontsize=8, zorder=4)
    ax.set(xlim=(-0.5, n - 0.5), ylim=(-0.28, 1.85))
    ax.axis("off")
    save(fig, "fig1_tanner")


def bch_curves(sim):
    fig, axes = panels(PAGE, 2.5, 2)
    for ax, metric, ref, lab in [(axes[0], "ber", "MAP-bit", "BER"), (axes[1], "bler", "ML", "BLER")]:
        x, y = curve(sim, "dura", metric)
        ax.plot(x, y, "-", color="#8a8a8a", marker="x", ms=5, lw=1.3, label="decisión dura + síndrome")
        for v in get_code("bch3116").H:
            c, mk, name = H_STYLE[v]
            x, y = curve(sim, f"BP-{v}-T20", metric)
            ax.plot(x, y, "-", color=c, marker=mk, ms=4.5, lw=1.3, label=f"BP, H {name}")
        x, y = curve(sim, ref, metric)
        few = np.array([p["decoders"][ref]["block_errors"] < 100 for p in sim["points"]])
        ax.plot(x, y, "-*", color="#111111", lw=1.3, ms=7, label="exacto (MAP por bit / ML por bloque)")
        ax.plot(x[few], y[few], "*", color="#111111", mfc="white", ms=7)
        ax.set_yscale("log")
        ax.set_ylabel(lab)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3)
    save(fig, "fig2_bch")


def cycles(sim):
    fig, ax = plt.subplots(figsize=(COL, 2.3), constrained_layout=True)
    offset = {"sistematica": (-4, -15), "combinada": (-58, 2), "ciclica": (7, 2), "sobrecompleta": (7, 2)}
    for v, H in get_code("bch3116").H.items():
        c, mk, name = H_STYLE[v]
        for db, fill in [(2.0, "white"), (4.0, c)]:
            ax.plot(count_4cycles(H), ratio_at(sim, f"BP-{v}-T20", "MAP-bit", db), mk, ms=6, color=c, mfc=fill)
        ax.annotate(f"{name} ({H.shape[0]})", (count_4cycles(H), ratio_at(sim, f"BP-{v}-T20", "MAP-bit", 4.0)),
                    textcoords="offset points", xytext=offset[v], fontsize=7)
    ax.plot([], [], "o", color="#777777", mfc="white", ms=5, label="2 dB")
    ax.plot([], [], "o", color="#777777", ms=5, label="4 dB")
    ax.axhline(1, color="#111111", lw=0.8, ls="--")
    ax.set(xlim=(0, 1080), ylim=(0, 33), xlabel="ciclos de longitud 4", ylabel="BER de BP / BER de MAP")
    ax.grid(True)
    ax.legend(loc="upper left")
    save(fig, "fig3_ciclos")


def neural_bp(sim, learned):
    fig, ax = panels(COL, 3.0, 1)
    for v in ("sistematica", "sobrecompleta"):
        c, mk, name = H_STYLE[v]
        ax.plot(*curve(learned, f"BP-{v}-T5"), ":", color=c, marker=mk, ms=4.5, mfc="white", lw=1.2,
                label=f"BP, {name}")
        ax.plot(*curve(learned, f"NBP-{v}-mix"), "-", color=c, marker=mk, ms=4.5, lw=1.3,
                label=f"BP neuronal, {name}")
    ax.plot(*curve(learned, "MLP-full"), "-", color=MLP_COLOR, marker="P", ms=5, lw=1.3, label="MLP 128-64-32")
    ax.plot(*curve(sim, "MAP-bit"), "-", color="#111111", marker="*", ms=6, lw=1.3, label="MAP por bit")
    ax.set_yscale("log")
    ax.set_ylabel("BER")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, "fig4_bp_neuronal")


def robustness(sims, learned):
    fig, axes = panels(PAGE, 2.35, 3)
    for ax, key in zip(axes, CODES):
        for name, (c, mk, lab) in ROBUST.items():
            x, y = curve(learned[key], name)
            ax.plot(x, [b / map_ber(sims[key], db) for db, b in zip(x, y)], "-", color=c, marker=mk,
                    ms=4, lw=1.2, label=lab)
        ax.axhline(1, color="#111111", lw=0.8, ls="--")
        ax.axvspan(1, 6, color="#f2f2f2", zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(0.7, 6000)
        ax.set_title(get_code(key).name, fontsize=8)
    axes[0].set_ylabel("BER / BER de MAP")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    save(fig, "fig5_robustez")


def generalization(gen):
    fig, axes = panels(PAGE, 2.45, 3)
    series = [("MLP-half", MLP_COLOR, "P", "MLP"), ("NBP-sistematica-mix", "#257de0", "o", "BP neuronal")]
    for ax, key in zip(axes, CODES):
        rows = gen["codes"][key]["rows"]
        x = np.array([r["ebn0_db"] for r in rows])
        for name, c, mk, lab in series:
            ax.plot(x, [r[f"{name}/vistos"] for r in rows], "-", color=c, marker=mk, ms=4.5, lw=1.3,
                    label=f"{lab}, vistos")
            ax.plot(x, [r[f"{name}/no_vistos"] for r in rows], "--", color=c, marker=mk, ms=6.5, mfc="none",
                    lw=1.3, label=f"{lab}, no vistos")
        ax.plot(x, ber_systematic_hard(x, get_code(key).rate), ":", color="#777777", lw=1.3,
                label="copiar bits sistemáticos")
        ax.set_yscale("log")
        ax.set_title(get_code(key).name, fontsize=8)
    axes[0].set_ylabel("BER")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    save(fig, "fig6_generalizacion")


def main():
    plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "mathtext.fontset": "stix",
                         "font.family": ["Arial", "DejaVu Sans"]})
    OUT.mkdir(parents=True, exist_ok=True)
    sims = {k: load(f"sim_{k}.json") for k in CODES}
    learned = {k: load(f"learned_{k}.json") for k in CODES}
    tanner()
    bch_curves(sims["bch3116"])
    cycles(sims["bch3116"])
    neural_bp(sims["bch3116"], learned["bch3116"])
    robustness(sims, learned)
    generalization(load("generalization.json"))


if __name__ == "__main__":
    main()
