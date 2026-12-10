"""Figuras y tablas a partir de results/sim_<code>.json.

Uso:  python scripts/plot_sim.py

Genera en results/:
  fig_ber_bler_<code>.png   BER y BLER vs Eb/N0 (sin codificar, dura, MAP/ML, BP por H)
  fig_q1_bch_h.png          BCH(31,16): BER de BP / BER de MAP frente a ciclos de longitud 4
  tabla_q1.md               estructura del grafo y brecha de BP frente a MAP

Convenciones de las figuras
- Referencias en grises/negro: sin codificar (teoría, discontinua), decisión dura (gris),
  MAP por bit en BER y ML por bloque en BLER (negro).
- Cada H tiene siempre el mismo color y marcador en todas las figuras.
- BP con T=20 en línea continua; T=5 en línea punteada.
- Marcador hueco: el punto terminó por el máximo de bloques (< 100 errores de bloque).
  Triángulo hacia abajo: no hubo errores; se dibuja la cota superior 3/N.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decoding.codes import CODES, get_code  # noqa: E402
from decoding.graph import count_4cycles, girth  # noqa: E402
from decoding.sim import snr_at_bler  # noqa: E402

RES = ROOT / "results"
H_STYLE = {   # color por entidad (orden fijo de la paleta categórica), marcador como 2.ª codificación
    "sistematica": ("#257de0", "o", "sistemática"),
    "ciclica": ("#f47230", "s", "cíclica"),
    "combinada": ("#00b894", "D", "combinada"),
    "sobrecompleta": ("#f2a600", "^", "sobrecompleta"),
}
REF_STYLE = {
    "dura": ("#8a8a8a", "x", "decisión dura + síndrome"),
    "MAP": ("#111111", "*", "exacto (MAP bit / ML bloque)"),
}
TEXT = "#333333"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "axes.titlecolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "legend.frameon": False,
})


def load(code):
    p = RES / f"sim_{code}.json"
    return json.loads(p.read_text()) if p.exists() else None


def series(data, name, metric):
    x, y, hollow, bound = [], [], [], []
    for pt in data["points"]:
        d = pt["decoders"].get(name)
        if d is None:
            continue
        x.append(pt["ebn0_db"])
        if d["block_errors"] == 0:
            y.append(d["bler_upper_95"] if metric == "bler" else d["bler_upper_95"] / data["k"])
            bound.append(True)
        else:
            y.append(d[metric])
            bound.append(False)
        hollow.append(d["stopped_by"] == "max_blocks")
    return np.array(x), np.array(y), np.array(hollow), np.array(bound)


def draw(ax, data, name, metric, color, marker, label, ls="-", lw=2.0):
    x, y, hollow, bound = series(data, name, metric)
    if len(x) == 0:
        return
    real = ~bound
    ax.plot(x[real], y[real], ls=ls, color=color, lw=lw, label=label, zorder=3)
    for xi, yi, h, b in zip(x, y, hollow, bound):
        if b:
            ax.plot(xi, yi, marker="v", ms=8, color=color, mfc="white", zorder=4)
        else:
            ax.plot(xi, yi, marker=marker, ms=8 if marker != "*" else 11, color=color,
                    mfc="white" if h else color,
                    mec=color if (h or marker in "x+") else "white",
                    mew=1.2, zorder=4)


def fig_curves(code_key, data):
    code = get_code(code_key)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for ax, metric, ref_name, ylabel in [
        (axes[0], "ber", "MAP-bit", "BER (bits de información)"),
        (axes[1], "bler", "ML", "BLER (bloques de información)"),
    ]:
        x = np.array([p["ebn0_db"] for p in data["points"]])
        if metric == "ber":
            ax.plot(x, [p["uncoded_ber_theory"] for p in data["points"]], "--",
                    color="#b0b0b0", lw=1.5, label="sin codificar (teoría)")
        draw(ax, data, "dura", metric, *REF_STYLE["dura"])
        for v in code.H:
            c, mk, lab = H_STYLE[v]
            draw(ax, data, f"BP-{v}-T20", metric, c, mk, f"BP {lab} (T=20)")
            draw(ax, data, f"BP-{v}-T5", metric, c, mk, f"BP {lab} (T=5)", ls=":", lw=1.5)
        draw(ax, data, ref_name, metric, *REF_STYLE["MAP"])
        ax.set_yscale("log")
        ax.set_xlabel("$E_b/N_0$ (dB)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major")
    axes[0].set_title(f"{data['code']}: BER", loc="left")
    axes[1].set_title(f"{data['code']}: BLER", loc="left")
    h, l = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], ls="none", marker="o", ms=8, color="#777777", mfc="white"),
          plt.Line2D([], [], ls="none", marker="v", ms=8, color="#777777", mfc="white")]
    l += ["hueco: < 100 errores (máx. de bloques)", "sin errores: cota 3/N"]
    fig.legend(h, l, loc="outside right center", fontsize=9)
    out = RES / f"fig_ber_bler_{code_key}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def ratio_at(data, name, ref, db):
    for p in data["points"]:
        if abs(p["ebn0_db"] - db) < 1e-9:
            a, b = p["decoders"][name]["ber"], p["decoders"][ref]["ber"]
            return a / b if b > 0 else None
    return None


def gap_text(snr, snr_ml, last_db):
    """Brecha en dB frente a ML; si la curva no llega a la BLER pedida, cota inferior."""
    return f"{snr - snr_ml:+.2f}" if snr is not None else f"> {last_db - snr_ml:.1f}"


def table_q1(all_data):
    lines = [
        "# Pregunta 1: estructura del grafo y brecha de BP frente a la inferencia exacta",
        "",
        "Brecha a BLER = x: Eb/N0 de BP − Eb/N0 de ML para llegar a esa BLER (interpolación en",
        "log10 BLER). “> d” indica que BP no llega a esa BLER en el rango simulado (cota inferior).",
        "BER/MAP = BER de BP dividida por la BER de MAP por bit, al Eb/N0 indicado.",
        "MAE p = error absoluto medio de p(c_i=1|y) de BP frente a MAP (promedio sobre los puntos",
        "de Eb/N0). Válida = fracción de bloques en que BP termina en una palabra código.",
        "",
        "| Código | H | Filas | Cintura | Ciclos 4 | Brecha 1e-2 T=5 | Brecha 1e-2 T=20 "
        "| Brecha 1e-3 T=5 | Brecha 1e-3 T=20 | BER/MAP T=20 @2 dB | BER/MAP T=20 @4 dB "
        "| MAE p T=20 | Válida T=20 @2 dB | ms/bloque T=20 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, data in all_data.items():
        code = get_code(key)
        x = [p["ebn0_db"] for p in data["points"]]
        bl = lambda name: [p["decoders"][name]["bler"] for p in data["points"]]
        ml = {t: snr_at_bler(x, bl("ML"), t) for t in (1e-2, 1e-3)}
        ms_ml = np.mean([p["decoders"]["ML"]["ms_per_block"] for p in data["points"]])
        lines.append(f"| {code.name} | ML (referencia: {ml[1e-2]:.2f} dB a 1e-2, {ml[1e-3]:.2f} dB a 1e-3) "
                     f"| – | – | – | 0 | 0 | 0 | 0 | ×1 | ×1 | 0 | – | {ms_ml:.3f} |")
        for v, H in code.H.items():
            cells = []
            for target in (1e-2, 1e-3):
                for T in (5, 20):
                    s_ = snr_at_bler(x, bl(f"BP-{v}-T{T}"), target)
                    cells.append(gap_text(s_, ml[target], x[-1]))
            n = f"BP-{v}-T20"
            r2, r4 = ratio_at(data, n, "MAP-bit", 2.0), ratio_at(data, n, "MAP-bit", 4.0)
            mae = np.mean([p["decoders"][n]["mae_p_vs_map"] for p in data["points"]
                           if "mae_p_vs_map" in p["decoders"][n]])
            val = next(p["decoders"][n]["valid_rate"] for p in data["points"] if p["ebn0_db"] == 2.0)
            ms = np.mean([p["decoders"][n]["ms_per_block"] for p in data["points"]])
            g = girth(H)
            lines.append(
                f"| {code.name} | {H_STYLE[v][2]} | {H.shape[0]} | {g if np.isfinite(g) else '∞'} | "
                f"{count_4cycles(H)} | " + " | ".join(cells) + " | "
                f"{'×%.1f' % r2 if r2 else '–'} | {'×%.1f' % r4 if r4 else '–'} | {mae:.3f} | "
                f"{val:.3f} | {ms:.3f} |")
    (RES / "tabla_q1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def fig_bch_h(data):
    """BCH(31,16): BER de BP / BER de MAP frente al número de ciclos de longitud 4."""
    code = get_code("bch3116")
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    for v, H in code.H.items():
        c, mk, lab = H_STYLE[v]
        c4 = count_4cycles(H)
        for db, fill in [(2.0, False), (4.0, True)]:
            r = ratio_at(data, f"BP-{v}-T20", "MAP-bit", db)
            if r:
                ax.plot(c4, r, marker=mk, ms=10, color=c, mfc=c if fill else "white", ls="none")
        y_lab = ratio_at(data, f"BP-{v}-T20", "MAP-bit", 4.0) or ratio_at(data, f"BP-{v}-T20", "MAP-bit", 2.0)
        if y_lab:
            offset = {"combinada": (-95, -4), "sistematica": (10, -22)}.get(v, (10, 4))
            ax.annotate(f"{lab}\n({H.shape[0]} filas)", (c4, y_lab),
                        textcoords="offset points", xytext=offset, fontsize=9, color=TEXT)
    ax.plot([], [], "o", color="#777777", mfc="white", label="2 dB")
    ax.plot([], [], "o", color="#777777", label="4 dB")
    ax.axhline(1.0, color="#111111", lw=1, ls="--")
    ax.text(ax.get_xlim()[0], 1.05, " MAP (exacto)", fontsize=9, color=TEXT, va="bottom")
    ax.set_xlabel("ciclos de longitud 4 en el grafo de Tanner")
    ax.set_ylabel("BER de BP (T=20) / BER de MAP")
    ax.set_title("BCH(31,16): mismo código, distinta H", loc="left")
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, 1050)
    ax.grid(True)
    ax.legend(loc="upper left")
    out = RES / "fig_q1_bch_h.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main():
    all_data = {c: d for c in CODES if (d := load(c)) is not None}
    for key, data in all_data.items():
        print(fig_curves(key, data))
    if "bch3116" in all_data:
        print(fig_bch_h(all_data["bch3116"]))
    table_q1(all_data)
    print(RES / "tabla_q1.md")


if __name__ == "__main__":
    main()
