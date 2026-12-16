"""Diagramme für Paper, Poster und README.

Aufruf:
    python -m luegenbar.plots

Liest die Lernkurve (``results/training_log.csv``), das Turnier
(``results/turnier.json``) und die Hyperparameter-Studie (``results/studie/*.csv``)
und schreibt daraus PNG- und SVG-Dateien nach ``results/``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ohne Fenster zeichnen
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"

# Farben: Blau steht immer für den Agenten, Orange für Regelbots bzw. das Q-Netz.
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CHANCE = 25.0

BOT_NAMES = {"nfsp": "NFSP-Agent", "honest": "Der Ehrliche", "random": "Der Zocker", "suspicious": "Der Misstrauische"}

plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": AXIS,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "svg.fonttype": "none",
    }
)


def _num(x: float, digits: int = 1) -> str:
    """Zahl mit deutschem Komma."""
    return f"{x:.{digits}f}".replace(".", ",")


def _style(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(grid_axis != "y")
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _chance_line(ax, horizontal: bool = True, label: bool = True) -> None:
    """Gestrichelte Linie bei 25 %: So oft gewinnt man bei vier Spielern durch Zufall."""
    style = dict(color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)), zorder=2)
    if horizontal:
        ax.axhline(CHANCE, **style)
        if label:
            ax.annotate("Zufall 25 %", xy=(1, CHANCE), xycoords=("axes fraction", "data"),
                        xytext=(-4, -4), textcoords="offset points", ha="right", va="top", color=MUTED, fontsize=8)
    else:
        ax.axvline(CHANCE, **style)
        if label:
            ax.annotate("Zufall 25 %", xy=(CHANCE, 1), xycoords=("data", "axes fraction"),
                        xytext=(3, 2), textcoords="offset points", ha="left", va="bottom", color=MUTED, fontsize=8)


def _read_log(path: Path) -> list[dict]:
    with open(path, newline="") as handle:
        return [{k: (float(v) if v else None) for k, v in row.items()} for row in csv.DictReader(handle)]


def active_minutes(rows: list[dict]) -> float:
    """Reine Rechenzeit eines Trainingslaufs in Minuten.

    Die Spalte ``minutes`` misst die Uhrzeit. Ging der Laptop zwischendurch in den
    Ruhezustand, zählt sie die Pause mit. Ein Abschnitt, der mehr als 2,5-mal so lange
    dauert wie der mittlere Abschnitt (Median), gilt deshalb als Pause und wird durch
    den mittleren Abschnitt ersetzt. Das Ergebnis ist eine Schätzung.
    """
    steps = sorted(b["minutes"] - a["minutes"] for a, b in zip(rows, rows[1:]))
    if not steps:
        return 0.0
    median = steps[len(steps) // 2]
    return sum(step if step < 2.5 * median else median for step in steps)


def _line(ax, x, y, color, label, label_dy=0):
    ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    ax.plot(x[-1], y[-1], "o", color=color, markersize=6.5, markeredgecolor="white", markeredgewidth=1.5, zorder=4,
            clip_on=False)
    ax.annotate(f"{label} {_num(y[-1], 0)} %", xy=(x[-1], y[-1]), xytext=(8, label_dy), textcoords="offset points",
                va="center", fontsize=8.5, color=INK)


def _save(fig, name: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(RESULTS / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"geschrieben: results/{name}.png und .svg")


def plot_learning_curve(log_path: Path) -> None:
    """Links: Gewinnrate gegen die Regelbots. Rechts: Wie oft lügt der Agent, wie gut trifft sein Ruf?"""
    rows = _read_log(log_path)
    x = [r["episode"] / 1000 for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 3.0), gridspec_kw={"wspace": 0.78})

    avg = [100 * r["win_rate"] for r in rows]
    best = [100 * r["win_rate_best"] for r in rows]
    dy = 7 if abs(avg[-1] - best[-1]) < 4 else 0
    _line(left, x, best, ORANGE, "Q-Netz", dy if best[-1] >= avg[-1] else -dy)
    _line(left, x, avg, BLUE, "Durchschnittsstrategie", -dy if best[-1] >= avg[-1] else dy)
    _chance_line(left)
    left.set_title("Gewinnrate gegen die drei Regelbots")
    left.set_ylabel("Gewinnrate in %")

    bluff = [100 * r["bluff_rate"] for r in rows]
    acc = [100 * (r["call_accuracy"] or 0) for r in rows[1:]]
    _line(right, x, bluff, BLUE, "gelogene Ansagen")
    _line(right, x[1:], acc, ORANGE, "Rufe, die treffen")
    right.set_title("Verhalten der Durchschnittsstrategie")
    right.set_ylabel("Anteil in %")

    for ax in (left, right):
        _style(ax)
        ax.set_xlabel("Trainingspartien (in Tausend)")
        ax.set_ylim(0, max(60, ax.get_ylim()[1]))
        ax.set_xlim(0, x[-1] * 1.0)
        ax.margins(x=0)
    _save(fig, "lernkurve")


def _bars(ax, labels, values, intervals, colors) -> None:
    """Waagerechte Balken mit Wert an der Spitze und 95-%-Konfidenzintervall."""
    positions = range(len(labels))[::-1]
    for pos, value, (lo, hi), color in zip(positions, values, intervals, colors):
        ax.barh(pos, value, height=0.52, color=color, zorder=3)
        ax.plot([lo, hi], [pos, pos], color=INK, linewidth=1, zorder=4)
        ax.annotate(f"{_num(value)} %", xy=(max(value, hi), pos), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    ax.set_yticks(list(positions), labels)
    ax.tick_params(axis="y", colors=INK)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    _style(ax, grid_axis="x")
    ax.spines["left"].set_visible(True)


def plot_tournament(path: Path) -> None:
    """Drei kleine Diagramme: Haupttisch, Einzeltische, Gegenprobe."""
    tables = json.loads(path.read_text())["tables"]
    games = json.loads(path.read_text())["games_per_table"]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.5), gridspec_kw={"wspace": 0.62, "width_ratios": [1.15, 1, 1]})

    def stat(table: str, key: str):
        p = tables[table]["players"][key]
        return 100 * p["win_rate"], [100 * v for v in p["win_rate_ci95"]]

    order = ["nfsp", "honest", "random", "suspicious"]
    data = [stat("haupttisch", k) for k in order]
    _bars(axes[0], [BOT_NAMES[k] for k in order], [d[0] for d in data], [d[1] for d in data],
          [BLUE] + [ORANGE] * 3)
    axes[0].set_title("Haupttisch: alle vier an einem Tisch")

    bots = [("honest", "ehrlich"), ("random", "zocker"), ("suspicious", "misstrauisch")]
    data = [stat(f"einzel_{short}", "nfsp") for _, short in bots]
    _bars(axes[1], [f"gegen 3 × {BOT_NAMES[k][4:]}" for k, _ in bots], [d[0] for d in data], [d[1] for d in data], [BLUE] * 3)
    axes[1].set_title("Der Agent allein gegen drei Bots")

    data = [stat(f"gegenprobe_{short}", k) for k, short in bots]
    _bars(axes[2], [BOT_NAMES[k] for k, _ in bots], [d[0] for d in data], [d[1] for d in data], [ORANGE] * 3)
    axes[2].set_title("Ein Bot allein gegen drei Agenten")

    for ax in axes:
        _chance_line(ax, horizontal=False, label=False)
        ax.set_xlabel("Gewinnrate in %")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BLUE),
        plt.Rectangle((0, 0), 1, 1, color=ORANGE),
        plt.Line2D([0], [0], color=MUTED, linewidth=1.2, linestyle=(0, (4, 3))),
    ]
    fig.legend(handles, ["NFSP-Agent", "Regelbot", "Zufall (25 %)"], loc="lower left", bbox_to_anchor=(0.06, -0.16),
               ncol=3, frameon=False, fontsize=8.5, handlelength=1.6, handleheight=1)
    fig.text(0.94, -0.13, f"{games:,} Partien pro Tisch · Striche: 95-%-Konfidenzintervall".replace(",", "."),
             ha="right", color=MUTED, fontsize=8)
    _save(fig, "turnier")


# Lesbare Namen der Trainingsvarianten (Dateiname -> Titel im Diagramm).
STUDY_LABELS = {
    "A_ohne_shaping": "A · nur Sieg und Niederlage",
    "B_strafe": "B · Strafe pro Abzug",
    "C_strafe_rueckzahlung": "C · Strafe mit Rückzahlung",
    "D_strafe_eta025": "D · wie B, η = 0,25",
    "E_rueckzahlung_eta025": "E · wie C, η = 0,25",
    "F_eta025_langsames_q": "F · wie D, langsames Q-Lernen",
    "G_eta025_sehr_langsames_q": "G · wie D, sehr langsames Q-Lernen",
    "H_eta010_langsames_q": "H · wie F, η = 0,1",
    "I_wie_F_seed2": "I · wie F, anderer Startwert",
}
LAST_N = 3  # Auswahlkriterium der Studie: Mittel der letzten drei Messungen


def study_table(folder: Path) -> list[dict]:
    """Kennzahlen aller Varianten, beste zuerst. Grundlage für die Wahl des Modells."""
    table = []
    for path in sorted(folder.glob("*.csv")):
        if path.stem not in STUDY_LABELS:
            continue  # gehört nicht zur Hyperparameter-Studie
        rows = _read_log(path)
        tail = rows[-LAST_N:]
        table.append(
            {
                "name": path.stem,
                "label": STUDY_LABELS.get(path.stem, path.stem),
                "episodes": int(rows[-1]["episode"]),
                "minutes": active_minutes(rows),
                "win_rate": sum(r["win_rate"] for r in tail) / len(tail),
                "win_rate_best": sum(r["win_rate_best"] for r in tail) / len(tail),
                "bluff_rate": sum(r["bluff_rate"] for r in tail) / len(tail),
                "call_accuracy": sum(r["call_accuracy"] for r in tail) / len(tail),
            }
        )
    return sorted(table, key=lambda r: -r["win_rate"])


def plot_study(folder: Path, chosen: str | None) -> None:
    """Kleine Diagramme, eines pro Trainingsvariante. Die gewählte Variante ist blau."""
    files = [path for path in sorted(folder.glob("*.csv")) if path.stem in STUDY_LABELS]
    if not files:
        return
    cols = 3
    n_rows = -(-len(files) // cols)
    fig, axes = plt.subplots(n_rows, cols, figsize=(9.6, 2.15 * n_rows + 0.2), sharex=True, sharey=True, squeeze=False,
                             gridspec_kw={"hspace": 0.45, "wspace": 0.12})
    for ax in axes.flat[len(files):]:
        ax.set_visible(False)
    for ax, path in zip(axes.flat, files):
        rows = _read_log(path)
        x = [r["episode"] / 1000 for r in rows]
        y = [100 * r["win_rate"] for r in rows]
        picked = path.stem == chosen
        color = BLUE if picked or chosen is None else "#8d9299"
        ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round", zorder=3)
        ax.plot(x[-1], y[-1], "o", color=color, markersize=6.5, markeredgecolor="white", markeredgewidth=1.5, zorder=4)
        last = sum(y[-LAST_N:]) / len(y[-LAST_N:])
        ax.text(0.98, 0.9, ("gewählt · " if picked else "") + f"zuletzt {_num(last)} %", transform=ax.transAxes, ha="right",
                fontsize=8.5, color=INK, fontweight="bold" if picked else "normal")
        _chance_line(ax, label=(ax is axes.flat[0]))
        ax.set_title(STUDY_LABELS.get(path.stem, path.stem), fontsize=9, fontweight="bold" if picked else "normal")
        _style(ax)
        ax.set_ylim(0, 40)
        ax.margins(x=0.02)
    for ax in axes[-1]:
        ax.set_xlabel("Trainingspartien (in Tausend)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Gewinnrate in %")
    fig.text(0.125, 0.0, "Gewinnrate der Durchschnittsstrategie gegen die drei Regelbots, gemessen alle 5.000 Partien. "
             "„Zuletzt“: Mittel der letzten drei Messungen.", color=MUTED, fontsize=8)
    _save(fig, "studie")


# Experiment "Gedächtnis für Gegner": pro Trainingsart ein Lauf ohne und einer mit Gedächtnis.
GRAY = "#8d9299"
MEMORY_PAIRS = [
    ("Nur Self-Play", "F_eta025_langsames_q", "J_gedaechtnis"),
    ("Gemischte Tische, alle drei Bots", "K_gemischt", "L_gedaechtnis_gemischt"),
    ("Gemischte Tische, ohne den Misstrauischen", "N_gemischt_ohne_m", "M_gedaechtnis_gemischt_ohne_m"),
]
MEMORY_SHORT = {
    "F_eta025_langsames_q": "F", "J_gedaechtnis": "J", "K_gemischt": "K",
    "L_gedaechtnis_gemischt": "L", "N_gemischt_ohne_m": "N", "M_gedaechtnis_gemischt_ohne_m": "M",
}


def plot_memory(folder: Path) -> None:
    """Drei Trainingsarten nebeneinander, jeweils ohne (grau) und mit Gedächtnis (blau)."""
    if not all((folder / f"{name}.csv").exists() for _, a, b in MEMORY_PAIRS for name in (a, b)):
        return
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.9), sharey=True, gridspec_kw={"wspace": 0.12})
    top = 60.0
    for ax, (title, without, with_memory) in zip(axes, MEMORY_PAIRS):
        curves = []
        for name, color, label in ((without, GRAY, "ohne"), (with_memory, BLUE, "mit Gedächtnis")):
            rows = _read_log(folder / f"{name}.csv")
            curves.append(([r["episode"] / 1000 for r in rows], [100 * r["win_rate"] for r in rows], color, label))
        # Beschriftung im Diagramm: die obere Linie über ihrem Ende, die untere darunter.
        upper = curves[1][1][-1] >= curves[0][1][-1]
        for i, (x, y, color, label) in enumerate(curves):
            above = (i == 1) == upper
            ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            ax.plot(x[-1], y[-1], "o", color=color, markersize=6.5, markeredgecolor="white", markeredgewidth=1.5,
                    zorder=4, clip_on=False)
            ax.annotate(f"{label} {_num(y[-1], 0)} %", xy=(x[-1], y[-1]), xytext=(0, 11 if above else -12),
                        textcoords="offset points", ha="right", va="center", fontsize=8.5, color=INK, zorder=5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
            top = max(top, max(y) + 8)
        _chance_line(ax, label=False)
        _style(ax)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Trainingspartien (in Tausend)")
        ax.margins(x=0)
    axes[0].set_ylabel("Gewinnrate gegen die\ndrei Regelbots in %")
    axes[0].set_ylim(0, top)
    fig.text(0.125, -0.13, "Gestrichelt: Zufall (25 %). Gemessen alle 5.000 Partien mit je 2.000 Partien, Durchschnittsstrategie.",
             color=MUTED, fontsize=8)
    _save(fig, "gedaechtnis")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zeichnet die Diagramme der Lügen-Bar.")
    parser.add_argument("--log", type=Path, default=RESULTS / "training_log.csv")
    parser.add_argument("--tournament", type=Path, default=RESULTS / "turnier.json")
    parser.add_argument("--chosen", default=None, help="Name der gewählten Studienvariante")
    args = parser.parse_args()
    if args.log.exists():
        plot_learning_curve(args.log)
    if args.tournament.exists():
        plot_tournament(args.tournament)
    plot_study(RESULTS / "studie", args.chosen)
    plot_memory(RESULTS / "studie")
    for row in study_table(RESULTS / "studie"):
        print(f"{row['label']:<36} Gewinnrate {_num(100 * row['win_rate'])} %  (Q-Netz {_num(100 * row['win_rate_best'])} %)  "
              f"Lügenquote {_num(100 * row['bluff_rate'])} %  nach {row['episodes']} Partien, "
              f"reine Rechenzeit etwa {_num(row['minutes'], 0)} min")


if __name__ == "__main__":
    main()
