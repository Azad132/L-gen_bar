"""Vergleich mehrerer trainierter Modelle im selben Turnier.

Aufruf:
    python -m luegenbar.compare --games 20000 F=models/studie/F.pt L=models/studie/L.pt

Jedes Modell spielt dasselbe Turnier wie in ``tournament.py`` (gleiche Tische, gleicher
Startwert, also dieselben Kartenverteilungen). Die Ergebnisse stehen danach in
``results/vergleich.json``. Damit lässt sich prüfen, was das Gedächtnis für Gegner
und was die gemischten Trainingstische bringen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .tournament import RESULTS, run_all

# Tische, die im Vergleich gezeigt werden: (Schlüssel, kurze Überschrift).
COLUMNS = [
    ("haupttisch", "Haupttisch"),
    ("einzel_ehrlich", "gegen 3 Ehrliche"),
    ("einzel_misstrauisch", "gegen 3 Misstr."),
    ("einzel_zocker", "gegen 3 Zocker"),
    ("gegenprobe_ehrlich", "Ehrlicher allein"),
    ("gegenprobe_misstrauisch", "Misstr. allein"),
    ("gegenprobe_zocker", "Zocker allein"),
]


def focus_rate(table: dict) -> float:
    """Gewinnrate des Spielers, um den es an diesem Tisch geht."""
    return table["players"][table["focus"]]["win_rate"]


def print_comparison(results: dict) -> None:
    print(f"\nGewinnrate in % ({results['games_per_table']} Partien pro Tisch, Zufall = 25)\n")
    print(f"{'Modell':<8}" + "".join(f"{title:>18}" for _, title in COLUMNS))
    for name, model in results["models"].items():
        print(f"{name:<8}" + "".join(f"{100 * focus_rate(model['tables'][key]):>18.1f}" for key, _ in COLUMNS))
    print("\nSpalten 1 bis 4: Gewinnrate des Agenten. Spalten 5 bis 7: Gewinnrate eines Bots")
    print("gegen drei Kopien des Agenten (über 25 heißt: der Agent lässt sich ausnutzen).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Vergleicht mehrere Modelle im selben Turnier.")
    parser.add_argument("models", nargs="+", metavar="NAME=PFAD")
    parser.add_argument("--games", type=int, default=20_000, help="Partien pro Tisch")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=RESULTS / "vergleich.json")
    args = parser.parse_args()

    results = {"games_per_table": args.games, "seed": args.seed, "models": {}}
    for item in args.models:
        name, path = item.split("=", 1)
        print(f"Turnier für {name} ...", flush=True)
        results["models"][name] = run_all(Path(path), args.games, args.seed, args.workers)
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print_comparison(results)
    print(f"\nGespeichert unter {args.out}")


if __name__ == "__main__":
    main()
