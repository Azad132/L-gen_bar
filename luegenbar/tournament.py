"""Turnier: Wie gut ist der trainierte Agent wirklich?

Aufruf:
    python -m luegenbar.tournament --games 20000

Gespielt werden vier Arten von Tischen (alle mit vier Spielern, Sitzordnung gemischt):

    1. Haupttisch        Agent gegen die drei Regelbots.
    2. Vergleich         Ein Regelbot sitzt auf dem Platz des Agenten. Das zeigt, was
                         eine feste Strategie an diesem Tisch erreicht.
    3. Einzeltische      Agent gegen drei gleiche Regelbots. Zufall wären 25 %.
    4. Gegenprobe        Ein Regelbot gegen drei Kopien des Agenten. Liegt der Bot
                         über 25 %, lässt sich der Agent von ihm ausnutzen.

Das Ergebnis steht in ``results/turnier.json``. Alle Zahlen auf dem Poster und im
Paper stammen aus dieser Datei.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .agent import DEFAULT_MODEL, NFSPPlayer, load_agent
from .bots import HonestBot, RandomBot, SuspiciousBot
from .stats import run_tournament

RESULTS = Path(__file__).resolve().parent.parent / "results"
BOTS = {"honest": HonestBot, "random": RandomBot, "suspicious": SuspiciousBot}

# Jeder Tisch: (Name, Beschreibung, vier Spieler). "nfsp" ist die Durchschnittsstrategie,
# "nfsp_best" das Q-Netz des Agenten.
TABLES = [
    ("haupttisch", "Agent gegen die drei Regelbots", ["nfsp", "honest", "random", "suspicious"]),
    ("haupttisch_qnetz", "Q-Netz des Agenten gegen die drei Regelbots", ["nfsp_best", "honest", "random", "suspicious"]),
    ("vergleich_zocker", "Zocker auf dem Platz des Agenten", ["random", "honest", "random", "suspicious"]),
    ("vergleich_ehrlich", "Ehrlicher auf dem Platz des Agenten", ["honest", "honest", "random", "suspicious"]),
    ("vergleich_misstrauisch", "Misstrauischer auf dem Platz des Agenten", ["suspicious", "honest", "random", "suspicious"]),
    ("einzel_ehrlich", "Agent gegen drei Ehrliche", ["nfsp", "honest", "honest", "honest"]),
    ("einzel_zocker", "Agent gegen drei Zocker", ["nfsp", "random", "random", "random"]),
    ("einzel_misstrauisch", "Agent gegen drei Misstrauische", ["nfsp", "suspicious", "suspicious", "suspicious"]),
    ("gegenprobe_ehrlich", "Ein Ehrlicher gegen drei Agenten", ["honest", "nfsp", "nfsp", "nfsp"]),
    ("gegenprobe_zocker", "Ein Zocker gegen drei Agenten", ["random", "nfsp", "nfsp", "nfsp"]),
    ("gegenprobe_misstrauisch", "Ein Misstrauischer gegen drei Agenten", ["suspicious", "nfsp", "nfsp", "nfsp"]),
]


def _play_table(args: tuple) -> tuple[str, dict]:
    """Spielt einen Tisch. Läuft in einem eigenen Prozess."""
    name, description, kinds, model, games, seed = args
    agent = load_agent(model)
    players = []
    for i, kind in enumerate(kinds):
        if kind.startswith("nfsp"):
            players.append(NFSPPlayer(agent, "best" if kind.endswith("best") else "average", seed=seed + i))
        else:
            players.append(BOTS[kind](seed=seed + i))
    result = run_tournament(players, games, seed=seed)
    # Der erste Spieler in der Liste ist der, um den es an diesem Tisch geht.
    first_kind = players[0].kind
    focus = first_kind if sum(p.kind == first_kind for p in players) == 1 else f"{first_kind}_0"
    return name, {"description": description, "players_at_table": kinds, "focus": focus, **result}


def run_all(model: Path, games: int, seed: int, workers: int) -> dict:
    jobs = [(name, desc, kinds, model, games, seed + 100 * i) for i, (name, desc, kinds) in enumerate(TABLES)]
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tables = dict(pool.map(_play_table, jobs))
    meta = load_agent(model).meta
    return {
        "model": str(model.name),
        "training": meta,
        "games_per_table": games,
        "seed": seed,
        "seconds": round(time.time() - start, 1),
        "tables": tables,
    }


def print_summary(results: dict) -> None:
    def pct(x):
        return "   – " if x is None else f"{100 * x:5.1f}"

    print(f"\nTurnier mit {results['games_per_table']} Partien pro Tisch\n")
    print(f"{'Tisch':<26}{'Spieler':<14}{'Gewinn %':>9}{'95-%-KI':>16}{'Lügen %':>9}{'erwischt %':>11}{'Ruf trifft %':>13}")
    for name, table in results["tables"].items():
        for key, p in table["players"].items():
            marker = "*" if key == table["focus"] else " "
            lo, hi = p["win_rate_ci95"]
            print(
                f"{name:<26}{marker + key:<14}{pct(p['win_rate']):>9}{f'[{100*lo:.1f}, {100*hi:.1f}]':>16}"
                f"{pct(p['bluff_rate']):>9}{pct(p['bluff_caught_rate']):>11}{pct(p['call_accuracy']):>13}"
            )
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Turnier des NFSP-Agenten gegen die Regelbots.")
    parser.add_argument("--games", type=int, default=20_000, help="Partien pro Tisch")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--workers", type=int, default=6, help="parallele Prozesse")
    parser.add_argument("--out", type=Path, default=RESULTS / "turnier.json")
    args = parser.parse_args()
    results = run_all(args.model, args.games, args.seed, args.workers)
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print_summary(results)
    print(f"Gespeichert unter {args.out}")


if __name__ == "__main__":
    main()
