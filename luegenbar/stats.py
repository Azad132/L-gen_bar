"""Auswertung: Partien spielen und aus dem Ereignisprotokoll Kennzahlen zählen."""

from __future__ import annotations

import math
import random
from collections import defaultdict

from .bots import Bot
from .encoding import apply_action
from .game import LiarsDeck

COUNTERS = (
    "games", "wins", "plays", "lies", "lies_caught", "truths_doubted",
    "calls", "calls_correct", "forced_calls", "pulls",
)


def play_game(players: list[Bot], seed: int | None = None) -> LiarsDeck:
    """Spielt eine Partie zu Ende. ``players[i]`` sitzt auf Platz i."""
    game = LiarsDeck(len(players), seed=seed)
    while not game.is_over:
        seat = game.current
        apply_action(game, players[seat].choose(game, seat))
    return game


def count_events(game: LiarsDeck) -> list[dict]:
    """Zählt pro Platz, wie oft gelegt, gelogen, angezweifelt und abgedrückt wurde.

    lies_caught     eigene Lügen, die direkt angezweifelt wurden
    truths_doubted  eigene ehrliche Züge, die angezweifelt wurden
    calls           freiwillige "Lüge!"-Rufe (erzwungene zählen als forced_calls)
    calls_correct   freiwillige Rufe, bei denen wirklich gelogen wurde
    """
    counts = [dict.fromkeys(COUNTERS, 0) for _ in range(game.num_players)]
    for event in game.events:
        if event["type"] == "play":
            c = counts[event["player"]]
            c["plays"] += 1
            c["lies"] += event["lie"]
        elif event["type"] == "call":
            target = counts[event["target"]]
            if event["lie"]:
                target["lies_caught"] += 1
            else:
                target["truths_doubted"] += 1
            caller = counts[event["player"]]
            if event["forced"]:
                caller["forced_calls"] += 1
            else:
                caller["calls"] += 1
                caller["calls_correct"] += event["lie"]
        elif event["type"] == "roulette":
            counts[event["player"]]["pulls"] += 1
    for seat, c in enumerate(counts):
        c["games"] = 1
        c["wins"] = int(game.winner == seat)
    return counts


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95-%-Konfidenzintervall für einen Anteil (Wilson-Intervall)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def summarize(c: dict) -> dict:
    """Macht aus Zählern die Kennzahlen, die im Paper und auf dem Poster stehen."""
    lo, hi = wilson_interval(c["wins"], c["games"])
    return {
        **c,
        "win_rate": _ratio(c["wins"], c["games"]),
        "win_rate_ci95": [lo, hi],
        "bluff_rate": _ratio(c["lies"], c["plays"]),
        "bluff_caught_rate": _ratio(c["lies_caught"], c["lies"]),
        "call_rate": _ratio(c["calls"], c["calls"] + c["plays"]),
        "call_accuracy": _ratio(c["calls_correct"], c["calls"]),
        "pulls_per_game": _ratio(c["pulls"], c["games"]),
    }


def run_tournament(players: list[Bot], games: int, seed: int = 0) -> dict:
    """Spielt ``games`` Partien. Die Sitzordnung wird jede Partie neu gemischt.

    Rückgabe: Kennzahlen pro Spieler (Schlüssel ist ``kind``) und die mittlere Partielänge.
    """
    rng = random.Random(seed)
    totals: dict[str, dict] = defaultdict(lambda: dict.fromkeys(COUNTERS, 0))
    total_rounds = 0
    total_moves = 0
    order = list(range(len(players)))
    for g in range(games):
        rng.shuffle(order)
        seated = [players[i] for i in order]
        game = play_game(seated, seed=rng.getrandbits(32))
        for seat, counts in enumerate(count_events(game)):
            key = _key(players, order[seat])
            for name in COUNTERS:
                totals[key][name] += counts[name]
        total_rounds += game.round_no
        total_moves += sum(e["type"] in ("play", "call") for e in game.events)
    return {
        "games": games,
        "rounds_per_game": total_rounds / games,
        "moves_per_game": total_moves / games,
        "players": {key: summarize(c) for key, c in totals.items()},
    }


def _key(players: list[Bot], index: int) -> str:
    """Eindeutiger Name, auch wenn derselbe Spielertyp mehrfach am Tisch sitzt."""
    kind = players[index].kind
    same = [i for i, p in enumerate(players) if p.kind == kind]
    return kind if len(same) == 1 else f"{kind}_{same.index(index)}"
