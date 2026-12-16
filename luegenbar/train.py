"""Training des NFSP-Agenten im Self-Play.

Aufruf:
    python -m luegenbar.train --memory --bots honest,random,suspicious

Ablauf einer Trainingspartie:
    1. Vier Kopien desselben Agenten setzen sich an den Tisch. Jede würfelt für
       diese Partie aus, ob sie die Durchschnittsstrategie oder die beste Antwort spielt.
    2. Die Partie wird über die PettingZoo-Umgebung gespielt.
    3. Jede Entscheidung wird als Übergang (Lage, Aktion, Belohnung, nächste Lage, Ende)
       an den Agenten gegeben. Daraus lernen Q-Netz und Policy-Netz.

Alle ``--eval-every`` Partien spielt der Agent ein kleines Turnier gegen die drei
Regelbots. Die Ergebnisse landen in ``results/training_log.csv`` (Lernkurve).

Zwei Zusätze für das Experiment "Gedächtnis für Gegner":
    --memory            Der Agent sieht 6 Zahlen mehr: Wie oft wurde der Ansager beim
                        Lügen erwischt, wie oft zweifelt der nächste Spieler an?
    --bots honest,random,suspicious --bot-share 0.5
                        Gemischte Tische: In der Hälfte der Partien sitzen ein oder zwei
                        Regelbots mit am Tisch. Nur so trifft der Agent im Training auf
                        Gegner, die sich verschieden verhalten. Aus den Zügen der Bots
                        lernt er nichts, er lernt nur aus seinen eigenen.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from rlcard.utils.pettingzoo_utils import reorganize_pettingzoo, run_game_pettingzoo

from .agent import DEFAULT_MODEL, NFSPPlayer, make_agent, save_agent
from .bots import HonestBot, RandomBot, SuspiciousBot
from .env import LuegenBarEnv
from .stats import run_tournament

RESULTS = Path(__file__).resolve().parent.parent / "results"
TRAINING_BOTS = {"honest": HonestBot, "random": RandomBot, "suspicious": SuspiciousBot}


class Seat:
    """Ein Platz am Trainingstisch.

    Alle vier Plätze teilen sich denselben Agenten (das Spiel ist für alle Plätze
    gleich, also lernt ein Netz aus allen vier Blickwinkeln). Jeder Platz merkt
    sich aber seinen eigenen Modus für die laufende Partie.
    """

    def __init__(self, agent):
        self.agent = agent
        self.mode = "average_policy"

    def sample_mode(self) -> None:
        self.agent.sample_episode_policy()
        self.mode = self.agent._mode

    def step(self, obs):
        self.agent._mode = self.mode
        return self.agent.step(obs)


class BotSeat:
    """Ein Platz, auf dem im Training ein Regelbot sitzt (gemischte Tische)."""

    def __init__(self, bot, env: LuegenBarEnv, index: int):
        self.bot, self.env, self.index = bot, env, index

    def step(self, obs):
        # Der Bot braucht keine Zahlen, er schaut direkt auf den Spieltisch.
        return self.bot.choose(self.env.game, self.index)


def evaluate(agent, games: int, seed: int, mode: str = "average") -> dict:
    """Kleines Turnier: Agent gegen die drei Regelbots.

    mode="average" prüft die Durchschnittsstrategie, mode="best" das Q-Netz.
    """
    players = [NFSPPlayer(agent, mode, seed), HonestBot(seed + 1), RandomBot(seed + 2), SuspiciousBot(seed + 3)]
    return run_tournament(players, games, seed=seed)["players"]["nfsp"]


def train(
    episodes: int, eval_every: int, eval_games: int, seed: int, out: Path, pull_penalty: float,
    overrides: dict | None = None, log_path: Path | None = None, refund: bool = False,
    memory: bool = False, bots: list[str] | None = None, bot_share: float = 0.5,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)  # kleine Netze: ein Thread ist schneller als viele

    env = LuegenBarEnv(pull_penalty=pull_penalty, refund=refund, memory=memory)
    bots = bots or []
    meta = dict(
        seed=seed, pull_penalty=pull_penalty, refund=refund, overrides=overrides or {},
        memory=memory, bots=bots, bot_share=bot_share if bots else 0.0,
    )
    agent = make_agent(memory=memory, **(overrides or {}))
    seats = {name: Seat(agent) for name in env.possible_agents}
    bot_pool = [TRAINING_BOTS[kind](seed + 10 + i) for i, kind in enumerate(bots)]
    table_rng = random.Random(seed + 1)

    def seat_players() -> dict:
        """Wer sitzt in dieser Partie am Tisch? Meist vier Kopien des Agenten,
        an gemischten Tischen ersetzen ein oder zwei Regelbots je eine Kopie."""
        table = dict(seats)
        if bot_pool and table_rng.random() < bot_share:
            for name in table_rng.sample(env.possible_agents, table_rng.choice([1, 2])):
                table[name] = BotSeat(table_rng.choice(bot_pool), env, env.possible_agents.index(name))
        return table

    RESULTS.mkdir(exist_ok=True)
    log_path = log_path or RESULTS / "training_log.csv"
    fields = [
        "episode", "decisions", "minutes", "win_rate", "win_rate_best",
        "bluff_rate", "bluff_caught_rate", "call_rate", "call_accuracy",
    ]
    start = time.time()
    with open(log_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        def log(episode: int) -> None:
            result = evaluate(agent, eval_games, seed=1000 + episode)
            result["win_rate_best"] = evaluate(agent, eval_games, seed=2000 + episode, mode="best")["win_rate"]
            row = {
                "episode": episode,
                "decisions": agent.total_t,
                "minutes": round((time.time() - start) / 60, 2),
                **{k: (round(result[k], 4) if result[k] is not None else "") for k in fields[3:]},
            }
            writer.writerow(row)
            handle.flush()
            print(
                f"Partie {episode:>7} | Entscheidungen {agent.total_t:>9} | {row['minutes']:>6} min | "
                f"Gewinnrate {result['win_rate']:.3f} (Q-Netz {result['win_rate_best']:.3f}) | "
                f"Lügenquote {result['bluff_rate']:.3f}",
                flush=True,
            )

        log(0)
        for episode in range(1, episodes + 1):
            table = seat_players()
            for seat in table.values():
                if isinstance(seat, Seat):
                    seat.sample_mode()
            trajectories = run_game_pettingzoo(env, table, is_training=True)
            for name, trajectory in reorganize_pettingzoo(trajectories).items():
                if isinstance(table[name], Seat):  # aus den Zügen der Bots wird nicht gelernt
                    for transition in trajectory:
                        agent.feed(transition)
            if episode % eval_every == 0:
                log(episode)
                save_agent(agent, out, episodes=episode, decisions=agent.total_t, **meta)

    save_agent(agent, out, episodes=episodes, decisions=agent.total_t, **meta)
    print(f"Fertig. Modell gespeichert unter {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Trainiert den NFSP-Agenten der Lügen-Bar im Self-Play.")
    parser.add_argument("--episodes", type=int, default=150_000, help="Anzahl der Trainingspartien")
    parser.add_argument("--eval-every", type=int, default=5_000, help="Abstand der Zwischenauswertungen")
    parser.add_argument("--eval-games", type=int, default=2_000, help="Partien pro Zwischenauswertung")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pull-penalty", type=float, default=0.25, help="Strafe für einen überlebten Abzug")
    parser.add_argument("--refund", action="store_true", help="Strafe am Ende der Partie zurückzahlen")
    parser.add_argument("--memory", action="store_true", help="Beobachtung mit Gedächtnis für Gegner")
    parser.add_argument("--bots", default="", help="Regelbots für gemischte Tische, z. B. honest,random,suspicious")
    parser.add_argument("--bot-share", type=float, default=0.5, help="Anteil der Partien mit Regelbots am Tisch")
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--log", type=Path, default=None, help="Pfad der Lernkurve (CSV)")
    parser.add_argument(
        "--set", action="append", default=[], metavar="NAME=WERT",
        help="Hyperparameter überschreiben, z. B. --set anticipatory_param=0.2",
    )
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        name, value = item.split("=", 1)
        overrides[name] = json.loads(value)
    bots = [kind for kind in args.bots.split(",") if kind]
    train(
        args.episodes, args.eval_every, args.eval_games, args.seed, args.out, args.pull_penalty, overrides, args.log,
        args.refund, memory=args.memory, bots=bots, bot_share=args.bot_share,
    )


if __name__ == "__main__":
    main()
