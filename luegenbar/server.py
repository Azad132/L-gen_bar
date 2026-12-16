"""Die spielbare Demo: ein Besucher gegen die KI und zwei Regelbots.

Start:
    python -m luegenbar.server

Der Server hält genau eine Partie (ein Bildschirm am Stand). Der Browser schickt
die Züge des Besuchers. Der Server lässt danach KI und Regelbots ziehen und
schickt alle Ereignisse zurück, die der Browser nacheinander abspielt.

Wichtig für die Fairness: Verdeckte Karten verlassen den Server erst, wenn sie
im Spiel aufgedeckt werden. Erst nach der Partie zeigt "Die Beichte" alles.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import webbrowser
from datetime import date
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .bots import RULE_BOTS, Bot, RandomBot
from .encoding import ACTION_LABELS, CALL, apply_action, legal_actions
from .game import LiarsDeck, death_chance
from .stats import COUNTERS, count_events

ROOT = Path(__file__).resolve().parent
STATS_FILE = ROOT.parent / "results" / "demo_statistik.json"
HUMAN = 0
BOT_NAMES = ["Rosa", "Bruno", "Frieda", "Otto", "Wanda", "Emil"]
KIND_LABELS = {
    "human": "Mensch",
    "nfsp": "KI (NFSP)",
    "honest": "Regelbot: der Ehrliche",
    "random": "Regelbot: der Zocker",
    "suspicious": "Regelbot: der Misstrauische",
}


class Session:
    """Eine laufende Partie am Stand."""

    def __init__(self, ai_factory, rng: random.Random):
        self.rng = rng
        self.game = LiarsDeck(4, seed=rng.getrandbits(32))
        # Platz 0 ist der Besucher. Die KI und zwei zufällige Regelbots sitzen auf 1 bis 3.
        seats = [1, 2, 3]
        rng.shuffle(seats)
        self.ai_seat = seats[0]
        self.bots: dict[int, Bot] = {self.ai_seat: ai_factory(rng.getrandbits(32))}
        names = rng.sample(BOT_NAMES, 2)
        self.names = {HUMAN: "Du", self.ai_seat: "Die KI"}
        for seat, bot_class, name in zip(seats[1:], rng.sample(RULE_BOTS, 2), names):
            self.bots[seat] = bot_class(seed=rng.getrandbits(32))
            self.names[seat] = name
        self.kinds = {HUMAN: "human", **{seat: bot.kind for seat, bot in self.bots.items()}}
        self.sent = 0                 # so viele Spielereignisse hat der Browser schon
        self.ai_decisions: list[dict] = []
        self.counted = False          # Partie schon in der Tagesstatistik?

    # ----------------------------------------------------------- Spielablauf

    def human_turn(self) -> bool:
        return not self.game.is_over and self.game.current == HUMAN

    def advance(self) -> None:
        """Lässt KI und Regelbots ziehen, bis der Besucher dran ist oder die Partie endet."""
        game = self.game
        while not game.is_over and game.current != HUMAN:
            seat = game.current
            bot = self.bots[seat]
            action = bot.choose(game, seat)
            if seat == self.ai_seat and hasattr(bot, "last_probs"):
                probs = bot.last_probs
                self.ai_decisions.append(
                    {
                        "round": game.round_no,
                        "action": ACTION_LABELS[action],
                        "prob": float(probs[action]),
                        "call_prob": float(probs[CALL]) if CALL in legal_actions(game, seat) else None,
                        "forced": game.must_call(),
                    }
                )
            apply_action(game, action)

    # -------------------------------------------------- Sicht für den Browser

    def public_events(self) -> list[dict]:
        """Neue Ereignisse, ohne verdeckte Informationen."""
        events = []
        for event in self.game.events[self.sent:]:
            kind = event["type"]
            if kind == "round_start":
                events.append({"type": kind, "round": event["round"], "table": event["table"], "starter": event["starter"]})
            elif kind == "play":
                public = {"type": kind, "player": event["player"], "count": event["count"]}
                if event["player"] == HUMAN:
                    public["cards"] = event["cards"]
                events.append(public)
            elif kind == "call":
                events.append({k: event[k] for k in ("type", "player", "target", "cards", "lie", "loser", "forced")})
            elif kind == "roulette":
                events.append(
                    {
                        "type": kind,
                        "player": event["player"],
                        "pull": event["pull"],
                        "dead": event["dead"],
                        "chance": death_chance(event["pull"] - 1),
                    }
                )
            elif kind == "game_over":
                events.append({"type": kind, "winner": event["winner"]})
        self.sent = len(self.game.events)
        return events

    def snapshot(self) -> dict:
        game = self.game
        last = game.last_play
        return {
            "round": game.round_no,
            "table": game.table_card,
            "current": None if game.is_over else game.current,
            "players": [
                {
                    "seat": seat,
                    "name": self.names[seat],
                    "role": "human" if seat == HUMAN else ("ai" if seat == self.ai_seat else "bot"),
                    "alive": game.alive[seat],
                    "pulls": game.pulls[seat],
                    "cards": len(game.hands[seat]),
                }
                for seat in range(4)
            ],
            "hand": list(game.hands[HUMAN]),
            "last_play": {"player": last.player, "count": len(last.cards)} if last else None,
            "your_turn": self.human_turn(),
            "can_call": self.human_turn() and game.can_call(),
            "must_call": self.human_turn() and game.must_call(),
            "over": game.is_over,
            "winner": game.winner,
            "confession": self.confession() if game.is_over else None,
        }

    def confession(self) -> dict:
        """Die Beichte: Nach der Partie wird alles aufgedeckt."""
        plays = []
        table = None
        for event in self.game.events:
            if event["type"] == "round_start":
                table = event["table"]
            elif event["type"] == "play":
                plays.append(
                    {
                        "round": event["round"],
                        "table": table,
                        "player": event["player"],
                        "cards": event["cards"],
                        "lie": event["lie"],
                        "called_by": None,
                    }
                )
            elif event["type"] == "call":
                plays[-1]["called_by"] = event["player"]
        counts = count_events(self.game)
        return {
            "players": [
                {"seat": seat, "name": self.names[seat], "kind": self.kinds[seat], "kind_label": KIND_LABELS[self.kinds[seat]], **counts[seat]}
                for seat in range(4)
            ],
            "plays": plays,
            "ai_decisions": self.ai_decisions,
            "memory": self.memory_about_human(),
        }

    def memory_about_human(self) -> dict | None:
        """Was sich die KI in dieser Partie über den Besucher gemerkt hat (nur öffentliche Zählwerte)."""
        agent = getattr(self.bots[self.ai_seat], "agent", None)
        if not getattr(agent, "memory", False):
            return None
        game = self.game
        return {
            "shown_lies": game.shown_lies[HUMAN],
            "shown": game.shown_lies[HUMAN] + game.shown_truths[HUMAN],
            "calls": game.calls_made[HUMAN],
            "call_chances": game.call_chances[HUMAN],
        }


class DayStats:
    """Tagesstatistik am Stand: Wer gewinnt öfter, Menschen oder die KI?"""

    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def today(self) -> dict:
        empty = {"games": 0, "wins": {}, "human": dict.fromkeys(COUNTERS, 0), "ai": dict.fromkeys(COUNTERS, 0)}
        return self.data.setdefault(date.today().isoformat(), empty)

    def add(self, session: Session) -> None:
        day = self.today()
        day["games"] += 1
        winner_kind = session.kinds[session.game.winner]
        day["wins"][winner_kind] = day["wins"].get(winner_kind, 0) + 1
        counts = count_events(session.game)
        for key, seat in (("human", HUMAN), ("ai", session.ai_seat)):
            for name in COUNTERS:
                day[key][name] += counts[seat][name]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))

    def public(self) -> dict:
        day = self.today()
        wins = day["wins"]

        def rate(counter: dict, a: str, b: str):
            return counter[a] / counter[b] if counter[b] else None

        return {
            "games": day["games"],
            "human_wins": wins.get("human", 0),
            "ai_wins": wins.get("nfsp", 0),
            "bot_wins": sum(v for k, v in wins.items() if k not in ("human", "nfsp")),
            "human_bluff_rate": rate(day["human"], "lies", "plays"),
            "ai_bluff_rate": rate(day["ai"], "lies", "plays"),
            "human_call_accuracy": rate(day["human"], "calls_correct", "calls"),
            "ai_call_accuracy": rate(day["ai"], "calls_correct", "calls"),
        }


class ActionBody(BaseModel):
    type: Literal["play", "call"]
    cards: list[int] = []   # Positionen der gewählten Karten in der eigenen Hand


def create_app(model_path: Path | None = None, seed: int | None = None, stats_file: Path = STATS_FILE) -> FastAPI:
    app = FastAPI(title="Die Lügen-Bar")
    rng = random.Random(seed)
    lock = threading.Lock()
    stats = DayStats(stats_file)
    state: dict = {"session": None}

    # Modell laden. Ohne trainiertes Modell läuft die Demo trotzdem, die "KI" zieht dann zufällig.
    from .agent import DEFAULT_MODEL, NFSPPlayer, load_agent

    path = model_path or DEFAULT_MODEL
    if path.exists():
        agent = load_agent(path)
        ai_factory = lambda s: NFSPPlayer(agent, "average", seed=s)
        model_info = {
            "trained": True, "memory": agent.memory,
            **{k: v for k, v in agent.meta.items() if k in ("episodes", "decisions")},
        }
    else:
        ai_factory = lambda s: RandomBot(seed=s)
        model_info = {"trained": False}

    def respond(session: Session) -> dict:
        if session.game.is_over and not session.counted:
            session.counted = True
            stats.add(session)
        return {"events": session.public_events(), "state": session.snapshot(), "stats": stats.public(), "model": model_info}

    def current() -> Session:
        if state["session"] is None:
            raise HTTPException(404, "Es läuft keine Partie.")
        return state["session"]

    @app.get("/")
    def index():
        return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/info")
    def info():
        with lock:
            return {"stats": stats.public(), "model": model_info, "running": state["session"] is not None}

    @app.post("/api/new")
    def new_game():
        with lock:
            session = Session(ai_factory, rng)
            state["session"] = session
            session.advance()
            return respond(session)

    @app.get("/api/state")
    def get_state():
        with lock:
            session = current()
            session.sent = len(session.game.events)
            return {"events": [], "state": session.snapshot(), "stats": stats.public(), "model": model_info}

    @app.post("/api/action")
    def action(body: ActionBody):
        with lock:
            session = current()
            game = session.game
            if not session.human_turn():
                raise HTTPException(409, "Du bist gerade nicht am Zug.")
            try:
                if body.type == "call":
                    game.call()
                else:
                    hand = game.hands[HUMAN]
                    if len(set(body.cards)) != len(body.cards) or any(not 0 <= i < len(hand) for i in body.cards):
                        raise ValueError("Ungültige Kartenauswahl.")
                    game.play([hand[i] for i in body.cards])
            except ValueError as error:
                raise HTTPException(400, str(error)) from error
            session.advance()
            return respond(session)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Startet die Demo der Lügen-Bar im Browser.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--model", type=Path, default=None, help="Pfad zum trainierten Modell")
    parser.add_argument("--no-browser", action="store_true", help="Browser nicht automatisch öffnen")
    args = parser.parse_args()
    app = create_app(args.model)
    url = f"http://{args.host}:{args.port}"
    print(f"Die Lügen-Bar läuft unter {url}")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
