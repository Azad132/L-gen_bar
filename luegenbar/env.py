"""Die Lügen-Bar als PettingZoo-Umgebung (AEC = die Spieler ziehen nacheinander).

PettingZoo ist die Standard-Schnittstelle für Multi-Agenten-Reinforcement-Learning.
Dadurch können Lernverfahren aus Bibliotheken wie RLCard ohne Anpassung mit dem
Spiel arbeiten. Die Umgebung übersetzt nur: Die Regeln stehen in ``game.py``,
die Beobachtung in ``encoding.py``.

Belohnung:
    +1  für den Gewinner
    -1  für jeden, der ausscheidet
    -pull_penalty  für jeden überlebten Abzug (optional, Standard 0)

Die Strafe pro Abzug ist "Reward Shaping": Ohne sie erfährt ein Spieler erst ganz am
Ende, ob er gut gespielt hat. Mit ``refund=True`` wird die Strafe am Ende der Partie
zurückgezahlt. Die Summe ist dann wieder genau +1 oder -1, das Ziel bleibt also
unverändert (potentialbasiertes Shaping nach Ng, Harada und Russell, 1999).
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from .encoding import NUM_ACTIONS, action_mask, apply_action, obs_size, observe
from .game import LiarsDeck


class LuegenBarEnv(AECEnv):
    metadata = {"name": "luegenbar_v0", "render_modes": ["ansi"], "is_parallelizable": False}

    def __init__(
        self, num_players: int = 4, pull_penalty: float = 0.0, refund: bool = False, memory: bool = False,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.num_players = num_players
        self.memory = memory  # Beobachtung mit Gedächtnis für Gegner (6 Zahlen mehr)
        self.pull_penalty = pull_penalty
        self.refund = refund
        self.render_mode = render_mode
        self.possible_agents = [f"player_{i}" for i in range(num_players)]
        self._index = {name: i for i, name in enumerate(self.possible_agents)}
        self._obs_space = spaces.Dict(
            {
                "observation": spaces.Box(0.0, 1.0, (obs_size(memory),), dtype=np.float32),
                "action_mask": spaces.Box(0, 1, (NUM_ACTIONS,), dtype=np.int8),
            }
        )
        self._act_space = spaces.Discrete(NUM_ACTIONS)
        self.game: LiarsDeck | None = None

    def observation_space(self, agent):
        return self._obs_space

    def action_space(self, agent):
        return self._act_space

    def reset(self, seed: int | None = None, options: dict | None = None):
        self.game = LiarsDeck(self.num_players, seed=seed)
        self.agents = self.possible_agents[:]
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        self._seen_events = len(self.game.events)
        self.agent_selection = self.possible_agents[self.game.current]

    def observe(self, agent):
        player = self._index[agent]
        return {
            "observation": observe(self.game, player, self.memory),
            "action_mask": action_mask(self.game, player),
        }

    def step(self, action):
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            # Partie vorbei: PettingZoo räumt die Agenten nacheinander ab.
            self._was_dead_step(action)
            return
        self._cumulative_rewards[agent] = 0.0
        apply_action(self.game, int(action))

        # Belohnungen aus den neuen Ereignissen ablesen.
        self.rewards = {a: 0.0 for a in self.agents}
        for event in self.game.events[self._seen_events:]:
            if event["type"] == "roulette":
                name = self.possible_agents[event["player"]]
                if event["dead"]:
                    # Alle früheren Abzüge wurden überlebt und bestraft.
                    self.rewards[name] += -1.0 + self._refund(event["pull"] - 1)
                else:
                    self.rewards[name] -= self.pull_penalty
            elif event["type"] == "game_over":
                winner = event["winner"]
                self.rewards[self.possible_agents[winner]] += 1.0 + self._refund(self.game.pulls[winner])
        self._seen_events = len(self.game.events)

        if self.game.is_over:
            self.terminations = {a: True for a in self.agents}
            self.agent_selection = self.agents[0]
        else:
            self.agent_selection = self.possible_agents[self.game.current]
        self._accumulate_rewards()

    def _refund(self, survived_pulls: int) -> float:
        return self.pull_penalty * survived_pulls if self.refund else 0.0

    def render(self):
        g = self.game
        lines = [f"Runde {g.round_no}, Tischkarte {g.table_card}, am Zug: Spieler {g.current}"]
        for p in range(g.num_players):
            status = "lebt" if g.alive[p] else "raus"
            lines.append(f"  Spieler {p}: {status}, Abzüge {g.pulls[p]}, Hand {''.join(g.hands[p]) or '-'}")
        return "\n".join(lines)

    def close(self):
        pass


def env(**kwargs) -> LuegenBarEnv:
    """Fabrikfunktion im üblichen PettingZoo-Stil."""
    return LuegenBarEnv(**kwargs)
