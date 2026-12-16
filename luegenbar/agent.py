"""Der lernende Spieler: Neural Fictitious Self-Play (NFSP) aus RLCard.

NFSP (Heinrich & Silver, 2016) besteht aus zwei Netzen:

* Das Q-Netz (``_rl_agent``, ein DQN) lernt die *beste Antwort* auf die
  Gegner: Welcher Zug bringt in dieser Lage den höchsten erwarteten Gewinn?
* Das Policy-Netz (``policy_network``) lernt per überwachtem Lernen, wie das
  Q-Netz *im Durchschnitt* gespielt hat. Diese Durchschnittsstrategie ist das
  Ergebnis von NFSP. Sie ist gemischt, also schwer zu durchschauen.

Beim Training spielt der Agent meistens die Durchschnittsstrategie und mit
Wahrscheinlichkeit ``anticipatory_param`` die beste Antwort.

Diese Datei baut den Agenten, speichert und lädt ihn und stellt ihn als
Spieler mit derselben Schnittstelle wie die Regelbots bereit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from rlcard.agents import dqn_agent as _dqn_module
from rlcard.agents import nfsp_agent as _nfsp_module
from rlcard.agents.pettingzoo_agents import NFSPAgentPettingZoo
from rlcard.utils.utils import remove_illegal

from .bots import Bot
from .encoding import NUM_ACTIONS, legal_actions, obs_size, observe
from .game import LiarsDeck

# RLCard schreibt bei jedem Lernschritt eine Zeile in die Konsole. Das bremst
# und flutet das Protokoll, deshalb wird die Ausgabe in diesen Modulen abgeschaltet.
_dqn_module.print = lambda *args, **kwargs: None
_nfsp_module.print = lambda *args, **kwargs: None

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "nfsp.pt"

# Hyperparameter. Begründungen stehen in docs/ENTSCHEIDUNGEN.md.
DEFAULT_CONFIG = dict(
    hidden_layers_sizes=[128, 128],   # Policy-Netz
    q_mlp_layers=[128, 128],          # Q-Netz
    anticipatory_param=0.25,          # eta: Anteil "beste Antwort" im Training
    rl_learning_rate=1e-4,            # Lernrate des Q-Netzes
    sl_learning_rate=1e-3,
    batch_size=256,                   # Batch des Policy-Netzes
    q_batch_size=256,                 # Batch des Q-Netzes
    train_every=8,                    # Policy-Netz lernt alle 8 Entscheidungen
    q_train_every=8,                  # Q-Netz lernt alle 8 Entscheidungen
    reservoir_buffer_capacity=400_000,
    q_replay_memory_size=100_000,
    q_replay_memory_init_size=2_000,
    min_buffer_size_to_learn=2_000,
    q_update_target_estimator_every=1_000,  # Zielnetz alle 1.000 Lernschritte auffrischen
    q_discount_factor=0.99,
    q_epsilon_start=0.06,
    q_epsilon_end=0.0,
    q_epsilon_decay_steps=2_000_000,
)


def make_agent(memory: bool = False, **overrides) -> NFSPAgentPettingZoo:
    """Erzeugt einen untrainierten NFSP-Agenten für die Lügen-Bar.

    memory=True: Der Agent bekommt zusätzlich das Gedächtnis für Gegner (65 statt 59 Zahlen).
    """
    config = {**DEFAULT_CONFIG, **overrides}
    agent = NFSPAgentPettingZoo(
        num_actions=NUM_ACTIONS,
        state_shape=[obs_size(memory)],
        device=torch.device("cpu"),
        **config,
    )
    agent.memory = memory
    return agent


def save_agent(agent: NFSPAgentPettingZoo, path: Path | str = DEFAULT_MODEL, **meta) -> None:
    """Speichert die Gewichte beider Netze und die Netzgrößen."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy": agent.policy_network.state_dict(),
            "q": agent._rl_agent.q_estimator.qnet.state_dict(),
            "hidden_layers_sizes": agent.policy_network.mlp_layers[:-1],
            "q_mlp_layers": agent._rl_agent.q_estimator.mlp_layers,
            "memory": bool(getattr(agent, "memory", False)),
            "meta": meta,
        },
        path,
    )


def load_agent(path: Path | str = DEFAULT_MODEL) -> NFSPAgentPettingZoo:
    """Lädt einen gespeicherten Agenten zum Spielen (nicht zum Weitertrainieren)."""
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    agent = make_agent(
        memory=bool(data.get("memory", False)),  # ältere Modelle haben kein Gedächtnis
        hidden_layers_sizes=list(data["hidden_layers_sizes"]),
        q_mlp_layers=list(data["q_mlp_layers"]),
        reservoir_buffer_capacity=1,
        q_replay_memory_size=1,
    )
    agent.policy_network.load_state_dict(data["policy"])
    agent.policy_network.eval()
    agent._rl_agent.q_estimator.qnet.load_state_dict(data["q"])
    agent._rl_agent.q_estimator.qnet.eval()
    agent.meta = data.get("meta", {})
    return agent


class NFSPPlayer(Bot):
    """Der NFSP-Agent als Spieler am Tisch.

    mode="average"  spielt die gemischte Durchschnittsstrategie (Standard).
    mode="best"     spielt immer den Zug mit dem höchsten Q-Wert.
    """

    name = "Die KI"
    kind = "nfsp"

    def __init__(self, agent: NFSPAgentPettingZoo, mode: str = "average", seed: int | None = None):
        super().__init__(seed)
        self.agent = agent
        self.mode = mode
        self.np_rng = np.random.default_rng(seed)

    def action_probs(self, game: LiarsDeck, player: int) -> np.ndarray:
        """Wahrscheinlichkeit jeder Aktion laut Durchschnittsstrategie."""
        legal = legal_actions(game, player)
        probs = self.agent._act(observe(game, player, self.agent.memory))
        return remove_illegal(probs, legal)

    def q_values(self, game: LiarsDeck, player: int) -> np.ndarray:
        """Q-Werte aller Aktionen. Verbotene Aktionen haben den Wert -unendlich."""
        legal = legal_actions(game, player)
        state = {"obs": observe(game, player, self.agent.memory), "legal_actions": {a: None for a in legal}}
        return self.agent._rl_agent.predict(state)

    def choose(self, game: LiarsDeck, player: int) -> int:
        # Die Wahrscheinlichkeiten werden gemerkt, damit die Demo sie später zeigen kann.
        self.last_probs = self.action_probs(game, player)
        if self.mode == "best":
            return int(np.argmax(self.q_values(game, player)))
        return int(self.np_rng.choice(NUM_ACTIONS, p=self.last_probs))
