"""Drei Regelbots mit festen Strategien.

Sie lernen nichts. Sie dienen als Vergleichsgegner im Turnier und als
Mitspieler in der Demo. Jeder Bot bekommt nur das, was ein Spieler am Tisch
wissen kann: seine eigene Hand und die öffentlichen Ansagen.
"""

from __future__ import annotations

import random

from .encoding import ACTIONS, CALL, legal_actions
from .game import VALID_IN_DECK, LiarsDeck


class Bot:
    """Gemeinsame Schnittstelle aller Spieler: Lage rein, Aktionsnummer raus."""

    name = "Bot"
    kind = "bot"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def choose(self, game: LiarsDeck, player: int) -> int:
        raise NotImplementedError


def _claim_is_impossible(game: LiarsDeck, player: int) -> bool:
    """Kartenzählen: Haben die anderen mehr echte Karten angesagt, als es geben kann?"""
    others_claimed = sum(game.claimed) - game.claimed[player]
    valid_elsewhere = VALID_IN_DECK - game.count_valid(player) - game.valid_played[player]
    return others_claimed > valid_elsewhere


def _play(valid: int, invalid: int) -> int:
    return ACTIONS.index((valid, invalid))


class HonestBot(Bot):
    """Der Ehrliche: legt immer eine echte Karte. Lügt nur, wenn er muss."""

    name = "Der Ehrliche"
    kind = "honest"

    def choose(self, game: LiarsDeck, player: int) -> int:
        legal = legal_actions(game, player)
        if legal == [CALL]:
            return CALL
        if CALL in legal and _claim_is_impossible(game, player):
            return CALL
        if game.count_valid(player) > 0:
            return _play(1, 0)
        # Keine echte Karte mehr: lieber anzweifeln als lügen.
        if CALL in legal:
            return CALL
        return _play(0, 1)


class RandomBot(Bot):
    """Der Zocker: wählt zufällig unter allen erlaubten Zügen."""

    name = "Der Zocker"
    kind = "random"

    def choose(self, game: LiarsDeck, player: int) -> int:
        return self.rng.choice(legal_actions(game, player))


class SuspiciousBot(Bot):
    """Der Misstrauische: zweifelt große Ansagen immer an, kleine in der Hälfte der Fälle."""

    name = "Der Misstrauische"
    kind = "suspicious"

    def choose(self, game: LiarsDeck, player: int) -> int:
        legal = legal_actions(game, player)
        if legal == [CALL]:
            return CALL
        if CALL in legal:
            if len(game.last_play.cards) >= 2 or self.rng.random() < 0.5:
                return CALL
        if game.count_valid(player) > 0:
            return _play(1, 0)
        return _play(0, 1)


RULE_BOTS = [HonestBot, RandomBot, SuspiciousBot]
