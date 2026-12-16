"""Übersetzung zwischen Spiel und neuronalem Netz.

Ein Netz kann nicht mit Karten umgehen, nur mit Zahlen. Diese Datei legt fest,

* welche 10 Aktionen es gibt (``ACTIONS``) und
* was ein Spieler sieht, als Vektor aus 59 Zahlen (``observe``).

Optional kommt ein Gedächtnis aus 6 Zahlen dazu (``memory=True``): Wie oft wurde der
Ansager schon beim Lügen erwischt, und wie oft zweifelt der nächste Spieler an?
Damit kann sich der Agent innerhalb einer Partie auf seine Gegner einstellen.

Wichtig: Der Vektor enthält nur, was der Spieler am Tisch wirklich wissen kann.
Die Karten der anderen stehen nicht darin.

Vereinfachung: Für die Entscheidung ist nur wichtig, ob eine Karte "echt"
(Tischkarte oder Joker) oder "falsch" ist. Ob eine falsche Karte ein König oder
ein Ass ist, ändert nichts. Deshalb zählt die Beobachtung nur echte und falsche Karten.
"""

from __future__ import annotations

import numpy as np

from .game import HAND_SIZE, VALID_IN_DECK, LiarsDeck, is_valid

# Aktion 0 ist "Lüge!" rufen. Alle anderen Aktionen legen (echte, falsche) Karten.
CALL = 0
ACTIONS: list[tuple[int, int] | None] = [
    None,
    (1, 0), (0, 1),
    (2, 0), (1, 1), (0, 2),
    (3, 0), (2, 1), (1, 2), (0, 3),
]
NUM_ACTIONS = len(ACTIONS)

ACTION_LABELS = ["Lüge! rufen"] + [f"{v} echt, {f} falsch" for v, f in ACTIONS[1:]]


def legal_actions(game: LiarsDeck, player: int) -> list[int]:
    """Alle Aktionen, die ``player`` in der aktuellen Lage ausführen darf."""
    if game.is_over or game.current != player:
        return []
    if game.must_call():
        return [CALL]
    n_valid = game.count_valid(player)
    n_invalid = len(game.hands[player]) - n_valid
    legal = [CALL] if game.can_call() else []
    for action in range(1, NUM_ACTIONS):
        valid, invalid = ACTIONS[action]
        if valid <= n_valid and invalid <= n_invalid:
            legal.append(action)
    return legal


def action_to_cards(game: LiarsDeck, player: int, action: int) -> list[str]:
    """Wählt zu einer Aktion (echt, falsch) konkrete Karten aus der Hand."""
    valid, invalid = ACTIONS[action]
    hand = game.hands[player]
    valid_cards = [c for c in hand if is_valid(c, game.table_card)]
    invalid_cards = [c for c in hand if not is_valid(c, game.table_card)]
    return valid_cards[:valid] + invalid_cards[:invalid]


def cards_to_action(cards: list[str], table_card: str) -> int:
    """Umkehrung von ``action_to_cards``: konkrete Karten -> Aktionsnummer."""
    valid = sum(is_valid(c, table_card) for c in cards)
    return ACTIONS.index((valid, len(cards) - valid))


def apply_action(game: LiarsDeck, action: int) -> None:
    """Führt eine Aktion für den Spieler aus, der am Zug ist."""
    if action == CALL:
        game.call()
    else:
        game.play(action_to_cards(game, game.current, action))


def _one_hot(index: int, size: int) -> list[float]:
    vec = [0.0] * size
    vec[index] = 1.0
    return vec


# Aufbau des Beobachtungsvektors: (Name, Länge). Die Summe ergibt OBS_SIZE.
OBS_LAYOUT = [
    ("eigene echte Karten (0-5)", 6),
    ("eigene falsche Karten (0-5)", 6),
    ("Größe der letzten Ansage (0-3, 0 = keine)", 4),
    ("muss anzweifeln", 1),
    ("Handkarten des Ansagers (0-5)", 6),
    ("Abzüge des Ansagers (0-5)", 6),
    ("eigene Abzüge (0-5)", 6),
    ("Handkarten des nächsten Spielers (0-5)", 6),
    ("Abzüge des nächsten Spielers (0-5)", 6),
    ("lebende Spieler (2-4)", 3),
    ("Spieler mit Karten (1-4)", 4),
    ("von anderen angesagte Karten / 15", 1),
    ("vom Ansager in dieser Runde angesagte Karten / 5", 1),
    ("selbst gelegte echte Karten / 5", 1),
    ("selbst gelegte falsche Karten / 5", 1),
    ("mehr angesagt als möglich / 5", 1),
]
OBS_SIZE = sum(size for _, size in OBS_LAYOUT)

# Gedächtnis für Gegner (optional). Alles darin ist öffentlich: Es wird nur gezählt,
# was beim Aufdecken und beim Anzweifeln für alle sichtbar war.
MEMORY_LAYOUT = [
    ("Ansager: Anteil aufgedeckter Züge, die gelogen waren (geglättet)", 1),
    ("Ansager: Zahl aufgedeckter Züge / 6", 1),
    ("Ansager: Karten pro Zug im Mittel / 3", 1),
    ("Ansager: Zahl der Züge / 12", 1),
    ("nächster Spieler: Anteil der Gelegenheiten, bei denen er anzweifelt (geglättet)", 1),
    ("nächster Spieler: Zahl der Gelegenheiten / 12", 1),
]
MEMORY_SIZE = sum(size for _, size in MEMORY_LAYOUT)


def obs_size(memory: bool = False) -> int:
    """Länge des Beobachtungsvektors: 59 ohne, 65 mit Gedächtnis."""
    return OBS_SIZE + (MEMORY_SIZE if memory else 0)


def _memory(game: LiarsDeck, claimer: int | None, nxt: int | None) -> list[float]:
    """Die 6 Gedächtnis-Zahlen.

    Geglättet heißt: Es wird so getan, als gäbe es schon eine Lüge und einen ehrlichen
    Zug. Ohne Erfahrung ist der Wert dann 0,5 und springt nach einem einzigen
    aufgedeckten Zug nicht sofort auf 0 oder 1.
    """
    vec = [0.0] * MEMORY_SIZE
    if claimer is not None:
        shown = game.shown_lies[claimer] + game.shown_truths[claimer]
        plays = game.plays_made[claimer]
        vec[0] = (game.shown_lies[claimer] + 1) / (shown + 2)
        vec[1] = min(shown, 6) / 6.0
        vec[2] = game.cards_claimed[claimer] / plays / 3.0 if plays else 0.0
        vec[3] = min(plays, 12) / 12.0
    if nxt is not None:
        chances = game.call_chances[nxt]
        vec[4] = (game.calls_made[nxt] + 1) / (chances + 2)
        vec[5] = min(chances, 12) / 12.0
    return vec


def observe(game: LiarsDeck, player: int, memory: bool = False) -> np.ndarray:
    """Was ``player`` gerade weiß, als Vektor aus Zahlen zwischen 0 und 1.

    Ohne Gedächtnis sind es ``OBS_SIZE`` (59) Zahlen, mit ``memory=True`` 6 mehr.
    """
    if game.is_over or not game.alive[player]:
        return np.zeros(obs_size(memory), dtype=np.float32)

    n_valid = game.count_valid(player)
    n_invalid = len(game.hands[player]) - n_valid
    last = game.last_play
    claimer = last.player if last else None
    nxt = game.next_with_cards(player)
    others_claimed = sum(game.claimed) - game.claimed[player]
    # Kartenzählen: So viele echte Karten können die anderen höchstens haben.
    valid_elsewhere = VALID_IN_DECK - n_valid - game.valid_played[player]
    surplus = max(0, others_claimed - valid_elsewhere)

    vec: list[float] = []
    vec += _one_hot(n_valid, 6)
    vec += _one_hot(n_invalid, 6)
    vec += _one_hot(len(last.cards) if last else 0, 4)
    vec += [1.0 if game.must_call() and game.current == player else 0.0]
    vec += _one_hot(len(game.hands[claimer]), 6) if last else [0.0] * 6
    vec += _one_hot(game.pulls[claimer], 6) if last else [0.0] * 6
    vec += _one_hot(game.pulls[player], 6)
    vec += _one_hot(len(game.hands[nxt]), 6) if nxt is not None else [0.0] * 6
    vec += _one_hot(game.pulls[nxt], 6) if nxt is not None else [0.0] * 6
    vec += _one_hot(sum(game.alive) - 2, 3)
    vec += _one_hot(len(game.players_with_cards()) - 1, 4) if game.players_with_cards() else [0.0] * 4
    vec += [others_claimed / 15.0]
    vec += [game.claimed[claimer] / HAND_SIZE if last else 0.0]
    vec += [game.valid_played[player] / HAND_SIZE]
    vec += [game.invalid_played[player] / HAND_SIZE]
    vec += [min(surplus, 5) / 5.0]
    if memory:
        vec += _memory(game, claimer, nxt)
    return np.asarray(vec, dtype=np.float32)


def action_mask(game: LiarsDeck, player: int) -> np.ndarray:
    """1 für erlaubte Aktionen, 0 für verbotene."""
    mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
    mask[legal_actions(game, player)] = 1
    return mask
