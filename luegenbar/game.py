"""Spielregeln der Lügen-Bar.

Die Regeln lehnen sich an den Modus "Liar's Deck" des Spiels Liar's Bar an:

* 20 Karten: 6 Könige (K), 6 Damen (Q), 6 Asse (A) und 2 Joker (J).
* Jede Runde bekommt jeder lebende Spieler 5 Karten. Eine Tischkarte (K, Q oder A)
  gibt vor, was gelegt werden soll. Joker zählen immer als Tischkarte.
* Wer am Zug ist, legt 1 bis 3 Karten verdeckt ab und behauptet damit, es seien
  Tischkarten. Oder er ruft "Lüge!" und zweifelt den Zug davor an.
* Nach "Lüge!" wird aufgedeckt. War eine falsche Karte dabei, verliert der Leger,
  sonst der Rufer. Der Verlierer muss ans Roulette.
* Roulette: Trommel mit 6 Kammern und einer Kugel. Jeder Verlust ist ein Abzug.
  Wer getroffen wird, scheidet aus. Der letzte Überlebende gewinnt.

Diese Datei kennt weder KI noch Oberfläche. Sie enthält nur die Regeln und ein
Ereignisprotokoll (``events``), aus dem Demo und Auswertung alles Weitere ableiten.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

RANKS = ("K", "Q", "A")
JOKER = "J"
DECK = [rank for rank in RANKS for _ in range(6)] + [JOKER] * 2
HAND_SIZE = 5
MAX_PLAY = 3
CHAMBERS = 6
# So viele Karten im Deck sind in einer Runde "echt": 6 Tischkarten + 2 Joker.
VALID_IN_DECK = 8


def is_valid(card: str, table_card: str) -> bool:
    """Eine Karte ist echt, wenn sie der Tischkarte entspricht oder ein Joker ist."""
    return card == table_card or card == JOKER


@dataclass
class Play:
    """Ein verdeckt gelegter Zug: wer hat welche Karten gelegt."""

    player: int
    cards: list[str]


class LiarsDeck:
    """Zustand und Regeln einer Partie.

    Wichtige Attribute:
        alive[p]      lebt Spieler p noch?
        pulls[p]      wie oft hat p schon abgedrückt?
        hands[p]      Karten von p in der laufenden Runde
        table_card    Tischkarte der laufenden Runde
        current       Spieler, der am Zug ist
        last_play     der letzte gelegte Zug (darauf bezieht sich "Lüge!")
        winner        Gewinner oder None, solange die Partie läuft
        events        Protokoll aller Ereignisse der Partie
    """

    def __init__(self, num_players: int = 4, seed: int | None = None):
        if not 2 <= num_players <= 4:
            raise ValueError("Die Lügen-Bar wird mit 2 bis 4 Spielern gespielt.")
        self.num_players = num_players
        self.rng = random.Random(seed)
        self.reset()

    # ------------------------------------------------------------------ Aufbau

    def reset(self) -> None:
        n = self.num_players
        self.alive = [True] * n
        self.pulls = [0] * n
        # Die Kugel liegt zufällig in einer der 6 Kammern. Dadurch steigt die
        # Trefferwahrscheinlichkeit mit jedem Abzug: 1/6, 1/5, 1/4, ...
        self._bullet = [self.rng.randint(1, CHAMBERS) for _ in range(n)]
        self.winner: int | None = None
        self.round_no = 0
        self.events: list[dict] = []
        # Öffentliches Gedächtnis der Partie. Es bleibt über alle Runden erhalten und
        # enthält nur, was jeder am Tisch mitzählen kann.
        self.plays_made = [0] * n      # wie oft hat jeder gelegt?
        self.cards_claimed = [0] * n   # wie viele Karten hat jeder insgesamt angesagt?
        self.call_chances = [0] * n    # wie oft hätte jeder freiwillig anzweifeln können?
        self.calls_made = [0] * n      # wie oft hat er es getan?
        self.shown_lies = [0] * n      # aufgedeckte Züge, die gelogen waren
        self.shown_truths = [0] * n    # aufgedeckte Züge, die ehrlich waren
        self._start_round(self.rng.randrange(n))

    def _start_round(self, starter: int) -> None:
        self.round_no += 1
        deck = DECK[:]
        self.rng.shuffle(deck)
        self.hands: list[list[str]] = [[] for _ in range(self.num_players)]
        for p in range(self.num_players):
            if self.alive[p]:
                self.hands[p] = sorted(deck[:HAND_SIZE])
                deck = deck[HAND_SIZE:]
        self.table_card = self.rng.choice(RANKS)
        self.last_play: Play | None = None
        # Zählung für die laufende Runde: wie viele Karten hat jeder behauptet
        # und wie viele davon waren echt bzw. falsch (das weiß nur der Spieler selbst).
        self.claimed = [0] * self.num_players
        self.valid_played = [0] * self.num_players
        self.invalid_played = [0] * self.num_players
        self.current = starter
        self.events.append(
            {"type": "round_start", "round": self.round_no, "table": self.table_card, "starter": starter}
        )

    # ----------------------------------------------------------------- Abfragen

    @property
    def is_over(self) -> bool:
        return self.winner is not None

    def players_with_cards(self) -> list[int]:
        return [p for p in range(self.num_players) if self.alive[p] and self.hands[p]]

    def can_call(self) -> bool:
        """"Lüge!" geht nur, wenn in dieser Runde schon jemand gelegt hat."""
        return self.last_play is not None and not self.is_over

    def must_call(self) -> bool:
        """Wer als Einziger noch Karten hat, muss den letzten Zug anzweifeln."""
        return self.can_call() and self.players_with_cards() == [self.current]

    def count_valid(self, player: int) -> int:
        return sum(is_valid(card, self.table_card) for card in self.hands[player])

    def next_with_cards(self, player: int) -> int | None:
        """Nächster Spieler im Uhrzeigersinn, der noch Karten hat (nicht ``player`` selbst)."""
        for step in range(1, self.num_players):
            p = (player + step) % self.num_players
            if self.alive[p] and self.hands[p]:
                return p
        return None

    # --------------------------------------------------------------------- Züge

    def play(self, cards: list[str]) -> None:
        """Der Spieler am Zug legt ``cards`` verdeckt ab."""
        if self.is_over:
            raise ValueError("Die Partie ist vorbei.")
        if self.must_call():
            raise ValueError("Dieser Spieler muss 'Lüge!' rufen.")
        if not 1 <= len(cards) <= MAX_PLAY:
            raise ValueError("Es müssen 1 bis 3 Karten gelegt werden.")
        player = self.current
        hand = self.hands[player][:]
        for card in cards:
            if card not in hand:
                raise ValueError(f"Karte {card} ist nicht auf der Hand.")
            hand.remove(card)
        self.hands[player] = hand

        if self.last_play is not None:
            self.call_chances[player] += 1  # hätte anzweifeln können, hat aber gelegt
        self.plays_made[player] += 1
        self.cards_claimed[player] += len(cards)

        n_valid = sum(is_valid(card, self.table_card) for card in cards)
        self.claimed[player] += len(cards)
        self.valid_played[player] += n_valid
        self.invalid_played[player] += len(cards) - n_valid
        self.last_play = Play(player, list(cards))
        self.events.append(
            {
                "type": "play",
                "round": self.round_no,
                "player": player,
                "count": len(cards),
                "cards": list(cards),
                "lie": n_valid < len(cards),
            }
        )
        nxt = self.next_with_cards(player)
        # Durch die Pflicht zum Anzweifeln hat immer noch ein anderer Spieler Karten.
        assert nxt is not None, "Nach einem Zug muss ein anderer Spieler an der Reihe sein."
        self.current = nxt

    def call(self) -> None:
        """Der Spieler am Zug ruft "Lüge!" auf den letzten gelegten Zug."""
        if not self.can_call():
            raise ValueError("Es gibt keinen Zug, der angezweifelt werden kann.")
        caller = self.current
        target = self.last_play.player
        lie = any(not is_valid(card, self.table_card) for card in self.last_play.cards)
        loser = target if lie else caller
        if not self.must_call():  # ein erzwungener Ruf sagt nichts über den Spieler
            self.call_chances[caller] += 1
            self.calls_made[caller] += 1
        if lie:
            self.shown_lies[target] += 1
        else:
            self.shown_truths[target] += 1
        self.events.append(
            {
                "type": "call",
                "round": self.round_no,
                "player": caller,
                "target": target,
                "cards": list(self.last_play.cards),
                "lie": lie,
                "loser": loser,
                "forced": self.must_call(),
            }
        )
        self._roulette(loser)

    def _roulette(self, player: int) -> None:
        self.pulls[player] += 1
        dead = self.pulls[player] == self._bullet[player]
        if dead:
            self.alive[player] = False
        self.events.append(
            {"type": "roulette", "round": self.round_no, "player": player, "pull": self.pulls[player], "dead": dead}
        )
        survivors = [p for p in range(self.num_players) if self.alive[p]]
        if len(survivors) == 1:
            self.winner = survivors[0]
            self.hands = [[] for _ in range(self.num_players)]
            self.events.append({"type": "game_over", "winner": self.winner})
            return
        # Die nächste Runde eröffnet der Verlierer, sofern er überlebt hat.
        starter = player
        while not self.alive[starter]:
            starter = (starter + 1) % self.num_players
        self._start_round(starter)


def death_chance(pulls_so_far: int) -> float:
    """Trefferwahrscheinlichkeit beim nächsten Abzug nach ``pulls_so_far`` Abzügen."""
    return 1.0 / (CHAMBERS - pulls_so_far)
