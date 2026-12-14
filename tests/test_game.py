"""Tests der Spielregeln, der Kodierung und der PettingZoo-Umgebung."""

import random

import numpy as np
import pytest
from pettingzoo.test import api_test

from luegenbar.bots import RULE_BOTS
from luegenbar.encoding import (
    CALL, NUM_ACTIONS, OBS_SIZE, action_to_cards, apply_action, cards_to_action, legal_actions, observe,
)
from luegenbar.env import LuegenBarEnv
from luegenbar.game import DECK, HAND_SIZE, LiarsDeck, death_chance, is_valid


def test_deck_has_20_cards():
    assert len(DECK) == 20
    assert DECK.count("K") == DECK.count("Q") == DECK.count("A") == 6
    assert DECK.count("J") == 2


def test_round_start_deals_five_cards_each():
    game = LiarsDeck(seed=1)
    assert all(len(hand) == HAND_SIZE for hand in game.hands)
    assert game.table_card in "KQA"
    assert not game.can_call()


def test_first_player_cannot_call():
    game = LiarsDeck(seed=2)
    assert CALL not in legal_actions(game, game.current)
    with pytest.raises(ValueError):
        game.call()


def _force_hand(game, player, cards):
    game.hands[player] = list(cards)


def test_caught_liar_goes_to_roulette():
    game = LiarsDeck(seed=3)
    game.table_card = "Q"
    liar = game.current
    _force_hand(game, liar, ["K", "K", "Q", "A", "A"])
    game.play(["K"])
    caller = game.current
    game.call()
    call = next(e for e in game.events if e["type"] == "call")
    assert call["lie"] and call["loser"] == liar and call["player"] == caller
    assert game.pulls[liar] == 1 and game.pulls[caller] == 0


def test_wrong_accusation_punishes_caller():
    game = LiarsDeck(seed=4)
    game.table_card = "Q"
    honest = game.current
    _force_hand(game, honest, ["Q", "J", "K", "A", "A"])
    game.play(["Q", "J"])  # Joker zählt als Tischkarte
    caller = game.current
    game.call()
    assert game.pulls[caller] == 1 and game.pulls[honest] == 0


def test_cannot_play_cards_not_in_hand():
    game = LiarsDeck(seed=5)
    _force_hand(game, game.current, ["K", "K", "K", "K", "K"])
    with pytest.raises(ValueError):
        game.play(["A"])
    with pytest.raises(ValueError):
        game.play(["K", "K", "K", "K"])


def test_last_player_with_cards_must_call():
    game = LiarsDeck(num_players=2, seed=6)
    a = game.current
    game.play(game.hands[a][:3])
    b = game.current
    game.play(game.hands[b][:3])
    game.play(game.hands[a][:2])  # a hat jetzt keine Karten mehr
    assert game.current == b and game.must_call()
    assert legal_actions(game, b) == [CALL]
    with pytest.raises(ValueError):
        game.play(game.hands[b][:1])


def test_death_chance_rises():
    assert death_chance(0) == pytest.approx(1 / 6)
    assert death_chance(5) == pytest.approx(1.0)


def test_sixth_pull_is_always_fatal():
    game = LiarsDeck(seed=7)
    assert all(1 <= bullet <= 6 for bullet in game._bullet)


def test_action_card_roundtrip():
    game = LiarsDeck(seed=8)
    player = game.current
    for action in legal_actions(game, player):
        if action == CALL:
            continue
        cards = action_to_cards(game, player, action)
        assert cards_to_action(cards, game.table_card) == action
        assert sum(is_valid(c, game.table_card) for c in cards) <= game.count_valid(player)


def test_random_games_always_finish_with_one_winner():
    rng = random.Random(0)
    for seed in range(300):
        game = LiarsDeck(seed=seed)
        steps = 0
        while not game.is_over:
            player = game.current
            legal = legal_actions(game, player)
            assert legal, "Der Spieler am Zug braucht mindestens eine erlaubte Aktion."
            obs = observe(game, player)
            assert obs.shape == (OBS_SIZE,) and np.all(obs >= 0) and np.all(obs <= 1)
            apply_action(game, rng.choice(legal))
            steps += 1
            assert steps < 2000
        assert sum(game.alive) == 1 and game.alive[game.winner]
        # Niemand drückt öfter als sechsmal ab.
        assert max(game.pulls) <= 6


def test_rule_bots_only_choose_legal_actions():
    for seed in range(200):
        game = LiarsDeck(seed=seed)
        bots = [cls(seed=seed) for cls in RULE_BOTS] + [RULE_BOTS[seed % 3](seed=seed + 1)]
        while not game.is_over:
            player = game.current
            action = bots[player].choose(game, player)
            assert action in legal_actions(game, player)
            apply_action(game, action)


def test_observation_hides_other_hands():
    """Zwei Lagen, die sich nur in fremden Karten unterscheiden, sehen gleich aus."""
    game = LiarsDeck(seed=9)
    player = game.current
    before = observe(game, player).copy()
    other = (player + 1) % 4
    game.hands[other] = ["K"] * 5 if game.hands[other] != ["K"] * 5 else ["A"] * 5
    assert np.array_equal(before, observe(game, player))


def test_pettingzoo_api():
    api_test(LuegenBarEnv(), num_cycles=200)


def test_env_rewards_sum():
    env = LuegenBarEnv()
    env.reset(seed=11)
    rng = random.Random(1)
    totals = {a: 0.0 for a in env.possible_agents}
    for agent in env.agent_iter():
        obs, reward, done, _, _ = env.last()
        totals[agent] += reward
        action = None if done else rng.choice(list(np.flatnonzero(obs["action_mask"])))
        env.step(action)
    # Ein Gewinner (+1), drei Ausgeschiedene (-1).
    assert sorted(totals.values()) == [-1.0, -1.0, -1.0, 1.0]
    assert NUM_ACTIONS == 10


def test_refund_keeps_total_reward():
    """Mit Rückzahlung ist die Summe der Belohnungen wieder genau +1 oder -1."""
    env = LuegenBarEnv(pull_penalty=0.25, refund=True)
    rng = random.Random(2)
    for seed in range(30):
        env.reset(seed=seed)
        totals = {a: 0.0 for a in env.possible_agents}
        for agent in env.agent_iter():
            obs, reward, done, _, _ = env.last()
            totals[agent] += reward
            env.step(None if done else rng.choice(list(np.flatnonzero(obs["action_mask"]))))
        assert sorted(round(v, 6) for v in totals.values()) == [-1.0, -1.0, -1.0, 1.0]
