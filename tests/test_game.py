"""Tests der Spielregeln, der Kodierung und der PettingZoo-Umgebung."""

import random

import numpy as np
import pytest
from pettingzoo.test import api_test

from luegenbar.bots import RULE_BOTS
from luegenbar.encoding import (
    CALL, MEMORY_SIZE, NUM_ACTIONS, OBS_SIZE, action_to_cards, apply_action, cards_to_action, legal_actions, obs_size,
    observe,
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


# ------------------------------------------------------------ Gedächtnis für Gegner

def test_memory_counts_public_events():
    """Das Gedächtnis zählt, was alle sehen: aufgedeckte Lügen und Rufe."""
    game = LiarsDeck(seed=3)
    game.table_card = "Q"
    liar = game.current
    _force_hand(game, liar, ["K", "K", "Q", "A", "A"])
    game.play(["K", "K"])
    caller = game.current
    assert game.plays_made[liar] == 1 and game.cards_claimed[liar] == 2
    assert game.call_chances[liar] == 0  # wer die Runde eröffnet, kann nicht anzweifeln
    game.call()
    assert game.shown_lies[liar] == 1 and game.shown_truths[liar] == 0
    assert game.calls_made[caller] == 1 and game.call_chances[caller] == 1
    # Das Gedächtnis bleibt über die Runde hinaus erhalten.
    assert game.round_no == 2 or game.is_over
    assert game.shown_lies[liar] == 1


def test_memory_observation_shape_and_bounds():
    for seed in range(100):
        game = LiarsDeck(seed=seed)
        rng = random.Random(seed)
        while not game.is_over:
            player = game.current
            obs = observe(game, player, memory=True)
            assert obs.shape == (obs_size(True),) == (OBS_SIZE + MEMORY_SIZE,)
            assert np.all(obs >= 0) and np.all(obs <= 1)
            # Die ersten 59 Zahlen sind dieselben wie ohne Gedächtnis.
            assert np.array_equal(obs[:OBS_SIZE], observe(game, player))
            apply_action(game, rng.choice(legal_actions(game, player)))


def test_memory_hides_other_hands():
    """Auch mit Gedächtnis sieht ein Spieler keine fremden Karten."""
    game = LiarsDeck(seed=9)
    rng = random.Random(9)
    for _ in range(12):  # ein paar Züge spielen, damit das Gedächtnis gefüllt ist
        if game.is_over:
            break
        apply_action(game, rng.choice(legal_actions(game, game.current)))
    if not game.is_over:
        player = game.current
        before = observe(game, player, memory=True).copy()
        other = game.next_with_cards(player)
        game.hands[other] = ["K"] * len(game.hands[other])
        assert np.array_equal(before, observe(game, player, memory=True))


def test_pettingzoo_api_with_memory():
    api_test(LuegenBarEnv(memory=True), num_cycles=200)


def test_training_with_memory_and_mixed_tables(tmp_path):
    """Ein Mini-Training mit Gedächtnis und Regelbots am Tisch läuft durch und lässt sich laden."""
    from luegenbar.agent import NFSPPlayer, load_agent
    from luegenbar.stats import play_game
    from luegenbar.train import train

    out = tmp_path / "mini.pt"
    train(
        episodes=6, eval_every=3, eval_games=4, seed=1, out=out, pull_penalty=0.25, log_path=tmp_path / "log.csv",
        memory=True, bots=["honest", "random"], bot_share=1.0,
        overrides={"q_replay_memory_init_size": 64, "min_buffer_size_to_learn": 64, "batch_size": 32, "q_batch_size": 32},
    )
    agent = load_agent(out)
    assert agent.memory is True and agent.meta["bots"] == ["honest", "random"]
    players = [NFSPPlayer(agent, seed=1)] + [bot(seed=2 + i) for i, bot in enumerate(RULE_BOTS)]
    assert play_game(players, seed=5).winner is not None
