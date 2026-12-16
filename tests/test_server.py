"""Tests der Demo-Schnittstelle: ganze Partien über die API spielen."""

import random

from fastapi.testclient import TestClient

from luegenbar.server import create_app


def _client(tmp_path, seed=0):
    # Ohne Modell zieht die "KI" zufällig. Für die Schnittstelle ist das egal.
    app = create_app(model_path=tmp_path / "kein_modell.pt", seed=seed, stats_file=tmp_path / "stats.json")
    return TestClient(app)


def test_full_games_via_api(tmp_path):
    client = _client(tmp_path)
    rng = random.Random(0)
    for _ in range(25):
        data = client.post("/api/new").json()
        steps = 0
        while not data["state"]["over"]:
            state = data["state"]
            if not state["your_turn"]:
                # Der Besucher ist ausgeschieden: Der Server spielt die Partie selbst zu Ende.
                raise AssertionError("Server muss bis zum Zug des Besuchers oder zum Ende spielen.")
            if state["must_call"] or (state["can_call"] and rng.random() < 0.3):
                data = client.post("/api/action", json={"type": "call"}).json()
            else:
                n = rng.randint(1, min(3, len(state["hand"])))
                cards = rng.sample(range(len(state["hand"])), n)
                data = client.post("/api/action", json={"type": "play", "cards": cards}).json()
            steps += 1
            assert steps < 500
        confession = data["state"]["confession"]
        assert len(confession["players"]) == 4
        assert sum(p["wins"] for p in confession["players"]) == 1
    assert client.get("/api/info").json()["stats"]["games"] == 25


def test_hidden_cards_are_not_leaked(tmp_path):
    client = _client(tmp_path, seed=3)
    data = client.post("/api/new").json()
    for event in data["events"]:
        if event["type"] == "play" and event["player"] != 0:
            assert "cards" not in event and "lie" not in event
    assert data["state"]["confession"] is None or data["state"]["over"]


def test_invalid_actions_are_rejected(tmp_path):
    client = _client(tmp_path, seed=1)
    assert client.post("/api/action", json={"type": "call"}).status_code == 404  # keine Partie
    data = client.post("/api/new").json()
    assert client.post("/api/action", json={"type": "play", "cards": []}).status_code == 400
    assert client.post("/api/action", json={"type": "play", "cards": [0, 0]}).status_code == 400
    assert client.post("/api/action", json={"type": "play", "cards": [9]}).status_code == 400
    if not data["state"]["can_call"]:
        assert client.post("/api/action", json={"type": "call"}).status_code == 400


def test_confession_shows_memory_only_for_memory_model(tmp_path):
    """Die Beichte zeigt das Gedächtnis der KI nur, wenn das Modell eines hat."""
    import random

    from luegenbar.agent import NFSPPlayer, make_agent
    from luegenbar.bots import RandomBot
    from luegenbar.server import Session

    plain = Session(lambda s: RandomBot(seed=s), random.Random(1))
    assert plain.memory_about_human() is None

    agent = make_agent(memory=True)
    session = Session(lambda s: NFSPPlayer(agent, "average", seed=s), random.Random(1))
    memory = session.memory_about_human()
    assert memory == {"shown_lies": 0, "shown": 0, "calls": 0, "call_chances": 0}
