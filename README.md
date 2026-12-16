# Die Lügen-Bar

**Kann eine KI besser lügen als du?** Ein Bluff-Kartenspiel für vier Spieler, in dem ein Mensch gegen einen selbst trainierten Reinforcement-Learning-Agenten und zwei Regelbots spielt. Der Agent lernt mit Neural Fictitious Self-Play (NFSP) und merkt sich, wie seine Gegner spielen.

Semesterprojekt im Modul *Advances in Intelligent Systems*, Studiengang DAISY, Hochschule Düsseldorf, WiSe 2026/27. Gezeigt auf der KI-Con am 11.01.2027.

![Die Demo im Browser](docs/demo.jpg)

## Die Idee

Bluffen ist für lernende Systeme schwer: Kein Spieler sieht die Karten der anderen, und wer immer gleich handelt, wird durchschaut. Eine gute Strategie muss deshalb *gemischt* sein, also manchmal lügen und manchmal nicht.

Das Projekt beantwortet zwei Fragen:

1. Lernt ein Agent, der nur gegen sich selbst spielt, eine Strategie, die gegen feste Regelstrategien besteht?
2. Was bringt es, wenn er sich merken kann, wie seine Gegner spielen?

### Die Regeln

- 20 Karten: 6 Könige, 6 Damen, 6 Asse, 2 Joker. Jeder der vier Spieler bekommt 5 Karten.
- Eine **Tischkarte** sagt, was gelegt werden soll (König, Dame oder Ass). Joker zählen immer.
- Wer am Zug ist, legt 1 bis 3 Karten **verdeckt** und behauptet, es seien Tischkarten. Oder er ruft **„Lüge!“** und zweifelt den Zug davor an.
- Nach „Lüge!“ wird aufgedeckt. War eine falsche Karte dabei, verliert der Leger, sonst der Rufer.
- Der Verlierer drückt am **Roulette** ab: sechs Kammern, eine Kugel. Das Risiko steigt mit jedem Abzug.
- Wer als Letzter übrig bleibt, gewinnt.

Die Regeln lehnen sich an den Modus „Liar's Deck“ des Spiels *Liar's Bar* an. Code, Grafik und Oberfläche sind eigene Arbeit.

## Ergebnisse

Gemessen mit 20.000 Partien pro Tisch. Bei vier gleich starken Spielern wären es 25 %. Haupttisch heißt: der Agent gegen die drei Regelbots.

| Variante | Gedächtnis | Training | Gewinnrate am Haupttisch | 95-%-Intervall |
| --- | --- | --- | --- | --- |
| G | nein | nur Self-Play (beste Einstellung der Studie) | 25,0 % | 24,4 bis 25,7 |
| F | nein | nur Self-Play | 23,5 % | 22,9 bis 24,1 |
| J | ja | nur Self-Play | 25,8 % | 25,2 bis 26,4 |
| K | nein | gemischt, alle drei Bots | 28,4 % | 27,8 bis 29,1 |
| N | nein | gemischt, ohne den Misstrauischen | 25,7 % | 25,1 bis 26,3 |
| **L** | **ja** | **gemischt, alle drei Bots** | **49,4 %** | **48,7 bis 50,1** |
| M | ja | gemischt, ohne den Misstrauischen | 38,5 % | 37,9 bis 39,2 |

- **Nur Self-Play reicht hier nicht.** Der beste Agent ohne Gedächtnis liegt genau auf Zufallsniveau.
- **Erst beides zusammen bringt den Sprung.** Gedächtnis allein oder gemischte Trainingstische allein ändern wenig.
- **Der Agent stellt sich auf Gegner ein.** Gegen drei Misstrauische lügt er in 26 % seiner Züge, gegen drei Zocker in 47 %.
- **Ein unbekannter Gegner bleibt schwer.** Variante M hat den Misstrauischen im Training nie gesehen. Gegen drei davon gewinnt sie 19,4 %, Variante L gewinnt 60,2 %.

In der Demo spielt Variante L.

![Turnier der Variante L](results/turnier.png)

![Training mit und ohne Gedächtnis](results/gedaechtnis.png)

Alle Zahlen stehen in `results/turnier.json` (Variante L) und `results/vergleich.json` (alle Varianten). Die Wiederholung von K und L steht in `results/wiederholung.json`.

## Schnellstart

Voraussetzungen: Python 3.12, etwa 1 GB Speicherplatz (vor allem für PyTorch). Getestet auf macOS (Apple Silicon). Eine Grafikkarte ist nicht nötig.

```bash
git clone https://github.com/Azad132/L-gen_bar.git
cd L-gen_bar
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Demo starten** (das trainierte Modell `models/nfsp.pt` liegt im Repository):

```bash
python -m luegenbar.server
```

Der Browser öffnet sich unter http://127.0.0.1:8000. Die Demo läuft komplett offline.

**Alles selbst nachvollziehen:**

```bash
python -m pytest                                  # Tests (ca. 5 Sekunden)
python -m luegenbar.train --memory --bots honest,random,suspicious   # Training (ca. 66 Minuten auf einem Kern)
python -m luegenbar.tournament --games 20000      # Turnier (ca. 5 Minuten auf 6 Kernen)
python -m luegenbar.plots                         # Diagramme nach results/
./scripts/hyperparameter_studie.sh                # Studie 1: Einstellungen (neun Läufe, ca. 90 Minuten auf 9 Kernen)
./scripts/gedaechtnis_studie.sh                  # Studie 2: Gedächtnis (ca. 2,5 Stunden auf 5 Kernen)
```

## Am Stand (KI-Con)

1. Laptop ans Netzteil, Energiesparen aus, Browser im Vollbild (`F11` oder `Ctrl+Cmd+F`).
2. `python -m luegenbar.server` starten. Internet ist nicht nötig.
3. Die Tagesstatistik (Mensch gegen KI) steht in `results/demo_statistik.json`. Für einen frischen Tag die Datei löschen.
4. Bedienung: Karten anklicken oder Tasten `1` bis `5`, `Enter` legt, `L` ruft „Lüge!“. Eine Partie dauert zwei bis fünf Minuten.
5. Falls der Browser hängt: Seite neu laden und eine neue Partie starten.

## Aufbau

```
luegenbar/
  game.py         Spielregeln und Ereignisprotokoll (ohne KI, ohne Oberfläche)
  encoding.py     Übersetzung Spiel <-> Netz: 10 Aktionen, Beobachtung aus 59 Zahlen (65 mit Gedächtnis)
  env.py          PettingZoo-Umgebung (AEC) mit Belohnungen
  bots.py         drei Regelbots: der Ehrliche, der Zocker, der Misstrauische
  agent.py        NFSP-Agent aus RLCard: bauen, speichern, laden, als Spieler nutzen
  train.py        Training: Self-Play, auf Wunsch mit Gedächtnis und gemischten Tischen
  stats.py        Partien spielen, Kennzahlen zählen, Konfidenzintervalle
  tournament.py   Turnier mit vier Arten von Tischen
  compare.py      mehrere Modelle im selben Turnier vergleichen
  plots.py        Diagramme
  server.py       Demo-Server (FastAPI)
  static/         Oberfläche der Demo (eine HTML-Datei, ohne externe Abhängigkeiten)
models/nfsp.pt    das trainierte Modell der Demo (Variante L)
models/nfsp_selfplay.pt   bestes Modell ohne Gedächtnis (Variante G), zum Vergleich
results/          Lernkurve, Turnierergebnisse, Diagramme, Hyperparameter-Studie
tests/            Tests für Regeln, Umgebung und Demo-Schnittstelle
docs/             Entscheidungen, Vorbereitung auf das Fachgespräch, Mini-Paper, Poster
scripts/          die beiden Studien und der QR-Code
```

Datenfluss beim Training: `train.py` setzt vier Kopien des Agenten an einen Tisch in `env.py`. Bei gemischten Tischen ersetzen in der Hälfte der Partien ein oder zwei Regelbots je eine Kopie. `env.py` fragt `game.py` nach den Regeln und `encoding.py` nach der Beobachtung. Jede Entscheidung geht als Übergang an den NFSP-Agenten in `agent.py`.

## Wie der Agent lernt

NFSP (Heinrich & Silver, 2016) nutzt zwei Netze:

- Das **Q-Netz** (ein DQN) lernt die *beste Antwort* auf die Gegner.
- Das **Policy-Netz** lernt per überwachtem Lernen, wie das Q-Netz *im Durchschnitt* gespielt hat. Diese Durchschnittsstrategie ist das Ergebnis. Sie würfelt ihre Züge aus, statt in derselben Lage immer gleich zu handeln.

Vor jeder Trainingspartie würfelt jeder Sitz: mit Wahrscheinlichkeit η spielt er die beste Antwort, sonst die Durchschnittsstrategie. Mehr dazu in [docs/FACHGESPRAECH.md](docs/FACHGESPRAECH.md), die Begründung aller Entscheidungen in [docs/ENTSCHEIDUNGEN.md](docs/ENTSCHEIDUNGEN.md).

## Grenzen

- **Bekannte Gegner:** Variante L trainiert auch gegen die Bots, an denen sie gemessen wird. Wie gut sie gegen Menschen spielt, ist nicht gemessen. Die Demo zählt das am Stand mit.
- **Keine Garantie:** Die Theorie hinter NFSP gilt für zwei Spieler. Bei vier Spielern und mit Regelbots am Tisch ist es eine Heuristik.
- **Wenige Läufe:** Die Tabelle zeigt je einen Trainingslauf. K und L wurden mit anderem Startwert wiederholt und kamen auf 28,8 % und 48,4 % (`results/wiederholung.json`). Der große Unterschied ist also stabil. Die anderen Varianten der Tabelle wurden nur einmal trainiert.
- **Nur drei feste Gegner:** Ein Gegner, der gezielt nach Schwächen sucht, könnte den Agenten stärker ausnutzen.
- **Gedächtnis nur pro Partie:** Nach jeder Partie fängt der Agent neu an.

## Erweiterungen (geplant, nicht Teil des Kerns)

In dieser Reihenfolge: (1) ein Sprachmodell als weiterer Gegner, (2) ein Lügendetektor, (3) Spielen per Handy.

## Quellen

- J. Heinrich, D. Silver: Deep Reinforcement Learning from Self-Play in Imperfect-Information Games. [arXiv:1603.01121](https://arxiv.org/abs/1603.01121), 2016.
- D. Zha et al.: RLCard: A Toolkit for Reinforcement Learning in Card Games. [arXiv:1910.04376](https://arxiv.org/abs/1910.04376), 2019. Code: [github.com/datamllab/rlcard](https://github.com/datamllab/rlcard) (MIT-Lizenz).
- J. K. Terry et al.: PettingZoo: Gym for Multi-Agent Reinforcement Learning. [arXiv:2009.14471](https://arxiv.org/abs/2009.14471), 2020.
- Die vollständige Literaturliste steht im [Mini-Paper](docs/mini_paper.pdf). Das [Poster](docs/poster.pdf) liegt daneben.

Der Code ist mit Unterstützung eines KI-Coding-Assistenten entstanden.

## Lizenz

MIT, siehe [LICENSE](LICENSE).
