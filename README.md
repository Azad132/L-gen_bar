# Die Lügen-Bar

**Kann eine KI besser lügen als du?** Ein Bluff-Kartenspiel für vier Spieler, in dem ein Mensch gegen einen selbst trainierten Reinforcement-Learning-Agenten und zwei Regelbots spielt. Der Agent lernt das Spiel nur gegen sich selbst (Neural Fictitious Self-Play, NFSP).

Semesterprojekt im Modul *Advances in Intelligent Systems*, Studiengang DAISY, Hochschule Düsseldorf, WiSe 2026/27. Gezeigt auf der KI-Con am 11.01.2027.

> **Stand 14.12.2026:** Der Code ist vollständig, das Training läuft gerade. Das trainierte Modell, die Turnierergebnisse, die Diagramme und die ausführliche Dokumentation folgen in Kürze.

## Schnellstart

Voraussetzungen: Python 3.12, etwa 1 GB Speicherplatz (vor allem für PyTorch). Eine Grafikkarte ist nicht nötig.

```bash
git clone https://github.com/Azad132/L-gen_bar.git
cd L-gen_bar
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

## Lizenz

MIT, siehe [LICENSE](LICENSE).
