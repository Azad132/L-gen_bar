# Entscheidungen und ihre Begründung

Dieses Dokument gehört zum Bewertungskriterium „Begründete Wahl von Methoden und Technologien“. Zu jeder Entscheidung steht hier: was gewählt wurde, warum, welche Alternativen es gab und was dagegen sprach.

Die Kriterien für alle Entscheidungen waren:

1. **Passt es zum Problem?** Das Spiel hat verdeckte Information und vier Spieler.
2. **Läuft es auf einem Laptop?** Training in ein bis zwei Stunden, Demo ohne Internet.
3. **Kann ich es erklären?** Lieber ein einfaches Verfahren, das ich verstehe, als ein starkes, das ich nicht verstehe.
4. **Passt es in 5 CP?** Der Dozent hat den Umfang auf Spielumgebung, NFSP-Agent, Turnier und Demo begrenzt.

## 1. Das Spiel

**Gewählt:** ein Lügenspiel nach dem Vorbild des Modus „Liar's Deck“: 20 Karten, vier Spieler, Roulette als Strafe.

**Warum:** Das Spiel hat verdeckte Information, Lügen gehört zu den Regeln, eine Partie dauert wenige Minuten, und viele Besucher kennen es. Es ist klein genug, um es auf einem Laptop zu lernen.

| Alternative | Vorteil | Nachteil |
| --- | --- | --- |
| Kuhn oder Leduc Poker | sehr gut erforscht, exakte Lösungen bekannt | für Besucher langweilig, nur zwei Spieler |
| Texas Hold'em | bekannt, viel Literatur | viel zu groß für dieses Projekt |
| Liar's Dice (Mäxchen) | ähnlich klein | weniger bekannt, Ansagen sind komplizierter |

## 2. Eigene Regel-Engine

**Gewählt:** Die Regeln sind selbst geschrieben (`game.py`, rund 200 Zeilen) und mit Tests abgesichert.

**Warum:** RLCard enthält kein Spiel dieser Art. Das Repository liars-bar-llm ist für Sprachmodelle gebaut, nicht für schnelles Training. Eine eigene, kleine Engine spielt etwa 7.000 Partien pro Sekunde zwischen Regelbots. Die Engine kennt weder KI noch Oberfläche, deshalb nutzen Training, Turnier und Demo dieselben Regeln.

**Nachteil:** Fehler in den Regeln wären meine Fehler. Dagegen stehen 25 Tests, darunter 300 Zufallspartien und der offizielle API-Test von PettingZoo.

## 3. PettingZoo als Schnittstelle

**Gewählt:** PettingZoo, AEC-Modell (die Spieler ziehen nacheinander).

**Warum:** Es ist die verbreitete Schnittstelle für Umgebungen mit mehreren Agenten. RLCard bringt passende Agenten mit (`NFSPAgentPettingZoo`). PettingZoo liefert einen Test, der prüft, ob die Umgebung die Schnittstelle einhält.

| Alternative | Vorteil | Nachteil |
| --- | --- | --- |
| RLCard-eigene `Env`-Klasse | direkter Weg zu RLCard | eigene, wenig verbreitete Schnittstelle |
| OpenSpiel | viele Algorithmen, auch CFR | Spiele werden meist in C++ definiert, deutlich mehr Aufwand |
| Gymnasium (ein Agent) | sehr einfach | passt nicht zu vier Spielern, die abwechselnd ziehen |

## 4. Was der Agent sieht: 59 Zahlen

**Gewählt:** eine vereinfachte Beobachtung (`encoding.py`). Der Agent sieht nicht „König, König, Ass“, sondern „2 echte, 1 falsche Karte“. Dazu kommen die letzte Ansage, Handgrößen, Abzüge und Zählwerte.

**Warum:** Für die Entscheidung zählt nur, ob eine Karte echt (Tischkarte oder Joker) oder falsch ist. Welche falsche Karte es ist, ändert nichts. Die Vereinfachung verkleinert den Zustandsraum stark, das Netz lernt schneller. Ein Merkmal zählt Karten: Es zeigt, ob mehr echte Karten angesagt wurden, als es geben kann.

| Alternative | Vorteil | Nachteil |
| --- | --- | --- |
| alle Karten einzeln kodieren | keine Information geht verloren | größerer Eingang, langsameres Lernen, kein Vorteil für die Entscheidung |
| ganzer Zugverlauf mit einem RNN/LSTM | der Agent könnte Gegner über die Zeit einschätzen | deutlich komplexer, längeres Training |

**Nachteil der Wahl:** Mit diesen 59 Zahlen sieht der Agent nicht, *wer* wie oft gelogen hat. Er kann sich deshalb nicht an einzelne Gegner anpassen. Im Turnier kam er so nur auf Zufallsniveau. Abschnitt 15 zeigt die Erweiterung, die das behebt.

## 5. Zehn Aktionen mit Maske

**Gewählt:** Aktion 0 ist „Lüge!“ rufen. Die anderen neun legen (echte, falsche) Karten: (1,0), (0,1), (2,0), (1,1), (0,2), (3,0), (2,1), (1,2), (0,3). Verbotene Aktionen werden über eine Maske ausgeschlossen.

**Warum:** Jede sinnvolle Entscheidung lässt sich so ausdrücken, und der Aktionsraum bleibt klein. Die Maske verhindert, dass das Netz Züge wählt, die die Regeln verbieten.

**Alternative:** konkrete Karten auswählen. Das wären sehr viele Aktionen, die sich für die Entscheidung nicht unterscheiden.

## 6. Das Lernverfahren: NFSP

**Gewählt:** Neural Fictitious Self-Play (Heinrich & Silver, 2016).

**Warum:** In Spielen mit verdeckter Information muss eine gute Strategie gemischt sein. NFSP lernt genau so eine Strategie: Ein Q-Netz lernt die beste Antwort, ein zweites Netz den Durchschnitt aller besten Antworten. Dieser Durchschnitt ist eine Wahrscheinlichkeitsverteilung über die Züge. NFSP braucht keine menschlichen Partien und keinen Spielbaum.

| Alternative | Vorteil | Nachteil |
| --- | --- | --- |
| DQN oder PPO im Self-Play | einfacher, ein Netz | DQN wählt immer den besten Zug, ist also vorhersehbar. Reines Self-Play kann im Kreis laufen (A schlägt B, B schlägt C, C schlägt A). |
| DQN direkt gegen die Regelbots | hohe Gewinnrate gegen genau diese Bots | lernt nur, diese Bots auszunutzen. Sagt nichts darüber, ob er Menschen standhält. |
| CFR / Deep CFR | starke Theorie, Grundlage der Poker-Programme | braucht den Spielbaum oder dessen Stichproben. Bei vier Spielern und diesem Spiel deutlich aufwendiger. |
| Suche wie bei Pluribus | Stand der Technik im Poker | weit über dem Umfang des Projekts |
| Sprachmodell (LLM) | kein Training nötig | langsam, kostet pro Zug, braucht Internet. Als Erweiterung 1 eingeplant. |

**Nachteile der Wahl:** NFSP lernt langsam, weil der Durchschnitt alte, schlechte Phasen lange mitschleppt. Die Garantie, sich einem Nash-Gleichgewicht zu nähern, gilt nur für Nullsummenspiele mit zwei Spielern. Bei vier Spielern ist das Verfahren eine Heuristik. PPO war im ersten Exposé als zweites Verfahren geplant und wurde nach dem Feedback des Dozenten gestrichen.

## 7. Die Bibliothek: RLCard

**Gewählt:** der `NFSPAgent` aus RLCard 1.2.0 (PyTorch).

**Warum:** reines Python, wenige hundert Zeilen, gut lesbar. Ich kann jede Zeile nachvollziehen. Es gibt eine fertige Anbindung an PettingZoo.

**Alternative:** NFSP aus OpenSpiel (mehr Abhängigkeiten) oder eine eigene Implementierung (fehleranfällig, kein Mehrwert).

**Was ich anpassen musste:**

- RLCard schreibt bei jedem Lernschritt eine Zeile in die Konsole. Das ist abgeschaltet (`agent.py`).
- Laden über `from_checkpoint` war unzuverlässig. Deshalb speichere ich die Gewichte beider Netze selbst (`save_agent`, `load_agent`).
- RLCard sieht einen Agenten pro Sitz vor. Ich nutze **einen** Agenten für alle vier Sitze (siehe 9).

## 8. Belohnung

**Gewählt:** +1 für den Gewinner, −1 für jeden, der ausscheidet. Dazu kommt eine kleine Strafe von −0,25 für jeden überlebten Abzug.

**Warum:** Im Spiel zählt nur, wer übrig bleibt. Das bilden +1 und −1 ab. Die Strafe gibt ein früheres Signal.

**Das Problem dabei:** Das Signal ist spät und verrauscht. Ob jemand ausscheidet, hängt stark vom Zufall am Roulette ab. Ein guter Zug kann zu einer Niederlage führen und umgekehrt.

**Geprüfte Varianten (Hyperparameter-Studie):**

| Variante | Idee | Risiko |
| --- | --- | --- |
| ohne Zusatz | nur +1 und −1 am Ende | lernt langsam |
| Strafe pro Abzug (−0,25) | früheres Signal: Ein verlorenes Duell tut sofort weh | verändert das Ziel leicht: Ein Sieg mit vielen Abzügen ist weniger wert |
| Strafe mit Rückzahlung | die Strafe wird am Ende zurückgezahlt, die Summe bleibt ±1 (potentialbasiertes Shaping, Ng et al., 1999) | das Ziel bleibt gleich, das frühe Signal ist aber schwächer |

**Ergebnis:** kein klarer Unterschied. Die drei Varianten lagen am Ende bei 17,5 % (ohne Zusatz), 18,4 % (Strafe) und 18,5 % (mit Rückzahlung). Mit η = 0,25 waren es 19,9 % (Strafe) und 19,4 % (mit Rückzahlung). Solche Abstände können Zufall sein: Zwei Läufe mit gleichen Einstellungen lagen 0,8 Punkte auseinander. Ich habe die einfache Strafe behalten, weil sie nicht schlechter war und leichter zu erklären ist.

## 9. Ein Netzpaar für alle vier Sitze

**Gewählt:** Alle vier Sitze teilen sich einen Agenten. Jeder Sitz merkt sich nur, ob er in dieser Partie die beste Antwort oder die Durchschnittsstrategie spielt (`Seat` in `train.py`).

**Warum:** Das Spiel ist für alle Sitze gleich. Ein Netz lernt so aus viermal so vielen Entscheidungen.

**Alternative:** vier getrennte Agenten wie in den Beispielen von RLCard. Das wäre viermal so langsam und würde vier leicht verschiedene Strategien ergeben.

## 10. Hyperparameter

Die Werte stehen in `DEFAULT_CONFIG` in `agent.py`. Ausgangspunkt waren die Werte aus dem NFSP-Paper. Angepasst wurden:

| Parameter | Wert | Begründung |
| --- | --- | --- |
| Netzgröße | 2 Schichten mit je 128 Neuronen | 59 Eingänge, 10 Ausgänge: dafür sollte ein kleines Netz reichen. Andere Größen habe ich nicht getestet. |
| η (anticipatory parameter) | 0,25 | Anteil der Partien, in denen ein Sitz die beste Antwort spielt. Siehe Studie. |
| Lernrate Q-Netz | 0,0001 | Siehe Studie. |
| Zielnetz-Update | alle 1.000 Lernschritte | Siehe Studie. |
| Batchgröße | 256 | größer als die 32 aus RLCard, damit ein Lernschritt weniger vom Zufall abhängt. Nicht einzeln getestet. |
| Lernen alle 8 Entscheidungen | | spart Rechenzeit, eine Partie hat rund 60 Entscheidungen |
| Reservoir-Speicher | 400.000 | Durchschnitt über das gesamte Training |
| Replay-Speicher | 100.000 | nur die neueren Erfahrungen, weil sich die Gegner ändern |
| ε (Erkunden) | 0,06 → 0 | wie im NFSP-Paper |

### Die Studie

Neun Läufe mit je 150.000 Partien, reines Self-Play. Verglichen wird das Mittel der letzten drei Messungen gegen die drei Regelbots. Dieses Kriterium stand vor dem Turnier fest.

| Lauf | Strafe | η | Lernrate Q-Netz | Zielnetz alle … Schritte | Gewinnrate |
| --- | --- | --- | --- | --- | --- |
| A | keine | 0,1 | 0,0005 | 300 | 17,5 % |
| B | 0,25 | 0,1 | 0,0005 | 300 | 18,4 % |
| C | 0,25 mit Rückzahlung | 0,1 | 0,0005 | 300 | 18,5 % |
| D | 0,25 | 0,25 | 0,0005 | 300 | 19,9 % |
| E | 0,25 mit Rückzahlung | 0,25 | 0,0005 | 300 | 19,4 % |
| F | 0,25 | 0,25 | 0,0001 | 1.000 | 22,5 % |
| **G** | **0,25** | **0,25** | **0,00005** | **2.000** | **24,3 %** |
| H | 0,25 | 0,1 | 0,0001 | 1.000 | 21,5 % |
| I (wie F, anderer Startwert) | 0,25 | 0,25 | 0,0001 | 1.000 | 23,3 % |

**Was man daraus lernt:** Am meisten half ein *langsameres* Q-Netz (D → F → G). Das passt zur Idee von NFSP: Der Durchschnitt kann nur folgen, wenn sich die beste Antwort nicht ständig ändert. Ein größeres η half etwas (B → D, H → F). Die Belohnung machte kaum einen Unterschied.

**Gewinner ist G.** Das Gedächtnis-Experiment (Abschnitt 15) nutzt trotzdem die Werte von F. Es startete, als F fast fertig war und G erst zwei Drittel des Trainings hinter sich hatte. Die Standardwerte im Code sind deshalb die von F, dem Vorbild für das Modell der Demo. Der Abstand von F zu G (1,8 Punkte) ist klein gegen den Effekt des Experiments (über 20 Punkte).

Diagramm: `results/studie.png`.

**Wichtig:** Die Auswahl geschah anhand der Messungen *während* des Trainings (je 2.000 Partien). Das Turnier lief danach mit neuen Zufallszahlen. So ist die Turnierzahl nicht durch die Auswahl geschönt.

## 11. Auswertung

**Gewählt:** ein Turnier mit vier Arten von Tischen, je 20.000 Partien, gemischte Sitzordnung, 95-%-Konfidenzintervall nach Wilson.

**Warum vier Arten?** Eine einzelne Gewinnrate ist schwer zu deuten. Am Haupttisch hängt sie auch davon ab, wie die drei Regelbots *miteinander* spielen.

| Tisch | Frage |
| --- | --- |
| Haupttisch | Wie schneidet der Agent gegen die drei Regelbots ab? |
| Vergleich | Was erreicht ein Regelbot auf demselben Platz? |
| Einzeltische | Wie schneidet der Agent gegen drei gleiche Bots ab? Zufall wären 25 %. |
| Gegenprobe | Kann ein einzelner Bot drei Agenten ausnutzen? Liegt er über 25 %, dann ja. |

**Alternative:** die *Exploitability* (wie viel ein perfekter Gegner gewinnen würde). Das ist das saubere Maß aus der Spieltheorie. Für dieses Spiel müsste man dafür eine beste Antwort über den ganzen Spielbaum berechnen. Die Gegenprobe ist ein einfacher Ersatz: Sie prüft nur drei feste Gegner, nicht den schlimmsten denkbaren.

**Warum Wilson?** Das einfache Intervall (Normalverteilung) ist bei Anteilen nahe 0 oder 1 ungenau. Das Wilson-Intervall bleibt auch dort brauchbar.

## 12. Welche Strategie spielt in der Demo?

**Gewählt:** die Durchschnittsstrategie (Policy-Netz), nicht das Q-Netz.

**Warum:** Sie ist das eigentliche Ergebnis von NFSP und würfelt ihre Züge aus. Das Q-Netz wählt in derselben Lage immer denselben Zug. Ein Besucher könnte das nach wenigen Runden durchschauen.

## 13. Die Demo

**Gewählt:** ein FastAPI-Server und eine einzige HTML-Datei mit einfachem JavaScript. Keine externen Schriften oder Bibliotheken.

**Warum:** Am Stand gibt es vielleicht kein WLAN. Die Demo läuft komplett offline. Der Server kennt alle Karten, der Browser nur die des Besuchers. Verdeckte Karten verlassen den Server erst beim Aufdecken. So kann niemand über die Entwicklerwerkzeuge des Browsers schummeln.

| Alternative | Vorteil | Nachteil |
| --- | --- | --- |
| Streamlit oder Gradio | sehr schnell gebaut | wenig Kontrolle über Ablauf und Animation eines Rundenspiels |
| pygame | Spiel-Bibliothek | kein Browser, schwerer zu teilen |
| React oder Vue | große Oberflächen | Build-Schritt und Abhängigkeiten, für eine Seite zu viel |

## 14. Rechnen auf der CPU

**Gewählt:** Training und Demo laufen auf der CPU, mit einem Thread pro Trainingslauf.

**Warum:** Die Netze sind winzig. Bei so kleinen Netzen kostet das Hin- und Herkopieren zur Grafikkarte mehr, als sie bringt. Mehrere Läufe der Studie laufen stattdessen parallel auf mehreren Kernen.

## 15. Gedächtnis für Gegner (Zusatzexperiment)

**Frage:** Wird der Agent besser, wenn er sich merken kann, wie sich seine Gegner in der laufenden Partie verhalten haben?

**Gewählt:** sechs zusätzliche Zahlen in der Beobachtung (`encoding.py`, Funktion `_memory`). Aus 59 werden 65 Zahlen.

| Zahl | Bedeutung |
| --- | --- |
| 1 | Ansager: Anteil seiner aufgedeckten Züge, die gelogen waren |
| 2 | Ansager: wie viele seiner Züge schon aufgedeckt wurden |
| 3 | Ansager: wie viele Karten er im Mittel pro Zug legt |
| 4 | Ansager: wie oft er schon gelegt hat |
| 5 | nächster Spieler: wie oft er anzweifelt, wenn er könnte |
| 6 | nächster Spieler: wie viele Gelegenheiten er dafür schon hatte |

Der Ansager ist der Spieler, dessen Zug ich anzweifeln könnte. Der nächste Spieler ist der, der meinen Zug anzweifeln könnte. Genau über diese beiden muss ich etwas wissen.

**Warum so:** Alle sechs Zahlen sind öffentlich. Sie zählen nur, was beim Aufdecken und beim Anzweifeln jeder am Tisch sieht. Der Agent bekommt also keinen unfairen Blick in fremde Karten (Test `test_memory_hides_other_hands`). Die Anteile sind geglättet: Ohne Erfahrung steht dort 0,5, und ein einziger aufgedeckter Zug lässt den Wert nicht sofort auf 0 oder 1 springen. Das Gedächtnis gilt für eine Partie und beginnt in jeder Partie neu.

| Alternative | Vorteil | Nachteil |
| --- | --- | --- |
| RNN/LSTM über den ganzen Zugverlauf | lernt selbst, was wichtig ist | RLCard bietet das für NFSP nicht, viel mehr Code und Rechenzeit |
| Zählwerte für alle drei Gegner | vollständiger | 18 statt 6 Zahlen, und nur zwei Gegner sind für die Entscheidung direkt wichtig |
| Gedächtnis über mehrere Partien | passt zu echten Spielabenden | in der Demo wechseln die Besucher ständig |

**Zweiter Baustein: gemischte Trainingstische.** Ein Gedächtnis nützt im reinen Self-Play wenig. Dort sind alle Gegner Kopien des Agenten und verhalten sich gleich, es gibt also nichts zu unterscheiden. Mit `--bots` sitzen deshalb in der Hälfte der Trainingspartien ein oder zwei Regelbots mit am Tisch. Der Agent lernt nur aus seinen eigenen Zügen, nicht aus denen der Bots.

**Nachteil gemischter Tische:** Der Agent trainiert dann gegen die Bots, gegen die er später gemessen wird. Das ist kein reines Self-Play mehr, und ein gutes Ergebnis gegen bekannte Bots sagt weniger aus. Deshalb gibt es zwei Läufe, die den Misstrauischen im Training nie sehen. Im Turnier ist er für diese Läufe ein unbekannter Gegner.

**Aufbau des Experiments** (`scripts/gedaechtnis_studie.sh`, je 150.000 Partien, sonst alles wie Variante F):

| | nur Self-Play | gemischt, alle drei Bots | gemischt, ohne den Misstrauischen |
| --- | --- | --- | --- |
| ohne Gedächtnis | F | K | N |
| mit Gedächtnis | J | L | M |

So lässt sich trennen, was das Gedächtnis bringt (Zeilen vergleichen) und was die gemischten Tische bringen (Spalten vergleichen).

**Ergebnis** (Turnier mit 20.000 Partien pro Tisch, `results/vergleich.json`):

| Variante | Gedächtnis | Training | Gewinnrate am Haupttisch | 95-%-Intervall |
| --- | --- | --- | --- | --- |
| G | nein | nur Self-Play (beste Einstellung der Studie) | 25,0 % | 24,4 bis 25,7 |
| F | nein | nur Self-Play | 23,5 % | 22,9 bis 24,1 |
| J | ja | nur Self-Play | 25,8 % | 25,2 bis 26,4 |
| K | nein | gemischt, alle drei Bots | 28,4 % | 27,8 bis 29,1 |
| N | nein | gemischt, ohne den Misstrauischen | 25,7 % | 25,1 bis 26,3 |
| **L** | **ja** | **gemischt, alle drei Bots** | **49,4 %** | **48,7 bis 50,1** |
| M | ja | gemischt, ohne den Misstrauischen | 38,5 % | 37,9 bis 39,2 |

1. **Nur beides zusammen hilft deutlich.** Das Gedächtnis allein bringt gegenüber F 2,3 Punkte, die gemischten Tische allein bringen 4,9 Punkte. Zusammen sind es 25,9 Punkte.
2. **Zum Vergleich:** Setzt man einen Ehrlichen auf den Platz des Agenten, gewinnt er 46,6 %. Variante L liegt mit 49,4 % darüber, Variante G mit 25,0 % weit darunter.
3. **Die Strategie passt sich an.** Ohne Gedächtnis ändert sich der Anteil der Lügen von Gegner zu Gegner wenig. Mit Gedächtnis lügt der Agent am seltensten gegen die, die oft anzweifeln:

| Anteil gelogener Züge | gegen 3 Ehrliche | gegen 3 Misstrauische | gegen 3 Zocker |
| --- | --- | --- | --- |
| G, ohne Gedächtnis | 59 % | 61 % | 52 % |
| L, mit Gedächtnis | 40 % | 26 % | 47 % |

4. **Unbekannte Gegner bleiben schwer.** Variante M hat den Misstrauischen nie gesehen. Gegen drei davon gewinnt sie 19,4 %. Das ist mehr als ohne Gedächtnis (N: 12,1 %), aber weniger als Zufall und viel weniger als Variante L (60,2 %).

**Wiederholung mit anderem Startwert** (`results/wiederholung.json`, gleiches Turnier): Ein einzelner Trainingslauf kann Glück sein. Deshalb habe ich L und K noch einmal mit Startwert 7 statt 42 trainiert.

| Gewinnrate | L, 1. Lauf | L, 2. Lauf | K, 1. Lauf | K, 2. Lauf |
| --- | --- | --- | --- | --- |
| Haupttisch | 49,4 % | 48,4 % | 28,4 % | 28,8 % |
| gegen 3 Misstrauische | 60,2 % | 60,0 % | 17,2 % | 16,3 % |

Zwei Läufe liegen höchstens einen Punkt auseinander, der Effekt des Gedächtnisses beträgt rund 20 Punkte. Er ist also kein Zufallstreffer. Die anderen Varianten dieser Studie (F, J, M, N) wurden nicht im Turnier wiederholt.

**Entscheidung:** In der Demo spielt Variante L. Sie ist am Haupttisch die stärkste, und am Stand sitzen neben dem Besucher genau diese Regelbots.
