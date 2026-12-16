# Vorbereitung auf das Fachgespräch

Dieses Dokument hilft dir, das Projekt in eigenen Worten zu erklären. Es ersetzt nicht das Verstehen: Lies den Code daneben und probiere die Befehle aus. Die Zahlen stammen aus `results/turnier.json` und `results/vergleich.json`.

## 1. Das Projekt in 60 Sekunden

> Die Lügen-Bar ist ein Kartenspiel, in dem man lügen darf. Vier Spieler legen Karten verdeckt und behaupten, es seien Tischkarten. Wer beim Lügen erwischt wird oder falsch anzweifelt, muss ans Roulette. Ich habe einen Agenten mit Neural Fictitious Self-Play trainiert und in einem Turnier gegen drei feste Regelbots gemessen. Nur mit Spielen gegen sich selbst kam er auf 25 %, also auf Zufallsniveau. Dann habe ich ihm ein Gedächtnis für seine Gegner gegeben und im Training auch Regelbots an den Tisch gesetzt. Damit gewinnt er 49 % der Partien. Eins von beiden allein reicht nicht. Auf der KI-Con kann jeder selbst gegen ihn spielen.

## 2. Größerer Kontext (Bewertungskriterium 2)

**Welches Problem?** Entscheiden unter verdeckter Information, wenn andere einen täuschen wollen. Kein Spieler kennt den ganzen Zustand. Wer immer gleich handelt, wird ausgenutzt.

**Warum relevant?**

- Viele echte Situationen sind so: Verhandlungen, Auktionen, IT-Sicherheit (Angreifer und Verteidiger), Betrugserkennung. Spiele sind dafür ein sicheres Testfeld.
- KI-Systeme, die täuschen, sind ein Thema der KI-Sicherheit (Park et al., 2024). Mein Agent wurde nie zum Lügen aufgefordert. Er lügt, weil es sich im Spiel lohnt. Das zeigt im Kleinen, wie Täuschung als Nebenprodukt eines Ziels entsteht.
- Didaktisch: Besucher erleben, was eine „gemischte Strategie“ ist. Die KI ist nicht deshalb schwer zu lesen, weil sie schlau ist, sondern weil sie würfelt.

**Für wen ist das ein Mehrwert?** Für Besucher (KI zum Anfassen), für Studierende (ein kleines, vollständiges Beispiel für Multi-Agenten-RL mit Tests und Auswertung) und als Grundlage für die Frage Mensch gegen RL-Agent gegen Sprachmodell.

**Weiterführende Fragen:** Wie gut erkennen Menschen die Lügen des Agenten? Spielt ein Sprachmodell anders? Sollte ein System, das täuschen gelernt hat, das offenlegen? In der Demo tut es das: „Die Beichte“ zeigt nach jeder Partie alle Lügen.

## 3. Aufbau des Codes

| Datei | Aufgabe | Wichtigste Funktionen |
| --- | --- | --- |
| `game.py` | die Regeln | `LiarsDeck.play`, `LiarsDeck.call`, `_roulette`, `_start_round` |
| `encoding.py` | Spiel ↔ Zahlen | `observe` (59 Zahlen, mit Gedächtnis 65), `_memory`, `legal_actions`, `apply_action` |
| `env.py` | PettingZoo-Umgebung | `reset`, `step`, `observe`, Belohnungen |
| `bots.py` | drei Regelbots | `HonestBot`, `RandomBot`, `SuspiciousBot` |
| `agent.py` | NFSP-Agent | `make_agent`, `save_agent`, `load_agent`, `NFSPPlayer` |
| `train.py` | Training | `train`, `Seat`, `BotSeat`, `seat_players`, `evaluate` |
| `stats.py` | Kennzahlen | `run_tournament`, `count_events`, `wilson_interval` |
| `tournament.py` | Turnier | `TABLES`, `run_all` |
| `compare.py` | mehrere Modelle im selben Turnier | `print_comparison` |
| `server.py` | Demo | `Session.advance`, `public_events`, `confession` |

**Eine Trainingspartie Schritt für Schritt** (`train.py`):

1. `seat_players` besetzt den Tisch: meist vier Kopien des Agenten. Bei gemischten Tischen ersetzen in der Hälfte der Partien ein oder zwei Regelbots je eine Kopie. Jeder Sitz des Agenten würfelt seinen Modus: mit Wahrscheinlichkeit η „beste Antwort“, sonst „Durchschnittsstrategie“ (`Seat.sample_mode`).
2. `run_game_pettingzoo` spielt die Partie. Wer am Zug ist, bekommt von `env.observe` seine 65 Zahlen (ohne Gedächtnis 59) und die Maske der erlaubten Aktionen. `Seat.step` gibt eine Aktionsnummer zurück.
3. `env.step` führt die Aktion aus (`apply_action` → `game.play` oder `game.call`) und liest aus den neuen Ereignissen die Belohnungen ab.
4. `reorganize_pettingzoo` macht aus dem Verlauf Übergänge der Form (Lage, Aktion, Belohnung, nächste Lage, Ende).
5. `agent.feed` speichert jeden Übergang des Agenten. Die Züge der Regelbots werden nicht gelernt. Alle 8 Entscheidungen lernen beide Netze einen Schritt.
6. Alle 5.000 Partien spielt der Agent 2.000 Testpartien gegen die Regelbots. Das ergibt die Lernkurve.

**Warum bekommt ein Spieler seine Belohnung erst später?** Zwischen zwei eigenen Zügen ziehen drei andere. Wird meine Lüge vom Nächsten aufgedeckt, passiert das in *seinem* Zug. PettingZoo sammelt deshalb Belohnungen, bis ich wieder dran bin (`_cumulative_rewards`).

## 4. NFSP genau erklärt

**Die Grundidee (Fictitious Play, Brown 1951):** Jeder Spieler merkt sich, wie die anderen *im Durchschnitt* gespielt haben, und antwortet darauf bestmöglich. In Nullsummenspielen mit zwei Spielern nähert sich der Durchschnitt dieser Antworten einem Nash-Gleichgewicht.

**Nash-Gleichgewicht:** eine Kombination von Strategien, bei der sich kein Spieler verbessern kann, indem er allein abweicht.

**NFSP macht daraus zwei Netze:**

| | Q-Netz (beste Antwort) | Policy-Netz (Durchschnitt) |
| --- | --- | --- |
| lernt | Reinforcement Learning (DQN) | überwachtes Lernen (Klassifikation) |
| Eingabe | 65 Zahlen (ohne Gedächtnis 59) | dieselben Zahlen |
| Ausgabe | 10 Q-Werte: erwarteter Gewinn je Aktion | 10 Wahrscheinlichkeiten |
| Daten | Replay-Speicher: alle Übergänge der letzten Zeit | Reservoir-Speicher: (Lage, Aktion) aus Partien mit „beste Antwort“ |
| Verlust | mittlerer quadratischer Fehler zum Ziel `r + γ · Q_ziel(s', a*)` | Kreuzentropie zwischen Vorhersage und gewählter Aktion |
| in RLCard | `DQNAgent.train` | `NFSPAgent.train_sl` |

**Warum zwei Speicher?**

- Der **Replay-Speicher** (100.000 Einträge) vergisst Altes. Das Q-Netz soll auf die *aktuellen* Gegner antworten.
- Der **Reservoir-Speicher** (400.000 Einträge) behält eine gleichmäßige Stichprobe über das *ganze* Training (Reservoir Sampling, Vitter 1985). Nur so entsteht ein echter Durchschnitt über alle besten Antworten.

**Was ist η?** Der *anticipatory parameter*. Mit Wahrscheinlichkeit η spielt ein Sitz in einer Partie die beste Antwort, sonst die Durchschnittsstrategie. So sieht das Q-Netz Gegner, die überwiegend die Durchschnittsstrategie spielen, und das Policy-Netz bekommt trotzdem genug Beispiele für beste Antworten.

**Was macht das DQN genau?** (`rlcard/agents/dqn_agent.py`)

- *ε-gierig:* Mit Wahrscheinlichkeit ε ein zufälliger erlaubter Zug, sonst der Zug mit dem höchsten Q-Wert. ε sinkt von 0,06 auf 0.
- *Zielnetz:* eine eingefrorene Kopie des Q-Netzes, die nur alle 1.000 Lernschritte aktualisiert wird. Ohne sie jagt das Netz einem Ziel hinterher, das sich bei jedem Schritt mitbewegt.
- *Double DQN:* Das Q-Netz wählt die beste nächste Aktion, das Zielnetz bewertet sie. Das verringert überschätzte Q-Werte.
- *Maske:* Bei der Wahl der besten nächsten Aktion zählen nur erlaubte Aktionen.

**Warum reicht DQN allein nicht?** DQN wählt in jeder Lage genau einen Zug. Im Self-Play lernt es eine Antwort auf sich selbst, die der nächste Stand wieder aushebelt. Im NFSP-Paper divergierte DQN in Leduc Poker, während NFSP sich dem Gleichgewicht näherte.

## 5. Bibliotheksfunktionen, die du erklären können solltest

| Funktion | Was sie tut | Warum hier | Alternative |
| --- | --- | --- | --- |
| `torch.nn.Linear(in, out)` | rechnet `y = W·x + b` mit lernbaren Gewichten | die Schichten beider Netze | Faltungen oder Attention: unnötig, die Eingabe hat keine räumliche Struktur |
| `torch.nn.BatchNorm1d` | bringt jeden Eingang über den Batch auf Mittel 0 und Streuung 1 | RLCard setzt sie vor die erste Schicht, damit alle 59 Eingänge ähnlich groß sind | Eingänge von Hand skalieren (hier schon 0 bis 1) |
| `nn.ReLU` / `nn.Tanh` | Nichtlinearität: ohne sie wäre das Netz nur eine lineare Funktion | ReLU im Policy-Netz, Tanh im Q-Netz (Vorgabe von RLCard) | jeweils die andere, oder GELU |
| `F.log_softmax` | macht aus 10 Rohwerten Log-Wahrscheinlichkeiten, die sich zu 1 ergänzen | Ausgabe des Policy-Netzes | `softmax` und danach `log`: numerisch ungenauer |
| Kreuzentropie `−Σ p·log q` | misst, wie weit die Vorhersage von der gewählten Aktion entfernt ist | Verlust des Policy-Netzes | `nn.CrossEntropyLoss`, rechnet dasselbe |
| `nn.MSELoss` | mittlerer quadratischer Fehler | Verlust des Q-Netzes | Huber-Loss: robuster gegen Ausreißer |
| `torch.gather` | wählt aus 10 Q-Werten den der tatsächlich gespielten Aktion | nur diese Aktion bekommt ein Lernsignal | Maske aus One-Hot-Vektor |
| `torch.optim.Adam` | Gradientenabstieg mit eigener Schrittweite je Gewicht | RLCard nutzt Adam für beide Netze | SGD wie im NFSP-Paper: braucht mehr Feinabstimmung |
| `torch.no_grad()` | schaltet das Mitschreiben der Gradienten ab | beim Spielen und beim Berechnen der Ziele | – |
| `np.random.choice(n, p=probs)` in RLCard, `rng.choice(n, p=probs)` in `agent.py` | zieht eine Aktion gemäß den Wahrscheinlichkeiten | so wird die gemischte Strategie gespielt | `argmax`: wäre nicht mehr gemischt |
| `remove_illegal` (RLCard) | setzt verbotene Aktionen auf 0 und normiert neu | das Policy-Netz kennt die Regeln nicht | Maske vor dem Softmax |
| `ProcessPoolExecutor` | führt Funktionen in mehreren Prozessen aus | die elf Turniertische laufen parallel | Threads: bringen bei reinem Python-Rechnen nichts (GIL) |

## 6. Fragen, die kommen können

### Methode

**Warum Reinforcement Learning und nicht überwachtes Lernen?** Es gibt keine Daten mit „richtigen“ Zügen. Der Agent muss sie durch Ausprobieren finden.

**Warum Self-Play?** Ohne Gegner kein Training. Menschen stehen nicht für hunderttausend Partien bereit. Nur gegen feste Bots zu trainieren wäre auch schlecht: Dann lernt man nur, diese Bots zu schlagen. Deshalb sitzen bei den gemischten Tischen immer noch mindestens zwei Kopien des Agenten mit am Tisch.

**Was ist verdeckte Information, und warum ist sie schwer?** Ich sehe die Karten der anderen nicht. Derselbe sichtbare Zustand kann zu vielen wahren Zuständen gehören. Der beste Zug hängt davon ab, was die anderen *glauben*, und das hängt wieder von meiner Strategie ab.

**Warum eine gemischte Strategie?** Wer nie lügt, dem glaubt man immer, er verliert aber, sobald er keine echten Karten mehr hat. Wer immer lügt, wird immer angezweifelt. Nur wer mischt, ist nicht ausrechenbar.

**Konvergiert NFSP hier?** Nicht garantiert. Die Theorie gilt für zwei Spieler und Nullsummenspiele. Bei vier Spielern ist es eine Heuristik. Ich prüfe das Ergebnis deshalb empirisch mit der Gegenprobe.

**Was ist der Unterschied zwischen On-Policy und Off-Policy, und was ist DQN?** Off-Policy: DQN lernt aus gespeicherten Erfahrungen, auch wenn sie von einer älteren Strategie stammen. PPO wäre On-Policy und bräuchte immer frische Daten.

**Was ist der Diskontfaktor γ = 0,99?** Spätere Belohnungen zählen etwas weniger. Hier fast egal, weil eine Partie kurz ist.

### Umsetzung

**Was sieht der Agent, was nicht?** Er sieht seine eigenen Karten (als Anzahl echt/falsch), die Größe der letzten Ansage, Handgrößen, Abzüge und Zählwerte. Er sieht keine fremden Karten und keine Kamera. Ein Test prüft das: Ändere ich fremde Karten, bleibt die Beobachtung gleich (`test_observation_hides_other_hands`).

**Wie funktioniert das Gedächtnis?** Das Spiel zählt für jeden Spieler mit, was alle sehen: aufgedeckte Lügen, aufgedeckte ehrliche Züge, gelegte Karten, Rufe und Gelegenheiten zum Rufen. Daraus macht `_memory` sechs Zahlen: vier über den Ansager (dessen Zug ich anzweifeln könnte) und zwei über den nächsten Spieler (der meinen Zug anzweifeln könnte). Nach der Partie wird alles gelöscht.

**Warum „geglättet“?** Ich rechne (Lügen + 1) / (aufgedeckte Züge + 2). Ohne Erfahrung ergibt das 0,5. Nach einer einzigen aufgedeckten Lüge sind es 0,67 und nicht sofort 1,0. So zieht der Agent aus einem Zug keine zu starken Schlüsse (Laplace-Glättung).

**Warum 59 Zahlen (ohne Gedächtnis)?** Die meisten Werte sind One-Hot kodiert. „3 echte Karten“ ist nicht die Zahl 3, sondern sechs Stellen, von denen eine 1 ist. So muss das Netz keine Reihenfolge lernen. Die genaue Aufteilung steht in `OBS_LAYOUT`.

**Wie verhinderst du verbotene Züge?** Über die Maske. Das Q-Netz setzt verbotene Aktionen auf minus unendlich, beim Policy-Netz werden ihre Wahrscheinlichkeiten auf 0 gesetzt.

**Wie funktioniert das Roulette im Code?** Zu Beginn wird für jeden Spieler eine Zahl von 1 bis 6 gezogen: die Kammer mit der Kugel. Beim k-ten Abzug scheidet er aus, wenn k dieser Zahl entspricht. Daraus folgen die Risiken 1/6, 1/5, 1/4 und so weiter.

**Was passiert, wenn nur noch einer Karten hat?** Er muss den letzten Zug anzweifeln (`must_call`). Sonst könnte er nicht mehr angezweifelt werden.

**Woher weißt du, dass die Regeln stimmen?** 25 Tests: einzelne Regeln, 300 Zufallspartien bis zum Ende, alle Regelbots, der offizielle API-Test von PettingZoo und ganze Partien über die Demo-Schnittstelle.

**Wie ist das Modell gespeichert?** Als `state_dict` beider Netze in einer Datei (`models/nfsp.pt`), zusammen mit den Netzgrößen und den Trainingsangaben.

**Warum ein Thread?** Die Netze sind so klein, dass mehrere Threads sich eher behindern. Parallel laufen stattdessen ganze Trainingsläufe.

### Ergebnisse

**Wie gut ist der Agent?** Am Tisch mit den drei Regelbots gewinnt er 49,4 % (95-%-Intervall 48,7 bis 50,1). Zufall wären 25 %. Der Ehrliche kommt am selben Tisch auf 44,0 %, der Misstrauische auf 3,5 %, der Zocker auf 3,1 %.

**Warum war reines Self-Play so schwach?** Der beste Agent ohne Gedächtnis kam auf 25,0 %. Im Self-Play trifft er nur auf Kopien, die selbst viel lügen. Er hat nie gelernt, was man gegen jemanden tut, der fast nie lügt. Gegen drei Ehrliche gewinnt er nur 17,9 %.

**Was genau hat geholfen?** Nur die Kombination. Gedächtnis allein: 25,8 %. Gemischte Tische allein: 28,4 %. Beides: 49,4 %. Meine Erklärung: Ohne verschiedene Gegner gibt es nichts zu merken. Ohne Gedächtnis kann der Agent die verschiedenen Gegner nicht unterscheiden.

**Woran sieht man, dass er sich anpasst?** Am Anteil der Lügen:

| Anteil gelogener Züge | gegen 3 Ehrliche | gegen 3 Misstrauische | gegen 3 Zocker |
| --- | --- | --- | --- |
| G, ohne Gedächtnis | 59 % | 61 % | 52 % |
| L, mit Gedächtnis | 40 % | 26 % | 47 % |

Der Misstrauische zweifelt oft an, also lohnt sich Lügen gegen ihn weniger. Vorsicht bei der Deutung: Auch der Spielverlauf ist an jedem Tisch anders, nicht nur das Verhalten des Agenten. Ohne Gedächtnis sind die Unterschiede aber viel kleiner.

**Kann man ihn ausnutzen?** Keiner der drei Bots schafft es. Allein gegen drei Kopien des Agenten gewinnt der Ehrliche 7,1 %, der Zocker 4,3 %, der Misstrauische 1,4 %. Über 25 % hieße: Er wird ausgenutzt.

**Warum ist der Ehrliche so stark?** Am Tisch sitzen Spieler, die sich durch falsche Rufe und erwischte Lügen selbst schaden. Wer wenig riskiert, überlebt dann oft am längsten.

**Ist das Q-Netz besser als die Durchschnittsstrategie?** Am Haupttisch etwas: 52,9 % statt 49,4 %. Es wählt aber in derselben Lage immer denselben Zug. In der Demo spielt deshalb die Durchschnittsstrategie.

### Grenzen

**Ist das nicht geschummelt, wenn er gegen die Bots trainiert, an denen er gemessen wird?** Das ist der wichtigste Einwand. Deshalb gibt es Variante M, die den Misstrauischen im Training nie gesehen hat. Am Haupttisch kommt sie auf 38,5 %. Gegen drei Misstrauische gewinnt sie aber nur 19,4 %, Variante L dagegen 60,2 %. Das Gedächtnis hilft also auch bei einem unbekannten Gegner etwas (ohne Gedächtnis: 12,1 %), ersetzt aber nicht die Erfahrung mit ihm.

**Ist der Agent besser als ein Mensch?** Das weiß ich nicht. Es ist nicht gemessen. Die Demo zählt am Stand mit, das ist aber keine kontrollierte Studie.

**Wie sicher sind die Zahlen?** Der Zufall im Turnier ist klein: höchstens ± 0,7 Punkte. Der Zufall im Training ist nicht voll erfasst, weil die meisten Varianten nur einmal trainiert wurden. Die beiden wichtigsten habe ich mit anderem Startwert wiederholt: mit Gedächtnis (L) 49,4 % und 48,4 %, ohne (K) 28,4 % und 28,8 %. Der Unterschied von rund 20 Punkten ist viel größer als der Abstand zwischen zwei Läufen. Kleine Unterschiede, zum Beispiel zwischen F und J, können dagegen Zufall sein.

**Hat er ein Nash-Gleichgewicht gefunden?** Das behaupte ich nicht. Für vier Spieler gibt es keine Garantie. Mit Regelbots am Tisch lernt er außerdem eine Antwort auf diese Mischung von Gegnern, kein Gleichgewicht.

**Was würdest du als Nächstes tun?** Mehrere Startwerte pro Variante, mehr verschiedene Gegner im Training und eine kontrollierte Messung gegen Menschen.

### Einsatz von KI-Werkzeugen

**Wie ist der Code entstanden?** Mit Unterstützung eines KI-Coding-Assistenten. Das ist laut Bewertungskriterien erlaubt. Wichtig ist, dass du jede Datei erklären kannst. Arbeite dafür die Abschnitte 3 bis 5 mit dem Code daneben durch und ändere testweise etwas, zum Beispiel einen Regelbot.

## 7. Zahlen zum Merken

| Was | Wert |
| --- | --- |
| Gewinnrate am Haupttisch, Variante L (Demo) | 49,4 % |
| bester Agent ohne Gedächtnis (G) | 25,0 % |
| nur Gedächtnis (J) / nur gemischte Tische (K) | 25,8 % / 28,4 % |
| der Misstrauische im Training unbekannt (M) | 38,5 % |
| Zufall bei vier Spielern | 25 % |
| Partien pro Tisch im Turnier | 20.000 |
| Trainingspartien / Entscheidungen | 150.000 / 8,9 Millionen |
| reine Rechenzeit des Trainings | etwa 66 Minuten auf einem Kern (geschätzt, Schlafpausen des Laptops herausgerechnet) |
| Eingabe / Ausgabe des Netzes | 65 Zahlen (59 + 6) / 10 Aktionen |
| η, Lernrate des Q-Netzes, Zielnetz | 0,25 / 0,0001 / alle 1.000 Lernschritte |
| Anteil gelogener Züge am Haupttisch | 35 % |

## 8. Begriffe

| Begriff | Bedeutung |
| --- | --- |
| Agent | das lernende Programm, das Züge wählt |
| Policy (Strategie) | Vorschrift: Lage → Wahrscheinlichkeit jeder Aktion |
| Q-Wert | erwarteter künftiger Gewinn, wenn man in einer Lage eine Aktion wählt und danach gut weiterspielt |
| Beste Antwort | die Strategie, die gegen feste Gegner den höchsten Gewinn bringt |
| Durchschnittsstrategie | Mittel aller bisherigen besten Antworten, das Ergebnis von NFSP |
| Nash-Gleichgewicht | keiner kann sich durch alleiniges Abweichen verbessern |
| Self-Play | der Agent spielt gegen Kopien von sich selbst |
| Reward Shaping | zusätzliche Belohnungen, die das Lernen erleichtern sollen |
| Replay-Speicher | Zwischenspeicher für Erfahrungen, aus dem zufällig gelernt wird |
| Reservoir Sampling | Verfahren, das aus einem Datenstrom eine gleichmäßige Stichprobe fester Größe hält |
| Konfidenzintervall | Würde man das Turnier sehr oft wiederholen, enthielte das Intervall in etwa 95 % der Fälle den wahren Wert |
