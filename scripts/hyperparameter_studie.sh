#!/bin/zsh
# Hyperparameter-Studie: neun Trainingsläufe parallel, je 150.000 Partien reines Self-Play.
# Jeder Lauf schreibt seine Lernkurve nach results/studie/<name>.csv
# und sein Modell nach models/studie/<name>.pt.
# Dauer: etwa 80 Minuten, wenn neun Prozessorkerne frei sind.
# Auswertung:  python -m luegenbar.plots --chosen G_eta025_sehr_langsames_q
# Begründung der Wahl: docs/ENTSCHEIDUNGEN.md
#
# Die Läufe bauen aufeinander auf:
#   A-C  Welche Belohnung?             (nur Sieg/Niederlage, Strafe pro Abzug, Strafe mit Rückzahlung)
#   D-E  Welches eta?                  (0,1 oder 0,25)
#   F-H  Wie schnell lernt das Q-Netz? (Lernrate und Abstand der Zielnetz-Updates)
#   I    Wie stark hängt das Ergebnis vom Zufall ab? (wie F, anderer Startwert)
#
# Alle Werte stehen hier ausdrücklich, damit die Studie unabhängig von den
# Standardwerten in agent.py und train.py wiederholbar bleibt.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
EPISODES=${EPISODES:-150000}
mkdir -p results/studie models/studie

run() {
  name=$1; penalty=$2; eta=$3; lr=$4; target=$5; shift 5
  $PY -m luegenbar.train --episodes $EPISODES --eval-every 5000 --eval-games 2000 \
    --out models/studie/$name.pt --log results/studie/$name.csv \
    --pull-penalty $penalty --set anticipatory_param=$eta \
    --set rl_learning_rate=$lr --set q_update_target_estimator_every=$target "$@" \
    > results/studie/$name.log 2>&1 &
}

#   Name                      Strafe  eta   Lernrate  Zielnetz
run A_ohne_shaping            0       0.1   0.0005    300
run B_strafe                  0.25    0.1   0.0005    300
run C_strafe_rueckzahlung     0.25    0.1   0.0005    300   --refund
run D_strafe_eta025           0.25    0.25  0.0005    300
run E_rueckzahlung_eta025     0.25    0.25  0.0005    300   --refund
run F_eta025_langsames_q      0.25    0.25  0.0001    1000
run G_eta025_sehr_langsames_q 0.25    0.25  0.00005   2000
run H_eta010_langsames_q      0.25    0.1   0.0001    1000
run I_wie_F_seed2             0.25    0.25  0.0001    1000  --seed 7
wait
echo "Studie fertig."
