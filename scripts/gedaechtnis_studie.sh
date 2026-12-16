#!/bin/zsh
# Experiment "Gedächtnis für Gegner": fünf Trainingsläufe parallel, je 150.000 Partien.
# Alle nutzen dieselben Hyperparameter wie Variante F der Hyperparameter-Studie.
# So lässt sich trennen, was das Gedächtnis bringt und was die gemischten Tische bringen:
#
#                       nur Self-Play    gemischte Tische (alle drei Bots)   gemischt ohne Misstrauischen
#   ohne Gedächtnis     F (Studie 1)     K                                   N
#   mit Gedächtnis      J                L                                   M
#
# M und N sehen den Misstrauischen im Training nie. Das Turnier zeigt dann, ob sich
# der Agent auch auf einen unbekannten Gegner einstellen kann.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
EPISODES=${EPISODES:-150000}
mkdir -p results/studie models/studie
BASE=(--pull-penalty 0.25 --set anticipatory_param=0.25 --set rl_learning_rate=0.0001 --set q_update_target_estimator_every=1000)

run() {
  name=$1; shift
  $PY -m luegenbar.train --episodes $EPISODES --eval-every 5000 --eval-games 2000 \
    --out models/studie/$name.pt --log results/studie/$name.csv $BASE "$@" \
    > results/studie/$name.log 2>&1 &
}

run J_gedaechtnis                    --memory
run K_gemischt                       --bots honest,random,suspicious
run L_gedaechtnis_gemischt           --memory --bots honest,random,suspicious
run M_gedaechtnis_gemischt_ohne_m    --memory --bots honest,random
run N_gemischt_ohne_m                --bots honest,random
wait
echo "Gedächtnis-Studie fertig."

# Wiederholung mit anderem Startwert: Ist der Unterschied stabil oder ein Zufallstreffer?
run L2_gedaechtnis_gemischt_seed2    --memory --bots honest,random,suspicious --seed 7
run K2_gemischt_seed2                --bots honest,random,suspicious --seed 7
wait
echo "Wiederholung fertig."
