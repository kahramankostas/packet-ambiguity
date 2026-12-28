#!/usr/bin/env bash
# Run every experiment of the letter. Needs the six files in data/ (see README).
set -e
cd "$(dirname "$0")"
amb() { python src/ambiguity.py "$@"; }

amb data/aalto.csv.gz      results/ambiguity/aalto      --repeats 5
amb data/moniotr.csv.gz    results/ambiguity/moniotr_us --repeats 3 --only-lab us
amb data/moniotr.csv.gz    results/ambiguity/moniotr_uk --repeats 3 --only-lab uk
amb data/cic_idle.csv.gz   results/ambiguity/cic_idle   --repeats 2
amb data/cic_active.csv.gz results/ambiguity/cic_active --repeats 2
amb data/unsw2016.csv.gz   results/ambiguity/unsw2016   --repeats 2
amb data/unsw2018.csv.gz   results/ambiguity/unsw2018   --repeats 2

# XGBoost instead of a random forest
for d in aalto unsw2016 unsw2018; do amb data/$d.csv.gz results/ambiguity/${d}_xgb --repeats 1 --model xgb; done

# Training and testing in different labs or years
amb data/moniotr.csv.gz results/ambiguity/us_to_uk --train-lab us --test-lab uk --repeats 5
amb data/moniotr.csv.gz results/ambiguity/uk_to_us --train-lab uk --test-lab us --repeats 5
amb data/unsw2016.csv.gz data/unsw2018.csv.gz results/ambiguity/unsw2016_to_2018 --train-lab unsw2016 --test-lab unsw2018 --repeats 3
amb data/unsw2016.csv.gz data/unsw2018.csv.gz results/ambiguity/unsw2018_to_2016 --train-lab unsw2018 --test-lab unsw2016 --repeats 3

for exp in volume interventions; do
  for d in aalto cic_idle cic_active unsw2016 unsw2018; do python src/$exp.py data/$d.csv.gz results/$exp/$d; done
  for lab in us uk; do python src/$exp.py data/moniotr.csv.gz results/$exp/moniotr_$lab --only-lab $lab; done
done
python src/interventions.py data/aalto.csv.gz results/interventions/aalto_rf --model rf
python src/make_outputs.py
