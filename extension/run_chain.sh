#!/bin/zsh
# Run the long revision experiments one after another, logging each to results/log_<name>.txt.
# select_cr.py and the cr_transfer, noisy_opt and cr_spsa_box experiments are run separately afterwards.
cd "$(dirname "$0")"
for e in pce_common baselines cr_inherited cr_calibrate config_controls; do
  python3 revision_experiments.py $e > results/log_$e.txt 2>&1
done
echo ALLDONE > results/chain_done.txt
