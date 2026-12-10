#!/bin/zsh
# Window "check": is the daily_full edge real? ablations + a control model without the extra block.
cd ~/Projects/mlsp_project
E=(--val-start 2024-01-01 --test-start 2025-01-01)
caffeinate -i .venv/bin/python -W ignore src/evaluate.py --run daily_full,daily_full_s1 $E --extra-mode zero --tag zero
caffeinate -i .venv/bin/python -W ignore src/evaluate.py --run daily_full,daily_full_s1 $E --extra-mode lag1 --tag lag1
COMMON=(--extra false --train-start 2016-03-01 --val-start 2024-01-01 --test-start 2025-01-01 --ema 0.999 --val-stride 1
        --epochs 15 --lr 2e-4 --dropout 0.25 --weight-decay 0.1 --patience 6)
for run seed in daily_base 0 daily_base_s1 1; do
  for i in 1 2 3; do caffeinate -i .venv/bin/python -u src/train.py --run $run --seed $seed $COMMON && break; sleep 120; done
done
caffeinate -i .venv/bin/python -W ignore src/evaluate.py --run daily_base,daily_base_s1 $E
touch runs/checks.DONE; echo "$(date) CHECKS DONE"
exec zsh
