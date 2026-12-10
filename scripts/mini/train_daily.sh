#!/bin/zsh
# Window "daily": the 2016+ all-sources daily model (1/5/20-day horizons), two seeds, then test reports.
cd ~/Projects/mlsp_project
COMMON=(--extra true --train-start 2016-03-01 --val-start 2024-01-01 --test-start 2025-01-01 --ema 0.999 --val-stride 1
        --epochs 15 --lr 2e-4 --dropout 0.25 --weight-decay 0.1 --patience 6)
for run seed in daily_full 0 daily_full_s1 1; do
  for i in 1 2 3; do caffeinate -i .venv/bin/python -u src/train.py --run $run --seed $seed $COMMON && break; sleep 120; done
done
caffeinate -i .venv/bin/python -W ignore src/evaluate.py --run daily_full
caffeinate -i .venv/bin/python -W ignore src/evaluate.py --run daily_full,daily_full_s1
caffeinate -i .venv/bin/python -W ignore src/evaluate.py --run v2,v2s1,main --val-start 2024-01-01 --test-start 2025-01-01
touch runs/daily_full.DONE; echo "$(date) DAILY DONE"
exec zsh
