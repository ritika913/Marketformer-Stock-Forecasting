#!/bin/zsh
# Window "full": waits until the daily block has been rebuilt WITH insider trades, then trains/evaluates intra_full.
cd ~/Projects/mlsp_project
echo "$(date) waiting for the insider-complete daily block (data/raw/alt/insider_trades.parquet + rebuilt extra_daily)..."
while true; do
  if [ -f data/raw/alt/insider_trades.parquet ] && [ -f data/intra/extra_daily_meta.npz ] && \
     [ data/intra/extra_daily_meta.npz -nt data/raw/alt/insider_trades.parquet ] && ! pgrep -f extra_daily.py >/dev/null; then break; fi
  sleep 60
done
echo "$(date) starting intra_full"
for i in 1 2 3; do caffeinate -i .venv/bin/python -u src/intra_train.py --run intra_full && break; echo "$(date) retry in 2 min"; sleep 120; done
caffeinate -i .venv/bin/python -W ignore src/intra_eval.py --run intra_full
caffeinate -i .venv/bin/python -W ignore src/intra_eval.py --run intra_news2,intra_full
touch runs/intra_full.DONE; echo "$(date) INTRA_FULL DONE"
exec zsh
