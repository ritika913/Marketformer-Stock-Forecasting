#!/bin/zsh
# Window "news": waits for intra_news2, trains the news-reading model, writes test/val reports.
cd ~/Projects/mlsp_project
echo "$(date) waiting for intra_news2 to finish..."
while pgrep -f "intra_train.py --run intra_news2" >/dev/null; do sleep 60; done
echo "$(date) starting news model"
for i in 1 2 3; do caffeinate -i .venv/bin/python -W ignore -u src/news_model.py train && break; echo "$(date) retry in 2 min"; sleep 120; done
caffeinate -i .venv/bin/python -W ignore -u src/news_model.py eval --split test
caffeinate -i .venv/bin/python -W ignore -u src/news_model.py eval --split val
touch runs/news_model.DONE; echo "$(date) NEWS MODEL DONE"
exec zsh
