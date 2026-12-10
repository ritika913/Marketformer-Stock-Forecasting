#!/bin/zsh
# Waits for the intraday run to finish, then trains + evaluates the news-reading model.
cd ~/Projects/mlsp_project
echo "$(date) waiting for intra_news2 (pid 24376)"
while kill -0 24376 2>/dev/null; do sleep 60; done
echo "$(date) starting news model"
for i in 1 2 3; do .venv/bin/python -W ignore -u src/news_model.py train && break; echo "$(date) training stopped, retrying in 2 min"; sleep 120; done
.venv/bin/python -W ignore -u src/news_model.py eval --split test
.venv/bin/python -W ignore -u src/news_model.py eval --split val
echo "$(date) NEWS_MODEL_DONE"
