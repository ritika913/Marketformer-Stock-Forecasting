PY := .venv/bin/python
RUN ?= main

.PHONY: setup data train eval predict predict-offline refresh

setup:
	python3 -m venv .venv && $(PY) -m pip install -r requirements.txt

# download + build panel + features + historical analogs (~5 min)
data:
	$(PY) src/data_build.py && $(PY) src/features.py && $(PY) -u src/analogs.py

# Ctrl-C saves and stops; run again to resume
train:
	$(PY) -u src/train.py --run $(RUN)

eval:
	$(PY) src/evaluate.py --run $(RUN)

# live: pulls the newest daily bars from Yahoo and forecasts from the latest close.
#   make predict ARGS="NVDA AMD"     make predict ARGS="--top 15"     make predict ARGS="--intraday NVDA"
predict:
	$(PY) -W ignore src/predict.py --run $(RUN) $(ARGS)

# no download: as of the HF dataset's last day
predict-offline:
	$(PY) -W ignore src/predict.py --run $(RUN) --offline $(ARGS)

# pull the newest HF snapshot (needed for fresh Google Trends, or before retraining), then rebuild.
# Don't run while training: it rewrites the arrays the trainer loads on resume.
refresh:
	rm -rf data/raw/us_parquet data/raw/macro data/live_cache && $(MAKE) data

# ---- intraday (5-minute) model -------------------------------------------------------
IRUN ?= intra

# Alpaca 5-min bars 2016 -> now (~4 h first time, minutes to update) + macro proxies + training arrays
intra-data:
	$(PY) -u src/alpaca_fetch.py && $(PY) -u src/alpaca_fetch.py --extra && $(PY) -u src/intra_build.py

# ~19 h for the full schedule; Ctrl-C saves, run again to resume
intra-train:
	$(PY) -u src/intra_train.py --run $(IRUN)

intra-eval:
	$(PY) -W ignore src/intra_eval.py --run $(IRUN)

#   make intra-predict ARGS="NVDA AMD"    make intra-predict ARGS="--top 10"
#   make intra-predict ARGS='--at "2026-10-02 11:00" NVDA'
intra-predict:
	$(PY) -W ignore src/intra_predict.py --run $(IRUN) $(ARGS)

# news: Benzinga articles via Alpaca (2016 -> now), FinBERT sentiment, 5-min news features (~1.5 h first time)
news-data:
	$(PY) -u src/news_fetch.py && $(PY) -W ignore -u src/news_sentiment.py && $(PY) -W ignore -u src/news_features.py

# free alternative data: FINRA short volume + short interest, CBOE vol indices, macro calendar, Wikipedia views
# (run once a day before using intra-predict with the full model; Wikipedia takes ~50 min at the anonymous rate limit)
alt-data:
	$(PY) -W ignore -u src/alt_data.py all

# rebuild every intraday feature block from the raw data (after intra-data / news-data / alt-data)
intra-features:
	$(PY) -W ignore -u src/news_features.py && $(PY) -W ignore -u src/extra_intra.py && \
	$(PY) -W ignore -u src/event_features.py && $(PY) -W ignore -u src/extra_daily.py

# ---- the combined forecast: intraday + overnight-news opening move + 1/5/20-day ---------------
#   make forecast ARGS="NVDA AMD"     make forecast ARGS="--top 15"
forecast:
	$(PY) -W ignore src/forecast.py $(ARGS)
