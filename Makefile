PYTHON  ?= python
ROWS    ?= 42000000
FILES   ?= 16
REPEATS ?= 3
DIRTY   ?= 0.01
CUTOFF  ?= 2019-10-24

SPARK_HOME ?= $(shell $(PYTHON) -c "import pyspark,os;print(os.path.dirname(pyspark.__file__))")

.PHONY: history-server help install generate ingest benchmark benchmark-uniform benchmark-lowmem features plots test all clean clean-all

help:            ## show this help
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-18s %s\n", $$1, $$2}'

install:         ## install Python dependencies
	$(PYTHON) -m pip install -r requirements.txt

generate:        ## synthetic Kaggle-format CSV into data/raw (skip if you downloaded the real files)
	$(PYTHON) -m src.generate_synthetic --rows $(ROWS) --files $(FILES)

ingest:          ## Raw CSV -> Bronze -> DQ gate -> Silver + Quarantine (DLQ)
	$(PYTHON) -m src.ingestion --dirty-rate $(DIRTY)

benchmark:       ## naive vs combiner vs salted (skewed data), metrics from event logs
	$(PYTHON) -m src.benchmarks --repeats $(REPEATS) --skew zipf

benchmark-uniform: ## control experiment without skew (cost of salting)
	$(PYTHON) -m src.benchmarks --repeats $(REPEATS) --skew uniform

features:        ## Gold: sessions, funnel, user feature table (+ leakage-free training set)
	$(PYTHON) -m src.analytics_and_features --label-cutoff $(CUTOFF)

plots:           ## execute the notebook -> assets/*.png
	cd notebooks && $(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace performance_plots.ipynb

test:            ## pytest (equivalence + data quality + analytics)
	$(PYTHON) -m pytest -q

history-server:  ## Spark History Server on http://localhost:18080 over ./spark-events (for UI screenshots)
	SPARK_HISTORY_OPTS="-Dspark.history.fs.logDirectory=file://$(CURDIR)/spark-events" $(SPARK_HOME)/sbin/start-history-server.sh

benchmark-lowmem: ## RDD pipelines with a 64m Python worker budget (disk-spill experiment)
	$(PYTHON) -m src.benchmarks --repeats 2 --tag lowmem --python-worker-memory 64m --variants naive/rdd_groupByKey salted/rdd_groupByKey combiner/rdd_reduceByKey

all: ingest benchmark benchmark-uniform benchmark-lowmem features plots test  ## full pipeline on data/raw

clean:           ## remove derived layers (keeps data/raw) and event logs
	rm -rf data/bronze data/silver data/quarantine data/gold spark-events spark-warehouse

clean-all: clean ## also remove raw data
	rm -rf data/raw
