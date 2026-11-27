# clickstream-pyspark-pipeline

**End-to-end κατανεμημένη επεξεργασία, βελτιστοποίηση shuffle και feature engineering σε clickstream δεδομένα με PySpark** — Medallion αρχιτεκτονική (Bronze → Silver → Gold), Data Quality Gate με Dead-Letter Queue, ποσοτική σύγκριση **naive `groupByKey`** vs **map-side combiners / Catalyst** vs **salted aggregation** (με και χωρίς AQE), sessionization, conversion funnel και user-level ML feature store.

> **TL;DR (42M events, Zipf skew 68% σε μία χώρα, Query A)**
> * Οι combiners μειώνουν το **shuffle write ~104×** (173.8 MiB → 1.67 MiB) με πανομοιότυπα αποτελέσματα.
> * Το DataFrame/Catalyst `groupBy().agg()` είναι **~15× ταχύτερο** από το ισοδύναμο RDD (6.0 s vs 89.1 s): το κόστος του PySpark RDD API είναι η σειριοποίηση κάθε γραμμής προς τον Python worker, όχι το shuffle.
> * Το salting (N=16) μειώνει τον λόγο **straggler (max/median reduce task) από 3.09× σε 1.28×** στο naive pipeline — αλλά όταν υπάρχουν ήδη combiners **κοστίζει**: 1.7× χρόνο και 9× shuffle με skew, 2.1× χρόνο και 14.5× shuffle χωρίς skew. Το *selective* (hot-key) salting περιορίζει το κόστος (2.9 MiB).
> * Με περιορισμένη μνήμη Python worker (64m) το naive pipeline κάνει **266 MiB disk spill** και το hot-key reduce task φτάνει τα **4.93 s** (median 0.74 s)· το salting το ρίχνει στο **1.03 s**, αλλά μόνο οι combiners εξαλείφουν το spill (0.3 MiB) — βλ. §6.3.
> * Data Quality Gate: **469,552 εγγραφές (1.118%) στο DLQ**, 100% recall στα ελεγχόμενα injected defects.

---

## Περιεχόμενα
1. [Αρχιτεκτονική](#1-αρχιτεκτονική-medallion)
2. [Γρήγορη εκκίνηση](#2-γρήγορη-εκκίνηση)
3. [Δομή αποθετηρίου](#3-δομή-αποθετηρίου)
4. [Στάδιο 1 — Ingestion, Data Quality & DLQ](#4-στάδιο-1--ingestion-data-quality--dead-letter-queue)
5. [Στάδιο 2 — Aggregations & skew handling](#5-στάδιο-2--βελτιστοποίηση-aggregations--skew-handling)
6. [Benchmarks](#6-benchmarks)
7. [Στάδιο 3 — Sessionization, Funnel, ML Features](#7-στάδιο-3--sessionization-conversion-funnel--ml-feature-store)
8. [Testing](#8-testing)
9. [Engineering trade-offs](#9-engineering-trade-offs)
10. [Περιορισμοί & αναπαραγωγιμότητα](#10-περιορισμοί--αναπαραγωγιμότητα)

---

## 1. Αρχιτεκτονική (Medallion)

![Medallion architecture](assets/medallion_architecture.png)

```mermaid
flowchart LR
    RAW["Raw CSV<br/>42M–100M events"] -->|StructType, PERMISSIVE| BR["Bronze<br/>Snappy Parquet<br/>+ _corrupt_record"]
    BR --> DQ{"Data Quality Gate"}
    DQ -->|valid + Zipf country| SV["Silver"]
    DQ -->|invalid + error_reason| QR["Quarantine / DLQ"]
    SV --> AGG["Aggregations<br/>naive · combiner · salted<br/>(AQE off / on)"]
    SV --> SES["Sessionization<br/>lag(event_time), 30 min"]
    SES --> GF["Gold: funnel"]
    SES --> GS["Gold: sessions"]
    GS --> GU["Gold: user_features<br/>(+ training set)"]
```

| Layer | Path | Περιεχόμενο |
|---|---|---|
| Raw | `data/raw/` | CSV(s) στη μορφή του *eCommerce Behavior Data* (Kaggle / REES46) |
| Bronze | `data/bronze/` | typed Snappy Parquet, όλες οι γραμμές (και οι χαλασμένες), lineage (`_source_file`, `_ingested_at`), `_injected_defect` |
| Silver | `data/silver/` | έγκυρα events + `country` (Zipf) |
| Quarantine | `data/quarantine/` | άκυρα events + `error_reason`, `primary_reason`, `quarantined_at`, `_dq_report.json` |
| Gold | `data/gold/` | `sessions/`, `funnel/`, `user_features/`, `user_training_set/` |

---

## 2. Γρήγορη εκκίνηση

```bash
pip install -r requirements.txt          # Python ≥3.9, Java 17/21, PySpark 3.5 ή 4.0

# Επιλογή Α: πραγματικά δεδομένα (Kaggle "eCommerce behavior data from multi category store")
#   κατεβάστε 2019-Oct.csv (~42M) ή/και 2019-Nov.csv (~67M) στο data/raw/
# Επιλογή Β: συνθετικά δεδομένα ίδιου format
make generate ROWS=42000000

make ingest              # Raw -> Bronze -> DQ gate -> Silver / Quarantine
make benchmark           # 9 παραλλαγές × 2 queries × 3 επαναλήψεις (skewed)
make benchmark-uniform   # control χωρίς skew (κόστος salting)
make benchmark-lowmem    # disk-spill πείραμα (64m Python worker)
make features            # Gold: sessions, funnel, user_features, training set
make plots               # εκτελεί notebooks/performance_plots.ipynb -> assets/*.png
make test                # pytest
make history-server      # Spark UI (History Server) στο http://localhost:18080
```

Όλα τα tunables είναι env vars (`src/config.py`): `SPARK_MASTER`, `SPARK_DRIVER_MEMORY`, `SHUFFLE_PARTITIONS` (16), `SALT_FACTOR` (16), `COUNTRY_TOP_SHARE` (0.68), `SESSION_TIMEOUT_MINUTES` (30), `TOP_K` (10), `CLICKSTREAM_DATA_DIR`.

---

## 3. Δομή αποθετηρίου

```text
clickstream-pyspark-pipeline/
├── src/
│   ├── config.py                  # SparkSession factory (memory, partitions, Kryo, AQE, event log) + paths
│   ├── generate_synthetic.py      # Kaggle-format CSV generator (για αναπαραγωγή χωρίς το dataset)
│   ├── ingestion.py               # Raw -> Bronze -> DQ gate -> Silver / Quarantine (DLQ) + Zipf country
│   ├── jobs/
│   │   ├── common.py              # κοινά schemas, dense_rank Top-K, salted Top-K
│   │   ├── runner.py              # κοινό CLI για τα pipelines
│   │   ├── naive_pipeline.py      # RDD groupByKey (χωρίς combiners/salting)
│   │   ├── combiner_pipeline.py   # reduceByKey / aggregateByKey / Catalyst groupBy().agg()
│   │   └── salted_pipeline.py     # 2-phase salting (RDD, DataFrame, selective hot-key)
│   ├── analytics_and_features.py  # sessionization, funnel, user feature store, training set
│   └── benchmarks.py              # harness: μετρικές από Spark event logs
├── tests/
│   ├── conftest.py                # local SparkSession + synthetic Silver fixture
│   ├── test_equivalence.py        # naive ≡ combiner ≡ salted (A & B, AQE on/off)
│   ├── test_data_quality.py       # κανόνες validation, DLQ routing, CSV schema enforcement
│   └── test_analytics.py          # 30-min rule, funnel, features, no label leakage
├── notebooks/performance_plots.ipynb
├── benchmarks/results/            # runs/summary/tasks CSVs, dq_report.json, gold_funnel.csv
├── scripts/                       # build_notebook.py, draw_architecture.py
├── assets/                        # διαγράμματα & γραφήματα
├── Makefile · requirements.txt · pytest.ini · .gitignore
└── README.md
```

---

## 4. Στάδιο 1 — Ingestion, Data Quality & Dead-Letter Queue

**Schema enforcement.** Τα CSV διαβάζονται με ρητό `StructType` (`event_time: Timestamp`, `product_id/category_id/user_id: Long`, `price: Double`, …) σε `PERMISSIVE` mode με `columnNameOfCorruptRecord=_corrupt_record`. Κάθε γραμμή που δεν γίνεται cast (π.χ. `price="N/A"`, χαλασμένο timestamp, κομμένη γραμμή) **δεν χάνεται**: κρατιέται με την αυθεντική της μορφή και καταλήγει στο DLQ ως `malformed_row`. Το Bronze γράφεται ως Snappy Parquet.

**Ελεγχόμενη ρύπανση & skew.**
* `--dirty-rate 0.01`: 1% των γραμμών παίρνει ακριβώς ένα από τα `null_user_id`, `null_product_id`, `negative_price`, `invalid_event_type` (σημειώνεται στο `_injected_defect` ώστε να μετρηθεί το recall του gate). Επιπλέον, τα δεδομένα έχουν «φυσικές» ανωμαλίες (τιμή 0, μη αριθμητικά πεδία), όπως και το πραγματικό αρχείο.
* `country`: ντετερμινιστική αντιστοίχιση `user_id → χώρα` με hash → uniform → αντίστροφη CDF μιας κατανομής Zipf 20 χωρών, με εκθέτη που λύνεται αριθμητικά ώστε p₁ = 0.68. Ένας χρήστης έχει πάντα την ίδια χώρα (σημαντικό για τα user features), χωρίς join.

**Κανόνες (όλοι αξιολογούνται σε κάθε γραμμή· το `error_reason` κρατά *όλους* τους παραβιασμένους):**

| Κανόνας | Παραβίαση όταν |
|---|---|
| `malformed_row` | `_corrupt_record IS NOT NULL` |
| `null_event_time` | `event_time IS NULL` |
| `null_user_id` / `null_product_id` | το ID είναι NULL |
| `invalid_event_type` | `event_type NOT IN ('view','cart','purchase')` (case-sensitive) ή NULL |
| `non_positive_price` | `price IS NULL OR price <= 0` |

**Αποτελέσματα (42M γραμμές, `data/quarantine/_dq_report.json`):**

| Μετρική | Τιμή |
|---|---:|
| Raw / Bronze | 42,000,000 |
| Silver (έγκυρες) | 41,530,448 |
| Quarantine (DLQ) | **469,552 (1.118%)** |
| `non_positive_price` | 155,136 |
| `null_product_id` | 105,006 |
| `invalid_event_type` | 104,921 |
| `null_user_id` | 104,867 |
| `malformed_row` | 8,398 (όλες έχουν επίσης `non_positive_price`) |
| Recall injected defects | 419,742 / 419,742 = **100%** |
| Μερίδιο κορυφαίας χώρας (GR) στο Silver | **68.12%** (DE 14.75%, FR 6.14%) |

![DQ & skew](assets/data_quality_and_skew.png)

---

## 5. Στάδιο 2 — Βελτιστοποίηση Aggregations & Skew Handling

* **Query A** — `count(*)`, `sum(price)` ανά `(country, event_type, category_code)` (το NULL `category_code` είναι νόμιμη ομάδα ~30% των events).
* **Query B** — Top-10 προϊόντα σε αγορές ανά χώρα με `dense_rank()` (οι ισοβαθμίες μοιράζονται rank, άρα μια χώρα μπορεί να δώσει >10 γραμμές· ίδια σημασιολογία σε όλες τις υλοποιήσεις).

Όλες οι υλοποιήσεις επιστρέφουν **το ίδιο schema** και ελέγχονται για ισοδυναμία.

| Αρχείο | Παραλλαγή | Τι κάνει |
|---|---|---|
| `naive_pipeline.py` | `rdd_groupByKey` | `groupByKey()` → όλες οι τιμές κάθε key περνούν το shuffle και υλοποιούνται σε μία λίστα σε έναν Python worker |
| `combiner_pipeline.py` | `rdd_reduceByKey` | `(1, price)` + `reduceByKey(⊕)` → map-side combine |
| | `rdd_aggregateByKey` | `aggregateByKey((0,0.0), seqOp, combOp)` |
| | `dataframe` | `groupBy().agg()` → Catalyst: `HashAggregate(partial) → Exchange → HashAggregate(final)` στη JVM |
| `salted_pipeline.py` | `rdd` | φάση 1: `groupByKey` στο `(key, salt)` (naive + salting, για απομόνωση του φαινομένου), φάση 2: `reduceByKey` στο `key` |
| | `dataframe` | φάση 1 `groupBy(keys, salt)`, φάση 2 `groupBy(keys)`· salt = `xxhash64(record) mod N` (ντετερμινιστικό) |
| | `dataframe_hot` | **selective salting**: hot keys από δείγμα 1% (μερίδιο > 1/#partitions), μόνο αυτά παίρνουν salt |

Για το Query B, μετά το salted aggregation εφαρμόζεται και **salted Top-K δύο φάσεων**: τοπικό `dense_rank ≤ K` ανά `(country, hash(product_id) mod N)` και μετά καθολικό `dense_rank` στους υποψηφίους. Είναι lossless: ένα προϊόν με καθολικό dense_rank ≤ K έχει και τοπικό ≤ K, αφού οι διακριτές τιμές πάνω του στο bucket είναι υποσύνολο των καθολικών (ελέγχεται με ισοβαθμίες στο `test_salted_top_k_handles_ties`).

Τα salted DataFrame pipelines τρέχουν **με `spark.sql.adaptive.enabled=false`** (απομόνωση του φαινομένου) **και με AQE**.

---

## 6. Benchmarks

### 6.1 Μεθοδολογία
`src/benchmarks.py` εκτελεί κάθε παραλλαγή σε **νέο SparkContext** (απομόνωση shuffle files/cache, σταθερή ρύθμιση AQE) με ενεργό **event log**. Κάθε query τρέχει σε δικό του job group και υλοποιείται με τον `noop` sink (μετράμε υπολογισμό, όχι I/O αποτελεσμάτων). Οι μετρικές διαβάζονται από τα `SparkListenerTaskEnd` events — δηλαδή τα ίδια νούμερα που δείχνει το Spark UI:

| Μετρική | Πηγή |
|---|---|
| Execution Time | wall time του action στον driver |
| Shuffle Write | Σ `Shuffle Bytes Written` |
| Disk / Memory Spill | Σ `Disk Bytes Spilled` / `Memory Bytes Spilled` (περιλαμβάνει το spill του Python `ExternalMerger`/`ExternalGroupBy`) |
| Max Task Duration (straggler) | μέγιστη διάρκεια task στο πιο ασύμμετρο **reduce** (shuffle-read) stage, και ο λόγος max/median |

Περιβάλλον: `local[*]` σε **2 vCPU / 7 GB RAM**, PySpark 4.0.1, Java 21, `spark.sql.shuffle.partitions=16`, συνθετικά δεδομένα **42M γραμμών** (μέγεθος του 2019-Oct.csv). Διάμεσος 3 επαναλήψεων (2 για τα control πειράματα). Πλήρη δεδομένα: `benchmarks/results/` (`summary_*.csv`, `runs_*.csv`, `tasks_*.csv`, `dq_report.json`, `gold_funnel.csv` — ώστε το notebook να τρέχει και χωρίς τα δεδομένα).

### 6.2 Αποτελέσματα — skewed δεδομένα (68% σε μία χώρα)

**Query A** — `(country, event_type, category_code)`

| Pipeline | AQE | Execution time | Shuffle write | Disk spill | Max reduce task | Straggler (max/median) |
|---|:-:|---:|---:|---:|---:|---:|
| naive / `groupByKey` | – | 89.1 s | 173.80 MiB | 0 | 0.76 s | **3.09×** |
| combiner / `reduceByKey` | – | 81.0 s | 1.67 MiB | 0 | 0.05 s | 1.78× |
| combiner / `aggregateByKey` | – | 76.4 s | 1.67 MiB | 0 | 0.03 s | 1.72× |
| combiner / DataFrame | off | **6.0 s** | 2.12 MiB | 0 | 0.05 s | 3.25×¹ |
| combiner / DataFrame | on | **5.7 s** | 2.12 MiB | 0 | 0.07 s | 1.15× |
| salted / RDD `groupByKey` | – | 98.7 s | 193.58 MiB | 0 | 0.39 s | **1.28×** |
| salted / DataFrame | off | 10.1 s | 19.73 MiB | 0 | 0.09 s | 3.08×¹ |
| salted / DataFrame | on | 9.9 s | 19.73 MiB | 0 | 0.10 s | 2.41×¹ |
| salted / DataFrame hot-keys | off | 12.7 s | 2.90 MiB | 0 | 0.08 s | 4.88×¹ |

¹ Στα DataFrame pipelines τα reduce tasks διαρκούν 10–100 ms, οπότε ο λόγος max/median είναι θόρυβος χρονοδρομολόγησης, όχι skew — το partial aggregation έχει ήδη εξαφανίσει το skew πριν το shuffle.

**Query B** — Top-10 products / country

| Pipeline | AQE | Execution time | Shuffle write | Max reduce task |
|---|:-:|---:|---:|---:|
| naive / `groupByKey` | – | 7.7 s | 13.85 MiB | 0.31 s |
| combiner / `reduceByKey` | – | 7.5 s | 13.37 MiB | 0.27 s |
| combiner / `aggregateByKey` | – | 7.3 s | 13.37 MiB | 0.21 s |
| combiner / DataFrame | off | 4.9 s | 14.78 MiB | 0.28 s |
| combiner / DataFrame | on | **4.2 s** | 14.62 MiB | 0.29 s |
| salted / RDD | – | 11.0 s | 31.79 MiB | 0.50 s |
| salted / DataFrame | off | 7.1 s | 34.63 MiB | 0.19 s |
| salted / DataFrame | on | 7.1 s | 33.66 MiB | 0.22 s |
| salted / DataFrame hot-keys | off | 7.6 s | 24.86 MiB | 0.47 s |

![Query A](assets/benchmark_query_a.png)
![Query B](assets/benchmark_query_b.png)

### 6.3 Disk spill υπό πίεση μνήμης (`spark.python.worker.memory=64m`)

Το ίδιο Query A με `spark.python.worker.memory=64m` (μικρός executor), διάμεσος 2 επαναλήψεων (`summary_lowmem.csv`):

| Pipeline | Χρόνος | Shuffle write | Disk spill | Memory spill | Max reduce task | Median reduce task |
|---|---:|---:|---:|---:|---:|---:|
| naive / `groupByKey` | 94.8 s | 174.3 MiB | **266.5 MiB** | 577.5 MiB | **4.93 s** | 0.74 s |
| combiner / `reduceByKey` | 82.6 s | 1.7 MiB | **0.3 MiB** | 1.0 MiB | 0.04 s | 0.02 s |
| salted / RDD `groupByKey` | 116.3 s | 196.8 MiB | 278.2 MiB | 399.0 MiB | **1.03 s** | 0.92 s |

Ανάλυση ανά stage (`tasks_lowmem.csv`): στο naive το spill μοιράζεται σε map (123 MiB — το map-side «πακετάρισμα» λιστών του PySpark `groupByKey`) και reduce (142 MiB). Στο reduce stage η ομάδα του hot key δεν χωρά στη μνήμη, οπότε το task της γίνεται **6.6× πιο αργό** από το median (με 512m ήταν 3.1×) — η πίεση μνήμης πολλαπλασιάζει το straggler. Το salting σπάει την ομάδα σε 16 κομμάτια: το μέγιστο reduce task πέφτει **4.93 → 1.03 s**, αλλά ο συνολικός όγκος που spill-άρεται μένει ίδιος (το salting μοιράζει, δεν μειώνει δεδομένα) και ο χρόνος αυξάνεται λόγω του δεύτερου shuffle σε 2 cores. Μόνο ο combiner μειώνει τον όγκο, άρα και το spill (~900×).

![Spill](assets/spill_lowmem.png)

### 6.4 Control: κόστος salting **χωρίς** skew (uniform χώρες, Query A)

| Pipeline | Χρόνος (Zipf) | Χρόνος (uniform) | Shuffle (Zipf) | Shuffle (uniform) | Straggler (Zipf → uniform) |
|---|---:|---:|---:|---:|---:|
| naive / `groupByKey` | 89.1 s | 87.8 s | 173.8 MiB | 179.2 MiB | 3.09× → **1.41×** |
| salted / RDD | 98.7 s | 109.2 s | 193.6 MiB | 207.8 MiB | 1.28× → 1.13× |
| combiner / DataFrame | 6.0 s | 5.8 s | 2.12 MiB | 2.26 MiB | — |
| salted / DataFrame | 10.1 s | **12.5 s** | 19.7 MiB | **32.9 MiB** | — |
| salted / DataFrame hot-keys | 12.7 s | 9.7 s | 2.9 MiB | 3.4 MiB | — |

![Salting cost](assets/salting_cost_uniform_vs_zipf.png)

### 6.5 Spark UI evidence — Event Timeline

Τα παρακάτω είναι το *Event Timeline* του Spark UI ανακατασκευασμένο από τα event logs (κάθε μπάρα = task, μία γραμμή ανά ταυτόχρονο slot), εστιασμένο στο reduce stage του Query A. Στο naive pipeline ένα task (το hot key `(GR, view, NULL)`, ~19% όλων των events) κρατά το stage ανοιχτό· με salting το ίδιο φορτίο μοιράζεται σε 16 tasks (longest task 0.76 s → 0.43 s). Σε 2 cores το stage span δεν μικραίνει (1.92 s → 2.61 s, λόγω επιπλέον έργου)· σε cluster με ≥16 slots το span ≈ longest task.

![Timeline RDD](assets/timeline_rdd.png)
![Straggler tasks](assets/straggler_tasks.png)
![Timeline DataFrame](assets/timeline_dataframe.png)

Για **πραγματικά screenshots** του UI: `make history-server` και άνοιγμα του `http://localhost:18080` — τα event logs κάθε run βρίσκονται στο `spark-events/` (ένα application ανά παραλλαγή/επανάληψη, π.χ. `bench-naive-rdd_groupByKey-r1`). Αποθηκεύστε τα στιγμιότυπα στο `assets/`.

### 6.6 Ερμηνεία

1. **Combiners = τάξεις μεγέθους λιγότερο shuffle.** `173.8 → 1.67 MiB` (~104×) για το Query A. Στο Query B το κέρδος είναι ~0: τα keys `(country, product_id)` των αγορών είναι σχεδόν μοναδικά μέσα σε κάθε map partition, άρα δεν υπάρχει τίποτα να συνδυαστεί. Οι combiners βοηθούν ανάλογα με τον **λόγο γραμμών/διακριτών keys ανά partition**.
2. **Στο PySpark, το API μετρά περισσότερο από το shuffle.** Τα τρία RDD pipelines του Query A διαφέρουν λίγο σε χρόνο (76–99 s) παρότι το shuffle τους διαφέρει 100×: το ~90% του χρόνου είναι το map stage, όπου κάθε μία από τις 41.5M γραμμές σειριοποιείται JVM → Python (βλ. timeline). Το DataFrame API μένει στη JVM (Tungsten/whole-stage codegen) και είναι ~15× ταχύτερο.
3. **Το salting λύνει το straggler, όχι το throughput.** Στο naive pipeline το salting πάει το max/median από 3.09× σε 1.28× και το μέγιστο reduce task από 0.76 s σε 0.39 s. Το συνολικό wall time δεν βελτιώνεται εδώ, γιατί (α) με 2 cores ο χρόνος ορίζεται από το συνολικό έργο και όχι από το μεγαλύτερο task και (β) το PySpark `groupByKey` ήδη «πακετάρει» τιμές σε λίστες στο map side, οπότε το reduce stage είναι μικρό. Σε cluster με ≥16 slots ο χρόνος του stage ≈ max task, και εκεί το κέρδος μεταφράζεται απευθείας σε wall time· επίσης όταν η ομάδα του hot key δεν χωρά στη μνήμη (§6.3).
4. **Με combiners, το salting είναι καθαρό κόστος.** Το partial aggregation στέλνει ≤1 γραμμή ανά (key, map task), οπότε το hot key δεν φτάνει ποτέ «βαρύ» στο reducer. Το salting πολλαπλασιάζει τα keys ×N (shuffle 2.1 → 19.7 MiB) και προσθέτει δεύτερο shuffle (1.7× χρόνος). Χωρίς skew η επιβάρυνση γίνεται 2.1× χρόνος / 14.5× shuffle. Το selective salting κρατά το shuffle κοντά στο baseline (2.9 MiB).
5. **AQE.** Το AQE συγχωνεύει μικρά post-shuffle partitions (58 → 44 tasks στο Query A) και δίνει μικρή βελτίωση· **δεν σπάει skewed partitions σε aggregations** (το `skewJoin` εφαρμόζεται μόνο σε sort-merge joins), γι' αυτό τα salted pipelines με/χωρίς AQE έχουν πρακτικά ίδιο shuffle.

---

## 7. Στάδιο 3 — Sessionization, Conversion Funnel & ML Feature Store

**Sessionization.** Το `user_session` του Kaggle αγνοείται σκόπιμα· οι συνεδρίες ανακατασκευάζονται από τη συμπεριφορά:

```python
w   = Window.partitionBy("user_id").orderBy("event_time", "event_type", "product_id")
gap = event_time.cast("long") - lag(event_time.cast("long")).over(w)
new = when(gap.isNull() | (gap > 30*60), 1).otherwise(0)      # >30 min αδράνεια
session_seq = sum(new).over(w.rowsBetween(unboundedPreceding, currentRow))
```
Gap ακριβώς 30 λεπτά = ίδια συνεδρία (ελέγχεται στα tests).

**Funnel.** Ανά `(session, country, category)` σημαίες view/cart/purchase, με **εμφωλευμένα** στάδια ώστε οι λόγοι να είναι στο [0, 1]: `carted = view ∧ cart`, `purchased = view ∧ cart ∧ purchase`. Εξάγονται `view_to_cart_rate`, `cart_to_purchase_rate`, `view_to_purchase_rate` και οι «χαλαρές» μετρήσεις (`sessions_with_cart_any`, `sessions_with_purchase_any`) επειδή στα πραγματικά δεδομένα υπάρχουν αγορές χωρίς καταγεγραμμένο cart. NULL category → `unknown`· ποσοστό χωρίς carts → NULL (όχι 0).

**User feature table (`data/gold/user_features/`, μία γραμμή ανά `user_id`):**

| Feature | Ορισμός |
|---|---|
| `total_views`, `total_carts`, `total_purchases` | πλήθος ανά τύπο |
| `cart_to_view_ratio` | carts / views (NULL αν 0 views) |
| `avg_viewed_price`, `max_viewed_price` | πάνω σε view events |
| `total_spend` | Σ τιμών αγορών |
| `n_sessions`, `avg_session_duration_seconds`, `avg_events_per_session` | από `gold/sessions` |
| `favorite_category` | συχνότερη μη-NULL κατηγορία (ισοβαθμία → αλφαβητικά) |
| `distinct_products`, `distinct_categories`, `first_seen`, `last_seen`, `recency_days` | επιπλέον |

**Leakage-free training set.** Το `total_purchases` είναι ουσιαστικά ο στόχος αν χρησιμοποιηθεί ως feature για «θα αγοράσει;». Με `--label-cutoff 2019-10-24` παράγεται και το `user_training_set/`: features **μόνο** από events πριν το cutoff, label `purchased_after_cutoff` από events μετά.

**Αποτελέσματα (42M):** 13,517,836 sessions · 580 γραμμές funnel (20 χώρες × 29 κατηγορίες) · 2,333,219 χρήστες · training set 2,328,290 χρήστες με 11.3% θετικά. Χρόνοι: sessions 184 s, funnel 38 s, features 232 s, training set 217 s.

![Funnel](assets/funnel_top_country.png)

> Τα ποσοστά μετατροπής είναι συνθετικά — δείχνουν ότι ο υπολογισμός δουλεύει, όχι συμπεριφορά πραγματικών πελατών.

---

## 8. Testing

```bash
make test        # 43 tests, ~45 s σε 2 cores
```

* **`test_equivalence.py`** — Query A & B για **9 υλοποιήσεις** (combiner ×3, DataFrame με/χωρίς AQE, salted RDD/DataFrame/hot-keys, salt factor 3 και 16) έναντι του naive baseline, πάνω σε δεδομένα που περνούν από το πραγματικό Raw → Bronze → Silver path. Ακέραιοι/κλειδιά: ακριβής ισότητα· αθροίσματα float: `rel_tol=1e-9` (η σειρά άθροισης διαφέρει). Επιπλέον test ισοβαθμιών για το salted Top-K.
* **`test_data_quality.py`** — κάθε κανόνας μεμονωμένα και σε συνδυασμό, εξαντλητικός & ξένος διαχωρισμός (valid + DLQ = input), διατήρηση του αυθεντικού payload, CSV με κακή τιμή / κακό timestamp / κομμένη γραμμή, 100% recall των injected defects, Zipf μερίδιο και ντετερμινισμός της χώρας.
* **`test_analytics.py`** — όριο 30 λεπτών (ακριβώς 30' = ίδια συνεδρία, 30'01'' = νέα), διάρκειες, funnel rates (και NULL όταν δεν υπάρχουν carts), όλα τα user features, απουσία label leakage.

---

## 9. Engineering trade-offs

### 9.1 Αλγεβρικές απαιτήσεις των combiners
Το `reduceByKey(f)` εφαρμόζει το `f` σε αυθαίρετη σειρά και ομαδοποίηση: μέσα σε κάθε map partition, μετά ξανά μετά το shuffle, ενδεχομένως και μετά από spill. Αυτό είναι σωστό μόνο αν η πράξη είναι **προσεταιριστική** (`(a⊕b)⊕c = a⊕(b⊕c)`) και **αντιμεταθετική** (`a⊕b = b⊕a`), δηλαδή το state σχηματίζει commutative monoid (με ουδέτερο στοιχείο το zero value του `aggregateByKey`).
* `count`, `sum`, `min`, `max` ✔. Το **`avg` δεν** είναι — γι' αυτό μεταφέρεται το ζεύγος `(sum, count)` και η διαίρεση γίνεται στο τέλος.
* `median`, ακριβές `percentile`, `collect_list` με σειρά, `first/last` δεν έχουν σταθερό συνδυασμό· χρειάζονται είτε πλήρες group είτε προσεγγιστικά sketches (`approx_percentile`, HyperLogLog για `approx_count_distinct`).
* Η πρόσθεση float είναι προσεταιριστική μόνο κατά προσέγγιση: διαφορετικό partitioning ⇒ διαφορές στο τελευταίο bit. Για χρήματα σε παραγωγή: `DecimalType` ή ακέραια λεπτά· στα tests: σύγκριση με ανοχή.
* Το `aggregateByKey` επιτρέπει διαφορετικό τύπο state από τον τύπο της τιμής (εδώ `float → (int, float)`) χωρίς το ενδιάμεσο `mapValues` του `reduceByKey`.

### 9.2 Το κόστος του salting
* **Δύο shuffles** αντί για ένα και **×N keys** στη φάση 1 (μέχρι N partial γραμμές ανά key ανά map task).
* Ισχύει μόνο για αλγεβρικά aggregates (η φάση 2 συνδυάζει partial states). Για `countDistinct` χρειάζεται salt πάνω στο ίδιο το distinct πεδίο, για median δεν δουλεύει απευθείας.
* Όταν υπάρχουν ήδη combiners, το skew στο reduce side είναι αμελητέο και το salting είναι καθαρό κόστος (§6.4). Αξίζει όταν η ομαδοποίηση **δεν** μπορεί να γίνει map-side: `groupByKey`/UDAF χωρίς partial merge, window functions ανά skewed key, και κυρίως **skewed joins** (salt στη μεγάλη πλευρά, replication ×N στη μικρή).
* Το N είναι trade-off: πολύ μικρό → παραμένει straggler, πολύ μεγάλο → overhead φάσης 2. Πρακτικός κανόνας: N ≈ (μέγεθος hot key) / (επιθυμητό μέγεθος partition). Το **selective salting** εφαρμόζει το κόστος μόνο στα hot keys, με κόστος ένα sampling job και τον κίνδυνο να χαθεί hot key που δεν φάνηκε στο δείγμα.
* Το salt εδώ είναι ντετερμινιστικό (hash των πεδίων της εγγραφής), ώστε επανεκτέλεση task μετά από αποτυχία να δίνει ίδια ανάθεση.

### 9.3 Ο ρόλος του Adaptive Query Execution (Spark 3.x/4.x)
Το AQE επανασχεδιάζει το query **ανάμεσα στα stages**, με βάση τα πραγματικά μεγέθη των shuffle outputs:
* **Coalesce shuffle partitions**: ενώνει μικρά partitions (εδώ 16 → λιγότερα tasks). Βοηθά με το «πολλά μικρά tasks», όχι με το skew.
* **Skew join optimization**: χωρίζει skewed partitions (>`skewedPartitionFactor`×median και >`skewedPartitionThresholdInBytes`) σε υπο-partitions και αναπαράγει την άλλη πλευρά — **μόνο σε sort-merge joins**. Δεν εφαρμόζεται σε `groupBy`/aggregations ούτε σε window functions.
* **Join strategy switching** (SMJ → broadcast hash join όταν η μία πλευρά αποδειχθεί μικρή).
* Δεν επηρεάζει καθόλου RDD pipelines.

Συμπέρασμα: για aggregations το AQE συμπληρώνει, δεν αντικαθιστά, combiners/salting· γι' αυτό τα πειράματα τρέχουν πρώτα με AQE off (απομόνωση) και μετά on.

### 9.4 Λοιπές επιλογές
* **Kryo**: ενεργό στο `config.py`, αλλά στο PySpark τα RDDs μεταφέρουν ήδη pickled `byte[]` και τα DataFrames σειριοποιούνται ως UnsafeRow, οπότε το όφελος περιορίζεται σε broadcast/caching JVM αντικειμένων.
* **`dense_rank` vs `row_number`**: το `dense_rank` είναι ντετερμινιστικό με ισοβαθμίες (μπορεί να δώσει >K γραμμές), το `row_number` όχι — απαραίτητο για να είναι ελέγξιμη η ισοδυναμία.
* **NULL σε RDD keys (bug που βρέθηκε από το spill πείραμα)**: όταν ο Python `ExternalMerger` κάνει spill, **ταξινομεί** τα keys· το `(GR, "view", None)` δεν συγκρίνεται με `(GR, "view", "tv")` στην Python 3 (`TypeError: '<' not supported between 'NoneType' and 'str'`). Χωρίς spill το bug είναι αόρατο — εμφανίστηκε μόνο με 64m worker memory. Λύση: sentinel για NULL μέσα στα RDD keys και αποκωδικοποίηση στην έξοδο (`common.enc/dec`)· regression test: `test_rdd_pipelines_survive_python_spill` (εξαναγκάζει spill με 1m). Το DataFrame API δεν έχει το πρόβλημα (UnsafeRow σύγκριση με null ordering).
* **Skew στο sessionization**: το `Window.partitionBy("user_id")` υποφέρει από power users / bots (χιλιάδες events). Σε πραγματικά δεδομένα αξίζει φιλτράρισμα bots ή προ-partitioning ανά ημέρα.

---

## 10. Περιορισμοί & αναπαραγωγιμότητα

* **Δεδομένα.** Τα benchmarks του README έτρεξαν σε **συνθετικά** δεδομένα 42M γραμμών με το format, τους τύπους και τις βασικές κατανομές του Kaggle αρχείου (`src/generate_synthetic.py`), επειδή το αρχείο δεν μπορεί να αναδιανεμηθεί. Ο κώδικας τρέχει αμετάβλητος στο πραγματικό `2019-Oct.csv` / `2019-Nov.csv` (`make ingest` με τα CSV στο `data/raw/`).
* **Υλικό.** 2 vCPU σε `local[*]`: το shuffle γράφεται σε τοπικό δίσκο (οι μετρικές bytes/spill είναι πραγματικές), αλλά δεν υπάρχει network transfer και ο λίγος παραλληλισμός υποεκτιμά το κέρδος του salting στο wall time (§6.6.3). Σε cluster αναμένεται μεγαλύτερη διαφορά naive/combiner (network) και σαφέστερο κέρδος salting.
* **Σειρά μετρήσεων.** Οι πίνακες §6.2/§6.4 μετρήθηκαν πριν τη διόρθωση NULL-key (§9.4), που προσθέτει μία κλήση συνάρτησης ανά γραμμή στα RDD pipelines του Query A· ο πίνακας §6.3 μετά από αυτήν. Για απολύτως ομοιογενή νούμερα: `make benchmark benchmark-uniform`.
* **Θόρυβος.** Διάμεσος 3 επαναλήψεων· τα DataFrame tasks είναι λίγων ms, οπότε οι λόγοι straggler τους δεν είναι σημαντικοί.
* **Spark UI.** Τα timelines είναι ανακατασκευές από event logs· τα αρχεία των logs περιλαμβάνονται στο `spark-events/` μετά από κάθε `make benchmark` για προβολή στον History Server.
