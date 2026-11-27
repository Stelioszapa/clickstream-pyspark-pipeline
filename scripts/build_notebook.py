"""Builds notebooks/performance_plots.ipynb (kept as code so the notebook is reviewable)."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# Performance plots — naive vs combiner vs salted

Reads the CSVs written by `src/benchmarks.py` (`benchmarks/results/`), the DQ report
(`data/quarantine/_dq_report.json`) and the Gold funnel, and exports every figure to `assets/`.
Run with `make plots` (or *Run All*).""")

code("""from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RES, ASSETS = ROOT / "benchmarks" / "results", ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

# Validated categorical slots (light mode): 1 blue, 2 orange, 3 aqua -> one per pipeline family
FAMILY_COLOR = {"naive": "#257de0", "combiner": "#f47230", "salted": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
})

summary = pd.read_csv(RES / "summary_zipf.csv")
uniform = pd.read_csv(RES / "summary_uniform.csv") if (RES / "summary_uniform.csv").exists() else None
tasks = pd.read_csv(RES / "tasks_zipf.csv")
order = list(dict.fromkeys(summary["variant"]))
summary["family"] = summary["variant"].str.split("/").str[0]
MiB = 2 ** 20
summary[["variant", "query", "wall_s", "shuffle_write_bytes", "disk_spill_bytes",
         "straggler_stage_max_s", "straggler_ratio"]]""")

md("## 1. Benchmark overview (skewed data, median of repeats)")
code("""def hbars(ax, df, col, title, fmt, scale=1.0, log=False):
    df = df.set_index("variant").loc[[v for v in order if v in set(df.variant)]].iloc[::-1]
    vals = df[col] / scale
    colors = [FAMILY_COLOR[v.split("/")[0]] for v in df.index]
    ax.barh(df.index, vals, color=colors, height=0.6, edgecolor="white", linewidth=2)
    for y, v in enumerate(vals):
        ax.text(v, y, " " + fmt(v), va="center", fontsize=8.5, color=TEXT)
    if log:
        ax.set_xscale("log")
    elif vals.max() == 0:
        ax.set_xlim(0, 1); ax.set_xticks([])
        ax.text(0.5, -0.9, "no spill at default\\nspark.python.worker.memory", ha="center",
                fontsize=8.5, color=TEXT2)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.25)

metrics = [("wall_s", "Execution time (s)", lambda v: f"{v:.1f}s", 1, False),
           ("shuffle_write_bytes", "Shuffle write (MiB, log)", lambda v: f"{v:,.2f}", MiB, True),
           ("disk_spill_bytes", "Disk spill (MiB)", lambda v: f"{v:,.0f}", MiB, False),
           ("straggler_stage_max_s", "Max reduce-task duration (s)", lambda v: f"{v:.2f}s", 1, False)]
for q in ("query_a", "query_b"):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
    for ax, (col, title, fmt, scale, log) in zip(axes, metrics):
        d = summary[summary["query"] == q].copy()
        if log:
            d[col] = d[col].clip(lower=1)
        hbars(ax, d, col, title, fmt, scale, log)
    label = {"query_a": "Query A — count & revenue per (country, event_type, category)",
             "query_b": "Query B — Top-10 purchased products per country"}[q]
    fig.suptitle(label, x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOR.values()]
    fig.legend(handles, FAMILY_COLOR.keys(), loc="upper right", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / f"benchmark_{q}.png", bbox_inches="tight")
    plt.show()""")

md("""## 2. Straggler evidence — reduce-stage task durations

Each dot is one task of the most skewed shuffle-read stage. With skew, the naive pipeline has one
task far above the rest; salting spreads the hot key over N tasks.""")
code("""def straggler_stage(df):
    red = df[df.shuffle_read_bytes > 0]
    if red.empty:
        return red
    sid = red.groupby("stage_id")["duration_ms"].max().idxmax()
    return red[red.stage_id == sid]

pick = ["naive/rdd_groupByKey", "salted/rdd_groupByKey", "combiner/dataframe", "salted/dataframe"]
fig, ax = plt.subplots(figsize=(10, 3.6))
for i, v in enumerate(pick):
    st = straggler_stage(tasks[(tasks.variant == v) & (tasks["query"] == "query_a")])
    jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(st))
    ax.scatter(st.duration_ms / 1000, i + jitter, s=34, color=FAMILY_COLOR[v.split("/")[0]],
               edgecolor="white", linewidth=1.2, zorder=3)
    ax.text(st.duration_ms.max() / 1000, i + 0.3, f"max {st.duration_ms.max()/1000:.2f}s · "
            f"median {st.duration_ms.median()/1000:.2f}s", fontsize=8.5, color=TEXT2)
ax.set_yticks(range(len(pick)), pick)
ax.set_ylim(-0.6, len(pick) - 0.2)
ax.set_xlabel("task duration (s)")
ax.set_title("Query A — task durations in the most skewed reduce stage")
ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(ASSETS / "straggler_tasks.png", bbox_inches="tight"); plt.show()""")

md("""## 3. Event Timeline (reconstructed from the event log)

Equivalent of the Spark UI *Event Timeline*, zoomed on the **reduce (shuffle-read) stage** of Query A,
where skew lives: every bar is a task, one lane per concurrent task slot. The map/scan stage is
identical for both variants and is omitted.""")
code("""def lanes(df):
    df = df.sort_values("launch_ms").copy()
    ends, lane_of = [], []
    for s, e in zip(df.launch_ms, df.finish_ms):
        for i, end in enumerate(ends):
            if end <= s:
                ends[i] = e; lane_of.append(i); break
        else:
            ends.append(e); lane_of.append(len(ends) - 1)
    df["lane"] = lane_of
    return df

def timeline(ax, variant, query="query_a", xmax=None):
    st = lanes(straggler_stage(tasks[(tasks.variant == variant) & (tasks["query"] == query)]))
    t0 = st.launch_ms.min()
    color = FAMILY_COLOR[variant.split("/")[0]]
    longest = st.duration_ms.idxmax()
    for idx, r in st.iterrows():
        ax.barh(r.lane, (r.finish_ms - r.launch_ms) / 1000, left=(r.launch_ms - t0) / 1000, height=0.75,
                color=color, alpha=1.0 if idx == longest else 0.45, edgecolor="white", linewidth=1.5)
    span = (st.finish_ms.max() - t0) / 1000
    ax.set_title(f"{variant} — {query}: {len(st)} reduce tasks, stage span {span:.2f}s, "
                 f"longest task {st.duration_ms.max()/1000:.2f}s (solid)")
    ax.set_yticks(sorted(st.lane.unique()), [f"slot {i}" for i in sorted(st.lane.unique())])
    ax.set_xlabel("seconds since first reduce task"); ax.grid(axis="y", visible=False)

for pair, name in [(("naive/rdd_groupByKey", "salted/rdd_groupByKey"), "timeline_rdd.png"),
                   (("combiner/dataframe", "salted/dataframe"), "timeline_dataframe.png")]:
    fig, axes = plt.subplots(2, 1, figsize=(12, 4.4), sharex=True)
    for ax, v in zip(axes, pair):
        timeline(ax, v)
    fig.tight_layout(); fig.savefig(ASSETS / name, bbox_inches="tight"); plt.show()""")

md("""## 3b. Memory pressure: disk spill with a small Python worker budget

`benchmarks/results/summary_lowmem.csv` re-runs the RDD pipelines with
`spark.python.worker.memory=64m` (a small executor). The hot key's group no longer fits in memory:
the naive pipeline spills and its hot reduce task becomes a 6x straggler. Salting splits the group
(max reduce task 4.9 s -> 1.0 s) but spills the same volume; only the combiner removes the spill.""")
code("""lm_path = RES / "summary_lowmem.csv"
if lm_path.exists():
    lm = pd.read_csv(lm_path)
    lm = lm[lm["query"] == "query_a"]
    order_lm = [v for v in order if v in set(lm.variant)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 2.8), sharey=True)
    for ax, (col, title, fmt, scale) in zip(axes, [
            ("disk_spill_bytes", "Disk spill (MiB)", lambda v: f"{v:,.1f}", MiB),
            ("memory_spill_bytes", "Memory spill (MiB)", lambda v: f"{v:,.1f}", MiB),
            ("straggler_stage_max_s", "Max reduce-task duration (s)", lambda v: f"{v:.2f}s", 1)]):
        d = lm.set_index("variant").loc[order_lm[::-1]]
        vals = d[col] / scale
        ax.barh(d.index, vals, color=[FAMILY_COLOR[v.split("/")[0]] for v in d.index], height=0.55)
        for y, v in enumerate(vals):
            ax.text(v, y, " " + fmt(v), va="center", fontsize=8.5, color=TEXT)
        ax.set_title(title); ax.grid(axis="y", visible=False); ax.margins(x=0.3)
    fig.suptitle("Query A with spark.python.worker.memory = 64m", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(ASSETS / "spill_lowmem.png", bbox_inches="tight"); plt.show()""")

md("""## 4. The cost of salting when there is no skew (control experiment)""")
code("""if uniform is not None:
    both = pd.concat([summary.assign(skew="zipf (68% in one country)"),
                      uniform.assign(skew="uniform")])
    sel = ["naive/rdd_groupByKey", "salted/rdd_groupByKey", "combiner/dataframe",
           "salted/dataframe", "salted/dataframe_hot_keys"]
    d = both[(both["query"] == "query_a") & both.variant.isin(sel)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for ax, (col, title, scale) in zip(axes, [("wall_s", "Execution time (s)", 1),
                                               ("shuffle_write_bytes", "Shuffle write (MiB)", MiB)]):
        piv = d.pivot(index="variant", columns="skew", values=col).loc[sel[::-1]] / scale
        y = np.arange(len(piv))
        for j, (sk, c) in enumerate(zip(piv.columns, ["#9c9c9c", "#6a4ce2"])):
            ax.barh(y + (j - 0.5) * 0.36, piv[sk], height=0.34, color=c, label=sk,
                    edgecolor="white", linewidth=1.5)
            for yy, v in zip(y, piv[sk]):
                ax.text(v, yy + (j - 0.5) * 0.36, f" {v:.2f}", va="center", fontsize=8, color=TEXT)
        ax.set_yticks(y, piv.index); ax.set_title(f"Query A — {title}")
        ax.grid(axis="y", visible=False); ax.margins(x=0.2)
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(ASSETS / "salting_cost_uniform_vs_zipf.png", bbox_inches="tight"); plt.show()""")

md("## 5. Data Quality Gate & skew injection")
code("""dq_path = ROOT / "data" / "quarantine" / "_dq_report.json"
report = json.loads((dq_path if dq_path.exists() else RES / "dq_report.json").read_text())
print({k: report[k] for k in ("raw_rows", "silver_rows", "quarantine_rows", "quarantine_rate_pct")})
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
rules = pd.Series(report["violations_by_rule"]).sort_values()
axes[0].barh(rules.index, rules.values, color="#ec4647", height=0.6)
for y, v in enumerate(rules.values):
    axes[0].text(v, y, f" {v:,}", va="center", fontsize=8.5, color=TEXT)
axes[0].set_title(f"Quarantined rows by violated rule ({report['quarantine_rate_pct']:.2f}% of input)")
axes[0].grid(axis="y", visible=False); axes[0].margins(x=0.2)
share = pd.Series(report["silver_country_share_pct"]).head(10)
axes[1].bar(share.index, share.values, color="#257de0", width=0.6)
axes[1].text(0, share.iloc[0], f"{share.iloc[0]:.1f}%", ha="center", va="bottom", fontsize=9, color=TEXT)
axes[1].set_title("Silver records per country (Zipf, top 10) — %")
axes[1].grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(ASSETS / "data_quality_and_skew.png", bbox_inches="tight"); plt.show()""")

md("## 6. Gold — conversion funnel (hottest country, top categories)")
code("""fpath = ROOT / "data" / "gold" / "funnel"
funnel = pd.read_parquet(fpath) if fpath.exists() else pd.read_csv(RES / "gold_funnel.csv")
top_country = funnel.groupby("country").sessions_viewed.sum().idxmax()
f = (funnel[funnel.country == top_country].sort_values("sessions_viewed", ascending=False).head(10)
     .set_index("category").iloc[::-1])
fig, ax = plt.subplots(figsize=(10, 4.2))
y = np.arange(len(f))
ax.barh(y + 0.18, f.view_to_cart_rate * 100, height=0.34, color="#257de0", label="View → Cart")
ax.barh(y - 0.18, f.cart_to_purchase_rate * 100, height=0.34, color="#f47230", label="Cart → Purchase")
ax.set_yticks(y, f.index); ax.set_xlabel("session conversion rate (%)")
ax.set_title(f"Conversion funnel — {top_country}, 10 most-viewed categories")
ax.legend(frameon=False, loc="lower right"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(ASSETS / "funnel_top_country.png", bbox_inches="tight"); plt.show()""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "performance_plots.ipynb"
nbf.write(nb, out)
print("wrote", out)
