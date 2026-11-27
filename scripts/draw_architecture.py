"""Draws assets/medallion_architecture.png."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "assets" / "medallion_architecture.png"
fig, ax = plt.subplots(figsize=(15, 5.2))
ax.set_xlim(0, 15); ax.set_ylim(0, 5.2); ax.axis("off")

def box(x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=11, fontweight="bold", color="#191919")
    ax.text(x + w / 2, y + h - 0.68, body, ha="center", va="top", fontsize=8.6, color="#444444", linespacing=1.45)

def arrow(x1, y1, x2, y2, label=None, color="#666666", dx=0.0, dy=0.13):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.4, color=color))
    if label:
        ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, label, ha="center", fontsize=8, color="#666666")

box(0.2, 1.8, 2.0, 1.9, "Raw CSV", "eCommerce Behavior\n42M–100M events\n(Kaggle / synthetic)", "#f5f5f5", "#9c9c9c")
box(2.8, 1.45, 2.2, 2.6, "Bronze", "StructType enforced\nPERMISSIVE +\n_corrupt_record\nSnappy Parquet\n(+ defect injection)", "#f6e3d3", "#b07a4f")
box(5.6, 1.45, 2.0, 2.6, "DQ Gate", "price > 0\nuser_id, product_id\nNOT NULL\nevent_type ∈ {view,\ncart, purchase}", "#ececec", "#666666")
box(8.2, 3.05, 2.3, 1.85, "Silver", "valid events\n+ Zipf country\n(68% → one country)", "#e3eaf2", "#6f8aa6")
box(8.2, 0.3, 2.3, 1.85, "Quarantine (DLQ)", "invalid rows\n+ error_reason\n+ _dq_report.json", "#fbe0e0", "#ec4647")
box(11.1, 3.05, 1.9, 1.85, "Aggregations", "naive groupByKey\ncombiners / Catalyst\nsalted 2-phase\n(AQE off / on)", "#e0f5ef", "#00b894")
box(13.1, 1.3, 1.75, 3.6, "Gold", "sessions\n(30-min rule)\n\nfunnel\nView→Cart→\nPurchase\n\nuser_features\n(ML feature\nstore)", "#fbf1d2", "#d29a05")

arrow(2.2, 2.75, 2.8, 2.75, "ingest")
arrow(5.0, 2.75, 5.6, 2.75)
arrow(7.6, 3.4, 8.2, 3.9, "valid", dy=0.32)
arrow(7.6, 2.1, 8.2, 1.25, "invalid", "#ec4647", dy=-0.45)
arrow(10.5, 3.95, 11.1, 3.95)
arrow(13.0, 3.95, 13.1, 3.95)
arrow(10.5, 3.25, 13.1, 1.9, "sessionize · features", dx=-0.35, dy=-0.55)
ax.text(0.2, 4.95, "Medallion architecture — clickstream-pyspark-pipeline", fontsize=13, fontweight="bold", color="#191919")
fig.savefig(OUT, dpi=150, bbox_inches="tight")
print("wrote", OUT)
