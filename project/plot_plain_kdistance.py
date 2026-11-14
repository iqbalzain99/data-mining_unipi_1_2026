"""Plain k-distance (elbow) diagnostic plot for DBSCAN.

No knee marker, no hard-coded eps line, no shaded "optimal" zone.
Run: .venv/bin/python project/plot_plain_kdistance.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "project/dataset/seller_cleaned_final.csv"
OUT = BASE / "report/figures/fig2_10b_dbscan_kdistance_plain.png"


def build_features() -> np.ndarray:
    df = pd.read_csv(DATA)
    df["listings_per_day"] = df["n_listings"] / np.maximum(df["n_listing_days"], 1.0)
    df["annual_mileage"] = df["mileage_median"] / (df["vehicle_age_median"] + 1.0)
    df["adverse_history_index"] = (
        df["pct_isCab"] + df["pct_salvage"] + df["pct_theft_title"]
    )
    cols = [
        "listings_per_day",
        "price_median",
        "annual_mileage",
        "pct_is_new",
        "adverse_history_index",
        "horsepower_median",
        "city_fuel_economy_median",
    ]
    for col in [
        "listings_per_day",
        "price_median",
        "annual_mileage",
        "adverse_history_index",
        "city_fuel_economy_median",
    ]:
        df[col] = np.log1p(np.maximum(df[col], 0))
    return MinMaxScaler().fit_transform(df[cols])


def main() -> None:
    X = build_features()
    k_list = [5, 10, 15, 20, 30]
    colors = ["#94A3B8", "#3B82F6", "#10B981", "#2563EB", "#8B5CF6"]

    nbrs = NearestNeighbors(n_neighbors=max(k_list)).fit(X)
    dists, _ = nbrs.kneighbors(X)

    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=300)
    for k, color in zip(k_list, colors):
        # Column 0 is the point itself, so column k-1 is the k-th neighbour
        # in the min_samples convention (self included).
        kd_sorted = np.sort(dists[:, k - 1])
        ax.plot(kd_sorted, linewidth=2.0, color=color,
                label=f"k = {k} nearest neighbours")

    ax.set_ylim(0, 0.28)
    ax.set_title("Sorted k-distance plot for DBSCAN (diagnostic only)",
                 fontweight="bold")
    ax.set_xlabel("Sellers sorted by k-th nearest-neighbour distance")
    ax.set_ylabel("k-NN Euclidean distance in [0, 1]^7")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    print("saved", OUT)
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
