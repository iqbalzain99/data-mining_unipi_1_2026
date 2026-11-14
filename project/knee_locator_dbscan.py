"""DBSCAN parameter selection with k-distance knee detection.

Run from anywhere:
    .venv/bin/python project/knee_locator_dbscan.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from kneed import KneeLocator
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "project/dataset/seller_cleaned_final.csv"
OUT = BASE / "report/figures/fig2_10_dbscan_kdistance_knee.png"

MINPTS = [8, 14, 16, 20, 30]


def build_features() -> np.ndarray:
    df = pd.read_csv(DATA)
    df["listings_per_day"] = df["n_listings"] / np.maximum(df["n_listing_days"], 1.0)
    df["annual_mileage"] = df["mileage_median"] / (df["vehicle_age_median"] + 1.0)
    df["adverse_history_index"] = df["pct_isCab"] + df["pct_salvage"] + df["pct_theft_title"]
    cols = [
        "listings_per_day", "price_median", "annual_mileage", "pct_is_new",
        "adverse_history_index", "horsepower_median", "city_fuel_economy_median",
    ]
    for c in ["n_listings", "listings_per_day", "price_median", "annual_mileage",
              "daysonmarket_median", "adverse_history_index", "city_fuel_economy_median"]:
        df[c] = np.log1p(np.maximum(df[c], 0))
    return MinMaxScaler().fit_transform(df[cols])


def dbscan_scores(X: np.ndarray, eps: float, min_samples: int) -> dict:
    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(X)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise = float((labels == -1).mean() * 100)
    mask = labels != -1
    sil = np.nan
    sizes = []
    if n_clusters >= 2 and mask.sum() > 1:
        sil = float(silhouette_score(X[mask], labels[mask], sample_size=5000, random_state=42))
        sizes = sorted(np.bincount(labels[mask]).tolist(), reverse=True)
    return {"n_clusters": n_clusters, "noise_pct": noise, "clean_sil": sil, "sizes": sizes}


def main() -> None:
    X = build_features()
    rows = []
    knees = {}

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, k in zip(axes.flat[:len(MINPTS)], MINPTS):
        nn = NearestNeighbors(n_neighbors=k).fit(X)
        dist = np.sort(nn.kneighbors(X, return_distance=True)[0][:, -1])
        x = np.arange(dist.size)
        kl = KneeLocator(x, dist, curve="convex", direction="increasing", S=1.0)
        eps = float(kl.knee_y) if kl.knee is not None else float(np.percentile(dist, 90))
        knees[k] = eps

        ax.plot(x, dist, lw=1.2, color="#1f77b4")
        ax.axvline(kl.knee, color="#d62728", ls="--", lw=1)
        ax.axhline(eps, color="#d62728", ls=":", lw=1)
        ax.annotate(f"knee eps = {eps:.4f}", xy=(kl.knee, eps),
                    xytext=(0.55, 0.15), textcoords="axes fraction",
                    fontsize=8, color="#d62728")
        ax.set_title(f"min_samples = {k}", fontsize=9)
        ax.set_xlabel("Points sorted by distance", fontsize=8)
        ax.set_ylabel(f"{k}-NN distance", fontsize=8)
        ax.tick_params(labelsize=7)

        for factor in (0.9, 1.0, 1.1):
            res = dbscan_scores(X, eps * factor, k)
            rows.append({"min_samples": k, "eps": eps * factor, "eps_factor": factor, **res})

    ax = axes.flat[5]
    ax.plot(MINPTS, [knees[k] for k in MINPTS], marker="o", color="#d62728")
    for k in MINPTS:
        ax.annotate(f"{knees[k]:.3f}", (k, knees[k]), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=7)
    ax.set_title("Knee eps vs min_samples", fontsize=9)
    ax.set_xlabel("min_samples", fontsize=8)
    ax.set_ylabel("eps at knee", fontsize=8)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=7)

    fig.suptitle("DBSCAN k-distance knee detection (7-feature 3B space)", fontsize=11)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"saved {OUT}")

    res = pd.DataFrame(rows)
    print("\nKnee eps per min_samples:")
    for k in MINPTS:
        print(f"  min_samples={k:2d}: eps={knees[k]:.4f}")

    print("\nDBSCAN at/around knee (sorted by clean silhouette):")
    cols = ["min_samples", "eps", "eps_factor", "n_clusters", "noise_pct", "clean_sil", "sizes"]
    print(res[cols].sort_values("clean_sil", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
