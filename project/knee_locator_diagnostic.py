"""Diagnostic for DBSCAN knee-locator vs grid-search selection.

Run:
    .venv/bin/python project/knee_locator_diagnostic.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from kneed import KneeLocator
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

from knee_locator_dbscan import build_features, dbscan_scores

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "report/figures/fig2_11_dbscan_knee_diagnostic.png"

K = 20
MANUAL_EPS = 0.10
EPS_GRID = np.round(np.arange(0.06, 0.221, 0.005), 3)
MINPTS_GRID = [5, 10, 15, 20, 25, 30, 40]


def main() -> None:
    X = build_features()

    nn = NearestNeighbors(n_neighbors=K).fit(X)
    dist = np.sort(nn.kneighbors(X, return_distance=True)[0][:, -1])
    x = np.arange(dist.size)
    kl = KneeLocator(x, dist, curve="convex", direction="increasing", S=1.0)
    knee_idx, knee_eps = kl.knee, float(kl.knee_y)
    manual_pct = np.searchsorted(dist, MANUAL_EPS) / dist.size * 100

    eps_rows = [{"eps": e, **dbscan_scores(X, e, K)} for e in EPS_GRID]
    ms_rows = [{"min_samples": m, **dbscan_scores(X, MANUAL_EPS, m)} for m in MINPTS_GRID]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    ax = axes[0, 0]
    ax.plot(x, dist, lw=1.2, color="#1f77b4", label="sorted 20-NN distance")
    ax.axvline(knee_idx, color="#d62728", ls="--", lw=1.2,
               label=f"KneeLocator eps={knee_eps:.3f}")
    ax.axhline(knee_eps, color="#d62728", ls=":", lw=1)
    ax.axhline(MANUAL_EPS, color="#2ca02c", ls=":", lw=1.2,
               label=f"manual eps={MANUAL_EPS:.2f}")
    ax.set_title("Full k-distance curve (min_samples=20)", fontsize=10)
    ax.set_xlabel("Points sorted by distance", fontsize=8)
    ax.set_ylabel("20-NN distance", fontsize=8)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)
    ax.text(0.02, 0.92, f"knee at P{knee_idx / dist.size * 100:.1f}",
            transform=ax.transAxes, fontsize=7, color="#d62728")

    ax = axes[0, 1]
    start = int(dist.size * 0.75)
    ax.plot(x[start:], dist[start:], lw=1.2, color="#1f77b4")
    ax.axvline(knee_idx, color="#d62728", ls="--", lw=1.2)
    ax.axhline(knee_eps, color="#d62728", ls=":", lw=1)
    ax.axhline(MANUAL_EPS, color="#2ca02c", ls=":", lw=1.2)
    ax.set_title("Zoom: top 25% of the curve", fontsize=10)
    ax.set_xlabel("Points sorted by distance", fontsize=8)
    ax.set_ylabel("20-NN distance", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.text(0.02, 0.10, f"manual 0.10 = P{manual_pct:.0f}",
            transform=ax.transAxes, fontsize=7, color="#2ca02c")

    ax = axes[0, 2]
    ax.plot([r["eps"] for r in eps_rows], [r["clean_sil"] for r in eps_rows],
            marker="o", ms=3, color="#1f77b4")
    ax.axvline(MANUAL_EPS, color="#2ca02c", ls=":", lw=1.2, label="manual eps=0.10")
    ax.axvline(knee_eps, color="#d62728", ls="--", lw=1.2, label="knee eps")
    ax.set_title("DBSCAN clean silhouette vs eps (min_samples=20)", fontsize=10)
    ax.set_xlabel("eps", fontsize=8)
    ax.set_ylabel("silhouette (non-noise)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=7)

    ax = axes[1, 0]
    ax.plot([r["eps"] for r in eps_rows], [r["noise_pct"] for r in eps_rows],
            marker="o", ms=3, color="#ff7f0e")
    ax.axvline(MANUAL_EPS, color="#2ca02c", ls=":", lw=1.2)
    ax.axvline(knee_eps, color="#d62728", ls="--", lw=1.2)
    ax.set_title("Noise share vs eps (min_samples=20)", fontsize=10)
    ax.set_xlabel("eps", fontsize=8)
    ax.set_ylabel("noise (%)", fontsize=8)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=7)

    ax = axes[1, 1]
    ax.plot([r["min_samples"] for r in ms_rows], [r["clean_sil"] for r in ms_rows],
            marker="o", color="#1f77b4")
    ax.axvline(K, color="#d62728", ls="--", lw=1.2, label="chosen min_samples=20")
    ax.set_title(f"Clean silhouette vs min_samples (eps={MANUAL_EPS:.2f})", fontsize=10)
    ax.set_xlabel("min_samples", fontsize=8)
    ax.set_ylabel("silhouette (non-noise)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=7)

    ax = axes[1, 2]
    ax.plot([r["min_samples"] for r in ms_rows], [r["noise_pct"] for r in ms_rows],
            marker="o", color="#ff7f0e")
    ax.axvline(K, color="#d62728", ls="--", lw=1.2)
    ax.set_title(f"Noise share vs min_samples (eps={MANUAL_EPS:.2f})", fontsize=10)
    ax.set_xlabel("min_samples", fontsize=8)
    ax.set_ylabel("noise (%)", fontsize=8)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=7)

    fig.suptitle("DBSCAN parameter selection: knee locator is not the cluster boundary", fontsize=12)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"saved {OUT}")

    print(f"\nKneeLocator: eps={knee_eps:.4f} (P{knee_idx / dist.size * 100:.1f}), "
          f"manual eps={MANUAL_EPS:.2f} (P{manual_pct:.1f})")

    knee_res = dbscan_scores(X, knee_eps, K)
    manual_res = dbscan_scores(X, MANUAL_EPS, K)
    print(f"knee eps   -> clusters={knee_res['n_clusters']}, noise={knee_res['noise_pct']:.1f}%, "
          f"clean_sil={knee_res['clean_sil']}, sizes={knee_res['sizes']}")
    print(f"manual eps -> clusters={manual_res['n_clusters']}, noise={manual_res['noise_pct']:.1f}%, "
          f"clean_sil={manual_res['clean_sil']}, sizes={manual_res['sizes']}")

    best = max((r for r in eps_rows if r["n_clusters"] >= 2),
               key=lambda r: (r["clean_sil"] if not np.isnan(r["clean_sil"]) else -1))
    print(f"best grid eps={best['eps']:.3f}: clusters={best['n_clusters']}, "
          f"noise={best['noise_pct']:.1f}%, clean_sil={best['clean_sil']:.3f}, sizes={best['sizes']}")


if __name__ == "__main__":
    main()
